"""
资源监控工具：记录 CPU、线程、内存、显存占用峰值。

设计原则：
- 零侵入：作为上下文管理器或装饰器使用；
- 峰值优先：在代码块运行期间用后台线程高频采样；
- 安全降级：没有 NVIDIA 驱动或 psutil 不可用时，仍返回可用字段并打印警告。

典型用法：
    from resource_monitor import ResourceMonitor

    with ResourceMonitor() as mon:
        f_cond, grad_cond = cond.condition(P, f_prior, grad_prior)
    print(mon.summary())
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# 依赖导入与安全降级
# ---------------------------------------------------------------------------
try:
    import psutil
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False
    psutil = None  # type: ignore

try:
    import pynvml
    HAS_PYNVML = True
except Exception:
    HAS_PYNVML = False
    pynvml = None  # type: ignore


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class ResourceSample:
    """单次采样的资源快照。"""
    timestamp: float
    cpu_percent: Optional[float] = None       # 进程 CPU 占用 (% 单核)
    cpu_percent_total: Optional[float] = None  # 进程 CPU 占用 (% 全部逻辑核)
    thread_count: Optional[int] = None
    rss_mb: Optional[float] = None             # 进程常驻内存 (MB)
    vms_mb: Optional[float] = None             # 进程虚拟内存 (MB)
    system_ram_used_mb: Optional[float] = None
    system_ram_total_mb: Optional[float] = None
    gpu_id: Optional[int] = None
    gpu_name: Optional[str] = None
    gpu_memory_used_mb: Optional[float] = None
    gpu_memory_total_mb: Optional[float] = None
    gpu_utilization: Optional[float] = None    # GPU 计算利用率 (%)


@dataclass
class ResourcePeak:
    """一段时间内的资源峰值。"""
    duration_s: float = 0.0
    cpu_percent_max: Optional[float] = None
    thread_count_max: Optional[int] = None
    rss_mb_max: Optional[float] = None
    vms_mb_max: Optional[float] = None
    system_ram_used_mb_max: Optional[float] = None
    gpu_memory_used_mb_max: Optional[float] = None
    gpu_utilization_max: Optional[float] = None
    samples: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# GPU 辅助：只初始化一次，避免重复开销
# ---------------------------------------------------------------------------
class _GPUContext:
    """NVML 上下文封装，失败时优雅降级。"""

    def __init__(self):
        self.handle = None
        self.name = None
        self.total_mb = None
        if not HAS_PYNVML:
            return
        try:
            pynvml.nvmlInit()
            # 默认监控第一块 GPU；若用户有多卡，可后续扩展
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.name = pynvml.nvmlDeviceGetName(self.handle)
            info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            self.total_mb = info.total / (1024 ** 2)
        except Exception as exc:
            print(f"[WARN] NVML init failed; GPU memory monitoring unavailable: {exc}")
            self.handle = None

    def sample(self) -> Optional[dict]:
        if self.handle is None:
            return None
        try:
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            return {
                "gpu_memory_used_mb": mem.used / (1024 ** 2),
                "gpu_memory_total_mb": mem.total / (1024 ** 2),
                "gpu_utilization": float(util.gpu),
            }
        except Exception:
            return None


_GPU_CTX = _GPUContext()

# 面板显示 CPU 峰值时要归一化到全部逻辑核，这里只算一次（psutil 每次调都有开销）
LOGICAL_CORES = psutil.cpu_count(logical=True) if HAS_PSUTIL else 1


# ---------------------------------------------------------------------------
# 核心监控类
# ---------------------------------------------------------------------------
class ResourceExceedError(RuntimeError):
    """资源占用超过阈值时抛出。"""
    pass


class ResourceMonitor:
    """
    资源监控器。

    参数：
        interval:    后台采样周期（秒），默认 0.05s（20 Hz）。
        pid:         要监控的进程 ID，默认当前进程。
        thresholds:  资源阈值字典。示例：
                     {"rss_mb": 24000, "gpu_memory_used_mb": 12000, "duration_s": 60}
                     任一项超过阈值即触发 ResourceExceedError。
    """

    DEFAULT_THRESHOLDS = {
        "rss_mb": 24000.0,
        "vms_mb": 30000.0,
        "system_ram_used_mb": 28000.0,
        "gpu_memory_used_mb": 12000.0,
    }

    def __init__(
        self,
        interval: float = 0.05,
        pid: Optional[int] = None,
        thresholds: Optional[dict] = None,
    ):
        self.interval = max(0.01, interval)
        self.pid = pid
        self.thresholds = {**self.DEFAULT_THRESHOLDS, **(thresholds or {})}
        self._proc: Optional[object] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._samples: list[ResourceSample] = []
        self._peak = ResourcePeak()
        # 滚动峰值：后台线程每采一次就地更新，供 N 面板实时显示（O(1)）
        self._live_peak = ResourcePeak()
        self._exception: Optional[ResourceExceedError] = None

        if HAS_PSUTIL:
            try:
                self._proc = psutil.Process(pid)
                # 预热 CPU 采样，使后续 percent() 有可比基准
                self._proc.cpu_percent(interval=None)
            except Exception as exc:
                print(f"[WARN] Cannot access process {pid}: {exc}")
                self._proc = None
        else:
            print("[WARN] psutil not installed; CPU/RAM/thread monitoring unavailable")

    def _check_thresholds(self, sample: ResourceSample):
        """检查单次采样是否超过阈值；若超过则记录异常并停止采样。"""
        if self._exception is not None:
            return

        # duration 比较特殊：从第一个样本开始计时
        if "duration_s" in self.thresholds and self._samples:
            duration = sample.timestamp - self._samples[0].timestamp
            limit = self.thresholds["duration_s"]
            if duration > limit:
                self._exception = ResourceExceedError(
                    f"Duration {duration:.1f}s exceeds threshold {limit:.1f}s"
                )
                self._running = False
                return

        for key, limit in self.thresholds.items():
            if key == "duration_s":
                continue
            value = getattr(sample, key, None)
            if value is not None and value > limit:
                self._exception = ResourceExceedError(
                    f"Resource '{key}' = {value:.1f} exceeds threshold {limit:.1f}"
                )
                self._running = False
                return

    # ------------------------------------------------------------------
    # 单次采样
    # ------------------------------------------------------------------
    def _sample_once(self) -> ResourceSample:
        now = time.perf_counter()
        sample = ResourceSample(timestamp=now)

        if self._proc is not None:
            try:
                with self._proc.oneshot():
                    sample.cpu_percent = self._proc.cpu_percent(interval=None)
                    # 归一化到全部逻辑核百分比，便于理解多线程满载
                    sample.cpu_percent_total = (
                        sample.cpu_percent / psutil.cpu_count(logical=True)
                        if sample.cpu_percent is not None else None
                    )
                    sample.thread_count = self._proc.num_threads()
                    mem = self._proc.memory_info()
                    sample.rss_mb = mem.rss / (1024 ** 2)
                    sample.vms_mb = mem.vms / (1024 ** 2)
            except Exception:
                pass

            try:
                vm = psutil.virtual_memory()
                sample.system_ram_used_mb = vm.used / (1024 ** 2)
                sample.system_ram_total_mb = vm.total / (1024 ** 2)
            except Exception:
                pass

        gpu = _GPU_CTX.sample()
        if gpu is not None:
            sample.gpu_id = 0
            sample.gpu_name = _GPU_CTX.name
            sample.gpu_memory_used_mb = gpu["gpu_memory_used_mb"]
            sample.gpu_memory_total_mb = gpu["gpu_memory_total_mb"]
            sample.gpu_utilization = gpu["gpu_utilization"]

        return sample

    # ------------------------------------------------------------------
    # 后台采样循环
    # ------------------------------------------------------------------
    def _loop(self):
        while self._running:
            sample = self._sample_once()
            self._samples.append(sample)
            self._accumulate_live(sample)
            self._check_thresholds(sample)
            time.sleep(self.interval)

    def _accumulate_live(self, sample: ResourceSample):
        """把新样本并进滚动峰值（O(1)），供 N 面板实时显示。

        不能每帧调 `_compute_peak` 遍历全部样本：20 Hz 跑一分钟就有 1200 条，
        面板每帧重绘都会退化成 O(n)。
        """
        p = self._live_peak
        p.duration_s = sample.timestamp - self._samples[0].timestamp
        for field_name, value in (
            ("cpu_percent_max", sample.cpu_percent),
            ("thread_count_max", sample.thread_count),
            ("rss_mb_max", sample.rss_mb),
            ("vms_mb_max", sample.vms_mb),
            ("system_ram_used_mb_max", sample.system_ram_used_mb),
            ("gpu_memory_used_mb_max", sample.gpu_memory_used_mb),
            ("gpu_utilization_max", sample.gpu_utilization),
        ):
            if value is None:
                continue
            current = getattr(p, field_name)
            if current is None or value > current:
                setattr(p, field_name, value)

    def live(self):
        """(最近一次样本, 滚动峰值快照, 已运行秒数)，无样本时首项与末项为 None / 0。

        只读后台采样线程已经在攒的数据：N 面板每帧都重绘，在这里现场调
        psutil/NVML 会拖慢 UI，遍历全部 `_samples` 也是 O(n)。返回的峰值是副本，
        避免 UI 读到一半被采样线程改动。
        """
        samples = self._samples
        if not samples:
            return None, ResourcePeak(), 0.0
        p = self._live_peak
        snapshot = ResourcePeak(
            duration_s=p.duration_s,
            cpu_percent_max=p.cpu_percent_max,
            thread_count_max=p.thread_count_max,
            rss_mb_max=p.rss_mb_max,
            vms_mb_max=p.vms_mb_max,
            system_ram_used_mb_max=p.system_ram_used_mb_max,
            gpu_memory_used_mb_max=p.gpu_memory_used_mb_max,
            gpu_utilization_max=p.gpu_utilization_max,
        )
        return samples[-1], snapshot, p.duration_s

    @property
    def exceeded(self):
        """后台采样已判定的超限异常；没有则为 None。"""
        return self._exception

    # ------------------------------------------------------------------
    # 上下文管理器接口
    # ------------------------------------------------------------------
    def __enter__(self) -> "ResourceMonitor":
        self._samples.clear()
        self._live_peak = ResourcePeak()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=self.interval * 2)

        if len(self._samples) >= 2:
            duration = self._samples[-1].timestamp - self._samples[0].timestamp
        elif len(self._samples) == 1:
            duration = 0.0
        else:
            duration = 0.0

        self._peak = self._compute_peak(duration)

        # 若后台采样发现资源超限，抛出异常；但优先保留用户代码本身的异常
        if exc_type is None and self._exception is not None:
            raise self._exception
        return False

    def raise_if_exceeded(self):
        """
        若后台采样已发现超限，立即抛出。

        超限是在采样线程里判定的，只有 `__exit__` 才会抛出；长会话（如把监控
        提到拖拽循环之外、覆盖整个模态会话）需要在中途主动检查，才能及时中断。
        """
        if self._exception is not None:
            raise self._exception

    # ------------------------------------------------------------------
    # 峰值计算
    # ------------------------------------------------------------------
    def _compute_peak(self, duration: float) -> ResourcePeak:
        peak = ResourcePeak(duration_s=duration, samples=self._samples)
        if not self._samples:
            return peak

        def max_field(name: str):
            vals = [getattr(s, name) for s in self._samples if getattr(s, name) is not None]
            return max(vals) if vals else None

        peak.cpu_percent_max = max_field("cpu_percent")
        peak.thread_count_max = max_field("thread_count")
        peak.rss_mb_max = max_field("rss_mb")
        peak.vms_mb_max = max_field("vms_mb")
        peak.system_ram_used_mb_max = max_field("system_ram_used_mb")
        peak.gpu_memory_used_mb_max = max_field("gpu_memory_used_mb")
        peak.gpu_utilization_max = max_field("gpu_utilization")
        return peak

    @property
    def peak(self) -> ResourcePeak:
        return self._peak

    # ------------------------------------------------------------------
    # 报告接口
    # ------------------------------------------------------------------
    def summary(self) -> str:
        p = self._peak
        lines = ["[Resource usage peaks]"]
        lines.append(f"  Duration        : {p.duration_s:.3f} s")

        if p.cpu_percent_max is not None:
            logical_cores = psutil.cpu_count(logical=True) if HAS_PSUTIL else 1
            normalized = p.cpu_percent_max / logical_cores
            lines.append(f"  CPU (process)   : {normalized:.1f}% (of {logical_cores} logical cores; raw {p.cpu_percent_max:.1f}%)")
        if p.thread_count_max is not None:
            lines.append(f"  Threads (proc)  : {p.thread_count_max}")
        if p.rss_mb_max is not None:
            lines.append(f"  Memory RSS      : {p.rss_mb_max:.1f} MB")
        if p.vms_mb_max is not None:
            lines.append(f"  Memory VMS      : {p.vms_mb_max:.1f} MB")
        if p.system_ram_used_mb_max is not None:
            lines.append(f"  System RAM used : {p.system_ram_used_mb_max:.1f} MB")
        if p.gpu_memory_used_mb_max is not None:
            total = self._samples[0].gpu_memory_total_mb if self._samples else None
            total_str = f" / {total:.0f} MB" if total else ""
            lines.append(f"  GPU mem used    : {p.gpu_memory_used_mb_max:.1f} MB{total_str}")
        if p.gpu_utilization_max is not None:
            lines.append(f"  GPU utilization : {p.gpu_utilization_max:.1f}%")
        return "\n".join(lines)

    def report_dict(self) -> dict:
        """返回结构化字典，方便写入 JSON/Markdown。"""
        p = self._peak
        total_mb = self._samples[0].gpu_memory_total_mb if self._samples else None
        logical_cores = psutil.cpu_count(logical=True) if HAS_PSUTIL else 1
        cpu_norm = (p.cpu_percent_max / logical_cores) if p.cpu_percent_max else None
        return {
            "duration_s": round(p.duration_s, 3),
            "cpu_percent_max": round(cpu_norm, 2) if cpu_norm else None,
            "cpu_percent_raw_max": round(p.cpu_percent_max, 2) if p.cpu_percent_max else None,
            "logical_cores": logical_cores,
            "thread_count_max": p.thread_count_max,
            "rss_mb_max": round(p.rss_mb_max, 2) if p.rss_mb_max else None,
            "vms_mb_max": round(p.vms_mb_max, 2) if p.vms_mb_max else None,
            "system_ram_used_mb_max": round(p.system_ram_used_mb_max, 2) if p.system_ram_used_mb_max else None,
            "gpu_memory_used_mb_max": round(p.gpu_memory_used_mb_max, 2) if p.gpu_memory_used_mb_max else None,
            "gpu_memory_total_mb": round(total_mb, 2) if total_mb else None,
            "gpu_utilization_max": round(p.gpu_utilization_max, 2) if p.gpu_utilization_max else None,
        }


# ---------------------------------------------------------------------------
# N 面板实时显示的入口
# ---------------------------------------------------------------------------
# 采样/峰值都在 ResourceMonitor 内部，面板只需要一个引用 + 一点额外成本信息。
# 会话结束时不把 monitor 清空，这样面板还能显示「上一次运行」的最终峰值。
LIVE = {
    "label": "",        # 当前（或上一次）跑的是哪一步
    "monitor": None,    # ResourceMonitor 实例，可能已结束
    "running": False,
    "cost": {},         # 额外成本：单笔耗时、笔数、顶点数等
}


def publish(label, monitor, running, **cost):
    """把一次运行挂到 LIVE 上，供 N 面板读取。"""
    LIVE["label"] = label
    LIVE["monitor"] = monitor
    LIVE["running"] = running
    LIVE["cost"] = cost


# ---------------------------------------------------------------------------
# 便捷函数：测一个函数调用
# ---------------------------------------------------------------------------
def measure(callable, *args, interval: float = 0.05, thresholds=None, **kwargs):
    """对 callable(*args, **kwargs) 进行资源监控并返回 (result, monitor)。"""
    with ResourceMonitor(interval=interval, thresholds=thresholds) as mon:
        result = callable(*args, **kwargs)
    return result, mon


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("[自检] ResourceMonitor 启动 1 秒采样测试...")
    with ResourceMonitor(interval=0.05) as mon:
        # 人为制造一点 CPU 和内存波动
        chunks = []
        for _ in range(5):
            chunks.append(np.random.rand(1000, 1000))
            time.sleep(0.15)
        del chunks
        time.sleep(0.2)
    print(mon.summary())
    print("\n结构化数据:", mon.report_dict())

    print("\n[自检] 低阈值退出机制测试（应触发 ResourceExceedError）...")
    try:
        with ResourceMonitor(interval=0.01, thresholds={"rss_mb": 1.0}) as mon:
            big = np.random.rand(2000, 2000)  # 约 32 MB
            time.sleep(0.2)
        print("[FAIL] 未触发异常")
    except ResourceExceedError as e:
        print(f"[PASS] 正确触发异常: {e}")
    except Exception as e:
        print(f"[FAIL] 触发了非预期异常: {type(e).__name__}: {e}")
