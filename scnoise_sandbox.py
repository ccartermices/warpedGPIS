"""
SCNoise 数学沙盒（Python 原型）
复用 Xu et al. 2025 的稀疏卷积噪声逻辑，先实现 2D 版本：
- 与 ShaderToy gaussian_process.glsl 的 cell2d / noise2d 结构一致
- 使用 xxhash32 作为 per-cell 确定性种子
- 输出 512x512 标量图与梯度幅度图
- 控制内存占用 < 4 GB
"""

import time
import struct
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import xxhash

# ---------------------------------------------------------------------------
# 参数配置（硬件友好：512x512，单任务内存 < 4GB）
# ---------------------------------------------------------------------------
SEED = 42
KERNEL_RADIUS = 0.1          # 单元格世界空间尺寸
SIGMA_FRACTION = 0.2         # sigma = 0.2 * kernel_radius，保证单元边界衰减到 ~3e-6
SIGMA2_X = (SIGMA_FRACTION * KERNEL_RADIUS) ** 2
SIGMA2_Y = (SIGMA_FRACTION * KERNEL_RADIUS) ** 2
IMPULSE_DENSITY_PER_KERNEL = 8   # 每个单元脉冲数
MAX_DISPLACEMENT = 1.0
RESOLUTION = 512
BATCH_SIZE = 4096

# 预计算振幅，让输出大致落在 [-1, 1] 区间
# 论文 Algorithm 1 第 11 行：w_i = (σ_i / sqrt(λ)) * N(0,1)
# 对 2D 高斯核 h(x)=exp(-x²/(2σ_x²)-y²/(2σ_y²))，有 ∫ h² = π σ_x σ_y
PI = np.pi
KERNEL_INTEGRAL = PI * np.sqrt(SIGMA2_X * SIGMA2_Y)
AMPLITUDE = MAX_DISPLACEMENT / np.sqrt(KERNEL_INTEGRAL)     # 对应论文里的 σ_i
DENSITY = IMPULSE_DENSITY_PER_KERNEL / (KERNEL_RADIUS ** 2)  # 对应论文里的 λ


# ---------------------------------------------------------------------------
# 与 GLSL 对齐的 hash / RNG
# ---------------------------------------------------------------------------
def xxhash32_uvec2(u: int, v: int, seed: int) -> int:
    """对应 GLSL: xxhash32(uvec2(u, v))"""
    data = struct.pack("<III", int(u) & 0xFFFFFFFF, int(v) & 0xFFFFFFFF, int(seed) & 0xFFFFFFFF)
    return xxhash.xxh32(data, seed=0).intdigest() & 0xFFFFFFFF


def lcg_uniform01(state: int) -> tuple[float, int]:
    """GLSL RNG: state = state * 1664525u + 1013904223u; return state / UINT_MAX"""
    state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
    return state / 0xFFFFFFFF, state


def bernoulli(state: int, a: float = -1.0, b: float = 1.0, p: float = 0.5) -> tuple[float, int]:
    u, state = lcg_uniform01(state)
    return (a if u < p else b), state


def uniform2(state: int) -> tuple[np.ndarray, int]:
    u1, state = lcg_uniform01(state)
    u2, state = lcg_uniform01(state)
    return np.array([u1, u2], dtype=np.float32), state


def sample_standard_normal(state: int) -> tuple[float, int]:
    """Box-Muller 变换，用两个 uniform01 生成一个标准正态 N(0,1)"""
    while True:
        u1, state = lcg_uniform01(state)
        if u1 > 1e-12:
            break
    u2, state = lcg_uniform01(state)
    mag = np.sqrt(-2.0 * np.log(u1))
    z = mag * np.cos(2.0 * PI * u2)
    return float(z), state


def simple_hash2d(i: int, j: int, seed: int) -> int:
    """与 C++ 端 simple_hash2d 对齐的确定性 hash（非 xxhash）。"""
    h = ((int(i) & 0xFFFFFFFF) * 73856093) ^ \
        ((int(j) & 0xFFFFFFFF) * 19349663) ^ \
        (int(seed) & 0xFFFFFFFF)
    h = (h ^ (h >> 13)) * 0x5bd1e995
    h = h ^ (h >> 15)
    return h & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# 核函数（与 gaussian_process.glsl kernel2d 对齐）
# ---------------------------------------------------------------------------
def kernel2d(K: float, p_world: np.ndarray, sigma2_x: float, sigma2_y: float) -> np.ndarray:
    """
    输入 p_world: 世界空间偏移 (...,2)
    输出 (f, dfdx, dfdy)，shape (...,3)
    """
    x = p_world[..., 0]
    y = p_world[..., 1]
    r2 = (x * x) / sigma2_x + (y * y) / sigma2_y
    f = K * np.exp(-0.5 * r2)
    dfdx = -(x / sigma2_x) * f
    dfdy = -(y / sigma2_y) * f
    return np.stack([f, dfdx, dfdy], axis=-1)


# ---------------------------------------------------------------------------
# 2D cell / noise
# ---------------------------------------------------------------------------
def precompute_cell_impulses(cells: np.ndarray, seed: int, n_impulses: int, amplitude: float, density: float):
    """
    为每个唯一单元格预计算脉冲位置与权重。
    严格按论文 Algorithm 1 第 11 行：
        w_i = (σ_i / sqrt(λ)) * sampleStandardNormal(rng)
    cells: (ncells, 2) int64
    返回 impulses (ncells, n_impulses, 2), weights (ncells, n_impulses)
    """
    n_cells = cells.shape[0]
    impulses = np.empty((n_cells, n_impulses, 2), dtype=np.float32)
    weights = np.empty((n_cells, n_impulses), dtype=np.float32)
    std_per_impulse = amplitude / np.sqrt(density)

    for idx, (i, j) in enumerate(cells):
        h = xxhash32_uvec2(int(i), int(j), seed)
        state = (h + 1) & 0xFFFFFFFF
        for k in range(n_impulses):
            pos, state = uniform2(state)
            z, state = sample_standard_normal(state)
            w = std_per_impulse * z
            impulses[idx, k] = pos
            weights[idx, k] = w
    return impulses, weights


def evaluate_noise2d(P: np.ndarray, seed: int, K: float, sigma2_x: float, sigma2_y: float,
                     kernel_radius: float, n_impulses: int, batch_size: int = BATCH_SIZE,
                     amplitude: float = AMPLITUDE, density: float = DENSITY):
    """
    对 (n,2) 点阵 P 求 2D SCNoise 值与梯度。
    返回 values (n,), grads (n,2)
    """
    n = P.shape[0]
    values = np.zeros(n, dtype=np.float32)
    grads = np.zeros((n, 2), dtype=np.float32)

    # 计算每个点所属的单元格与局部坐标
    norm = P / kernel_radius
    cell = np.floor(norm).astype(np.int64)
    frac = norm - cell

    # 收集所有需要查询的单元格（包含一圈边界），避免边缘缺失
    all_cells = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            neigh = cell + np.array([[dx, dy]], dtype=np.int64)
            for c in neigh:
                all_cells.add((int(c[0]), int(c[1])))

    # 建立扁平索引；0 号保留给“缺失单元格”（零贡献）
    cell_list = sorted(all_cells)
    cell_to_flat = {c: i + 1 for i, c in enumerate(cell_list)}
    cell_arr = np.array(cell_list, dtype=np.int64)

    impulses, weights = precompute_cell_impulses(cell_arr, seed, n_impulses, amplitude, density)

    # 在 0 号索引补零
    impulses = np.concatenate([np.zeros((1, n_impulses, 2), dtype=np.float32), impulses], axis=0)
    weights = np.concatenate([np.zeros((1, n_impulses), dtype=np.float32), weights], axis=0)

    offsets = np.array([[-1, -1], [-1, 0], [-1, 1],
                        [0, -1],  [0, 0],  [0, 1],
                        [1, -1],  [1, 0],  [1, 1]], dtype=np.int64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        P_b = P[start:end]
        cell_b = cell[start:end]
        frac_b = frac[start:end]

        # neighbor_flat: (batch, 9)
        neighbor_flat = np.empty((end - start, 9), dtype=np.int64)
        for oi, off in enumerate(offsets):
            neigh = cell_b + off
            for bi in range(neigh.shape[0]):
                key = (int(neigh[bi, 0]), int(neigh[bi, 1]))
                neighbor_flat[bi, oi] = cell_to_flat.get(key, 0)

        # 取出每个 batch 每个 offset 对应的脉冲位置与权重
        # impulse_pos: (batch, 9, n_impulses, 2)
        impulse_pos = impulses[neighbor_flat]
        impulse_w = weights[neighbor_flat]

        # to_point_norm = frac - offset - impulse_pos
        # 需要扩展维度
        frac_exp = frac_b[:, None, None, :]          # (batch, 1, 1, 2)
        off_exp = offsets[None, :, None, :]          # (1, 9, 1, 2)
        to_norm = frac_exp - off_exp - impulse_pos   # (batch, 9, n_impulses, 2)

        # 世界空间偏移
        to_world = to_norm * kernel_radius

        # 紧支撑掩码：norm^2 < 1
        mask = (to_norm[..., 0] ** 2 + to_norm[..., 1] ** 2) < 1.0

        # 核函数值与导数
        kg = kernel2d(K, to_world, sigma2_x, sigma2_y)  # (batch, 9, n_impulses, 3)
        kg[..., 0] *= mask
        kg[..., 1] *= mask
        kg[..., 2] *= mask

        # 加权求和
        weighted = kg * impulse_w[..., None]            # (batch, 9, n_impulses, 3)
        summed = weighted.sum(axis=(1, 2))              # (batch, 3)

        values[start:end] = summed[:, 0]
        grads[start:end, 0] = summed[:, 1]
        grads[start:end, 1] = summed[:, 2]

    return values, grads


# ---------------------------------------------------------------------------
# 主流程：生成图像与统计报告
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    # 构造 512x512 网格，世界空间 [-1, 1]^2
    x = np.linspace(-1.0, 1.0, RESOLUTION, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, RESOLUTION, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    P = np.stack([X.ravel(), Y.ravel()], axis=-1)

    print(f"[INFO] 开始评估 {RESOLUTION}x{RESOLUTION} = {P.shape[0]} 点的 SCNoise...")
    # 核函数 h 本身振幅为 1，GP 幅度 σ_i 已经编码在脉冲权重里
    values, grads = evaluate_noise2d(
        P, SEED, 1.0, SIGMA2_X, SIGMA2_Y,
        KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL
    )
    elapsed = time.time() - t0
    print(f"[INFO] 评估完成，耗时 {elapsed:.2f} s，{P.shape[0] / elapsed:.0f} 点/秒")

    # reshape
    Z = values.reshape((RESOLUTION, RESOLUTION))
    G = grads.reshape((RESOLUTION, RESOLUTION, 2))
    G_mag = np.sqrt(G[..., 0] ** 2 + G[..., 1] ** 2)

    # 统计信息
    print("\n[统计报告]")
    print(f"  GP 边际标准差 σ_i = {AMPLITUDE:.4f}")
    print(f"  值范围          = [{Z.min():.4f}, {Z.max():.4f}]")
    print(f"  值均值          = {Z.mean():.4f}")
    print(f"  值标准差        = {Z.std():.4f}")
    print(f"  梯度幅度均值    = {G_mag.mean():.4f}")
    print(f"  梯度幅度最大值  = {G_mag.max():.4f}")
    print(f"  理论标准差      = {MAX_DISPLACEMENT:.4f}")

    # 保存标量图
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(Z, extent=[-1, 1, -1, 1], origin="lower", cmap="magma")
    ax.set_title("SCNoise Scalar Field (2D)", color="white")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.tick_params(colors="white")
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    scalar_path = out_dir / "scnoise_scalar.png"
    fig.savefig(scalar_path, dpi=150, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    print(f"\n[输出] 标量图: {scalar_path}")

    # 保存梯度幅度图
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(G_mag, extent=[-1, 1, -1, 1], origin="lower", cmap="inferno")
    ax.set_title("SCNoise Gradient Magnitude", color="white")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.tick_params(colors="white")
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    grad_path = out_dir / "scnoise_gradient.png"
    fig.savefig(grad_path, dpi=150, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    print(f"[输出] 梯度图: {grad_path}")

    # 保存 numpy 数组供后续对拍
    np.save(out_dir / "scnoise_scalar.npy", Z)
    np.save(out_dir / "scnoise_gradient.npy", G)
    print("[输出] Numpy 数组: scnoise_scalar.npy, scnoise_gradient.npy")


# ---------------------------------------------------------------------------
# 简化 hash 版本（用于 C++ 对拍）
# ---------------------------------------------------------------------------
def precompute_cell_impulses_simple(cells: np.ndarray, seed: int, n_impulses: int, amplitude: float, density: float):
    """simple_hash2d 版本，用于 C++ 对拍。"""
    n_cells = cells.shape[0]
    impulses = np.empty((n_cells, n_impulses, 2), dtype=np.float32)
    weights = np.empty((n_cells, n_impulses), dtype=np.float32)
    std_per_impulse = amplitude / np.sqrt(density)

    for idx, (i, j) in enumerate(cells):
        h = simple_hash2d(int(i), int(j), seed)
        state = (h + 1) & 0xFFFFFFFF
        for k in range(n_impulses):
            pos, state = uniform2(state)
            z, state = sample_standard_normal(state)
            w = std_per_impulse * z
            impulses[idx, k] = pos
            weights[idx, k] = w
    return impulses, weights


def evaluate_noise2d_simple(P: np.ndarray, seed: int, K: float, sigma2_x: float, sigma2_y: float,
                            kernel_radius: float, n_impulses: int, batch_size: int = BATCH_SIZE,
                            amplitude: float = AMPLITUDE, density: float = DENSITY):
    """
    使用 simple_hash2d 而非 xxhash，与 C++ 端对齐。
    返回 values (n,), grads (n,2)
    """
    n = P.shape[0]
    values = np.zeros(n, dtype=np.float32)
    grads = np.zeros((n, 2), dtype=np.float32)

    norm = P / kernel_radius
    cell = np.floor(norm).astype(np.int64)
    frac = norm - cell

    all_cells = set()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            neigh = cell + np.array([[dx, dy]], dtype=np.int64)
            for c in neigh:
                all_cells.add((int(c[0]), int(c[1])))

    cell_list = sorted(all_cells)
    cell_to_flat = {c: i + 1 for i, c in enumerate(cell_list)}
    cell_arr = np.array(cell_list, dtype=np.int64)

    impulses, weights = precompute_cell_impulses_simple(cell_arr, seed, n_impulses, amplitude, density)
    impulses = np.concatenate([np.zeros((1, n_impulses, 2), dtype=np.float32), impulses], axis=0)
    weights = np.concatenate([np.zeros((1, n_impulses), dtype=np.float32), weights], axis=0)

    offsets = np.array([[-1, -1], [-1, 0], [-1, 1],
                        [0, -1],  [0, 0],  [0, 1],
                        [1, -1],  [1, 0],  [1, 1]], dtype=np.int64)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        P_b = P[start:end]
        cell_b = cell[start:end]
        frac_b = frac[start:end]

        neighbor_flat = np.empty((end - start, 9), dtype=np.int64)
        for oi, off in enumerate(offsets):
            neigh = cell_b + off
            for bi in range(neigh.shape[0]):
                key = (int(neigh[bi, 0]), int(neigh[bi, 1]))
                neighbor_flat[bi, oi] = cell_to_flat.get(key, 0)

        impulse_pos = impulses[neighbor_flat]
        impulse_w = weights[neighbor_flat]

        frac_exp = frac_b[:, None, None, :]
        off_exp = offsets[None, :, None, :]
        to_norm = frac_exp - off_exp - impulse_pos
        to_world = to_norm * kernel_radius
        mask = (to_norm[..., 0] ** 2 + to_norm[..., 1] ** 2) < 1.0

        kg = kernel2d(K, to_world, sigma2_x, sigma2_y)
        kg[..., 0] *= mask
        kg[..., 1] *= mask
        kg[..., 2] *= mask

        weighted = kg * impulse_w[..., None]
        summed = weighted.sum(axis=(1, 2))

        values[start:end] = summed[:, 0]
        grads[start:end, 0] = summed[:, 1]
        grads[start:end, 1] = summed[:, 2]

    return values, grads


if __name__ == "__main__":
    main()
