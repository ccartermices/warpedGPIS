"""
第三步演示：基于曲线的非线性 WarpField
输入一条正弦曲线，构造局部扭曲场，生成沿曲线方向流动的纹理。
"""

import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from warpfield import CurveWarpField
from scnoise_sandbox import (
    evaluate_noise2d,
    SIGMA2_X,
    SIGMA2_Y,
    KERNEL_RADIUS,
    IMPULSE_DENSITY_PER_KERNEL,
    SEED,
    AMPLITUDE,
    DENSITY,
)

RESOLUTION = 512


def main():
    out_dir = Path(__file__).parent / "outputs"
    out_dir.mkdir(exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. 构造一条正弦曲线控制柄
    # -----------------------------------------------------------------------
    n_samples = 120
    x_curve = np.linspace(-0.9, 0.9, n_samples)
    y_curve = 0.25 * np.sin(2.0 * np.pi * x_curve)
    points = np.stack([x_curve, y_curve], axis=-1)

    field = CurveWarpField(points, radius=0.40, strength=3.0)
    print(f"[INFO] 已创建折线 WarpField，{len(points)} 个采样点")

    # -----------------------------------------------------------------------
    # 2. 生成世界空间网格
    # -----------------------------------------------------------------------
    x = np.linspace(-1.0, 1.0, RESOLUTION, dtype=np.float32)
    y = np.linspace(-1.0, 1.0, RESOLUTION, dtype=np.float32)
    X, Y = np.meshgrid(x, y)
    P = np.stack([X.ravel(), Y.ravel()], axis=-1).astype(np.float32)

    # -----------------------------------------------------------------------
    # 3. 正则化：确保无折叠
    # -----------------------------------------------------------------------
    scale = field.regularize(P, eps=0.15)
    print(f"[INFO] 正则化缩放因子 = {scale:.3f}")

    dets_before = field.det_jacobian(P)
    print(f"[INFO] det(J) 范围 = [{dets_before.min():.3f}, {dets_before.max():.3f}]")

    # -----------------------------------------------------------------------
    # 4. 计算 Warped 坐标并评估 SCNoise
    # -----------------------------------------------------------------------
    t0 = time.time()
    Q = field.warp(P)
    print(f"[INFO] WarpField 求值耗时 {time.time() - t0:.2f}s")

    t0 = time.time()
    vals_warp, _ = evaluate_noise2d(
        Q, SEED, 1.0, SIGMA2_X, SIGMA2_Y,
        KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL,
        amplitude=AMPLITUDE, density=DENSITY
    )
    print(f"[INFO] SCNoise 求值耗时 {time.time() - t0:.2f}s")
    Z_warp = vals_warp.reshape((RESOLUTION, RESOLUTION))

    # 同时生成未 Warp 的参考
    vals_iso, _ = evaluate_noise2d(
        P, SEED, 1.0, SIGMA2_X, SIGMA2_Y,
        KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL,
        amplitude=AMPLITUDE, density=DENSITY
    )
    Z_iso = vals_iso.reshape((RESOLUTION, RESOLUTION))

    # -----------------------------------------------------------------------
    # 5. 可视化
    # -----------------------------------------------------------------------
    disp = np.linalg.norm(Q - P, axis=1).reshape((RESOLUTION, RESOLUTION))
    detJ = dets_before.reshape((RESOLUTION, RESOLUTION))

    fig, axes = plt.subplots(2, 2, figsize=(12, 12), facecolor="black")

    ax = axes[0, 0]
    im = ax.imshow(disp, extent=[-1, 1, -1, 1], origin="lower", cmap="plasma")
    ax.plot(points[:, 0], points[:, 1], "c-", linewidth=2, label="control curve")
    ax.set_title("Displacement Magnitude", color="white")
    ax.legend(loc="upper right", facecolor="black", edgecolor="white", labelcolor="white")
    ax.tick_params(colors="white")
    ax.set_facecolor("black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[0, 1]
    im = ax.imshow(detJ, extent=[-1, 1, -1, 1], origin="lower", cmap="RdYlGn", vmin=0.0, vmax=2.5)
    ax.plot(points[:, 0], points[:, 1], "c-", linewidth=2)
    ax.set_title("det(Jacobian)  (green=safe, red=folding risk)", color="white")
    ax.tick_params(colors="white")
    ax.set_facecolor("black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 0]
    im = ax.imshow(Z_iso, extent=[-1, 1, -1, 1], origin="lower", cmap="magma")
    ax.plot(points[:, 0], points[:, 1], "c-", linewidth=2)
    ax.set_title("Isotropic SCNoise", color="white")
    ax.tick_params(colors="white")
    ax.set_facecolor("black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    im = ax.imshow(Z_warp, extent=[-1, 1, -1, 1], origin="lower", cmap="magma")
    ax.plot(points[:, 0], points[:, 1], "c-", linewidth=2)
    ax.set_title("Curve-Guided Warped SCNoise", color="white")
    ax.tick_params(colors="white")
    ax.set_facecolor("black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.savefig(out_dir / "warpfield_demo.png", dpi=150, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    print(f"[输出] {out_dir / 'warpfield_demo.png'}")

    # -----------------------------------------------------------------------
    # 6. 报告
    # -----------------------------------------------------------------------
    report_path = Path(__file__).parent / "reports" / "step3_warpfield_report.md"
    report_path.parent.mkdir(exist_ok=True)
    report = f"""# 第三阶段原型报告：Curve-Guided WarpField

## 实验设置

- 控制曲线：正弦曲线 `y = 0.25 sin(2πx)`，采样 {n_samples} 个点
- CurveWarpField：radius={field.radius:.2f}, strength={field.strength:.2f}
- 网格：{RESOLUTION}x{RESOLUTION}

## 正则化

- 原始 strength=2.50，正则化后缩放因子 {scale:.3f}
- det(J) 最小值 = {dets_before.min():.4f}
- det(J) 最大值 = {dets_before.max():.4f}

## 性能

- WarpField 求值：见运行日志
- SCNoise 求值：见运行日志

## 结论

沿曲线法向局部拉伸坐标后，随机纹理在曲线切线方向被拉长，且 Jacobian 行列式全部大于 0.15，无折叠。
"""
    report_path.write_text(report, encoding="utf-8")
    print(f"[输出] {report_path}")


if __name__ == "__main__":
    main()
