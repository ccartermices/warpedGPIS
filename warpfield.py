"""
WarpField API 草案（2D 原型）

支持：
- 由曲线采样点构造的非线性扭曲场 W(p)
- 解析 Jacobian J(p) = dW/dp
- 折叠检测 det(J) 与强度自动正则化
"""

from typing import List, Union
import numpy as np


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def perp2d(t: np.ndarray) -> np.ndarray:
    """2D 切线 t 逆时针旋转 90° 得到法向 n。"""
    t = np.asarray(t, dtype=float)
    return np.array([-t[1], t[0]], dtype=float)


def smoothstep(t: np.ndarray) -> np.ndarray:
    """C^1 光滑衰减：1-3t^2+2t^3，t 已钳位到 [0,1]。"""
    t = np.clip(t, 0.0, 1.0)
    return 1.0 - 3.0 * t ** 2 + 2.0 * t ** 3


def dsmoothstep_dt(t: np.ndarray) -> np.ndarray:
    """smoothstep 对 t 的导数。"""
    t = np.clip(t, 0.0, 1.0)
    return -6.0 * t + 6.0 * t ** 2


# ---------------------------------------------------------------------------
# 曲线控制柄
# ---------------------------------------------------------------------------
class CurveHandle:
    """
    曲线上的一个局部控制柄。

    - center:  中心点（世界空间）
    - tangent: 曲线在该点切线方向（单位向量）
    - radius:  影响半径
    - strength: 沿法向的拉伸强度；>1 表示沿切线方向拉长纹理
    """

    def __init__(self, center, tangent, radius=0.35, strength=2.0):
        self.center = np.asarray(center, dtype=float)
        self.tangent = np.asarray(tangent, dtype=float)
        norm = np.linalg.norm(self.tangent)
        if norm < 1e-9:
            raise ValueError("tangent 不能为零向量")
        self.tangent /= norm
        self.normal = perp2d(self.tangent)
        self.radius = float(radius)
        self.strength = float(strength)


# ---------------------------------------------------------------------------
# WarpField
# ---------------------------------------------------------------------------
class WarpField:
    """
    非线性扭曲场：W(p) = p + Σ d_i(p)

    每个控制柄产生的位移为：
        d_i(p) = (s_i - 1) · w_i(||p - c_i||) · ((p - c_i)·n_i) · n_i

    含义：在曲线法向上做局部拉伸/压缩，切向保持不变。
    """

    def __init__(self, handles: List[CurveHandle]):
        self.handles: List[CurveHandle] = list(handles)

    def warp(self, P: np.ndarray) -> np.ndarray:
        """
        输入 P (N,2)，输出 W(P) (N,2)。
        """
        P = np.asarray(P, dtype=float)
        W = P.copy()
        for h in self.handles:
            v = P - h.center[None, :]
            r = np.linalg.norm(v, axis=1)
            t = r / h.radius
            w = smoothstep(t)
            vn = np.dot(v, h.normal)
            W += (h.strength - 1.0) * w[:, None] * vn[:, None] * h.normal[None, :]
        return W

    def jacobian(self, P: np.ndarray) -> np.ndarray:
        """
        输入 P (N,2)，输出 J(N,2,2)，其中 J[i] = dW/dp 在 P[i] 处。
        """
        P = np.asarray(P, dtype=float)
        N = P.shape[0]
        J = np.tile(np.eye(2, dtype=float)[None, :, :], (N, 1, 1))

        for h in self.handles:
            v = P - h.center[None, :]          # (N,2)
            r = np.linalg.norm(v, axis=1)      # (N,)
            t = r / h.radius                   # (N,)

            w = smoothstep(t)                  # (N,)
            dw_dt = dsmoothstep_dt(t)          # (N,)

            # 避免 r=0 处除零
            safe_r = np.where(r < 1e-12, 1.0, r)
            dw_dp = (dw_dt / h.radius)[:, None] * (v / safe_r[:, None])  # (N,2)

            # 在 r=0 处，径向导数应为 0
            dw_dp[r < 1e-12, :] = 0.0

            vn = np.dot(v, h.normal)           # (N,)
            n = h.normal                        # (2,)

            # 第一项：w * n n^T
            term1 = w[:, None, None] * np.outer(n, n)[None, :, :]         # (N,2,2)
            # 第二项：vn * n ⊗ dw/dp
            outer = (n[None, :, None] * dw_dp[:, None, :])               # (N,2,2)
            term2 = vn[:, None, None] * outer

            J += (h.strength - 1.0) * (term1 + term2)

        return J

    def det_jacobian(self, P: np.ndarray) -> np.ndarray:
        """det(J(p))。"""
        J = self.jacobian(P)
        return J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]

    def regularize(self, P: np.ndarray, eps: float = 0.15, max_iter: int = 20):
        """
        自动降低所有控制柄的 strength，直到 min(det(J)) >= eps。
        返回实际使用的缩放因子。
        """
        scale = 1.0
        original_strengths = [h.strength for h in self.handles]

        for _ in range(max_iter):
            dets = self.det_jacobian(P)
            min_det = dets.min()
            if min_det >= eps:
                break
            # 过于保守地降低强度
            scale *= 0.85
            for h, s in zip(self.handles, original_strengths):
                h.strength = 1.0 + (s - 1.0) * scale
        return scale

    @staticmethod
    def from_polyline(points: np.ndarray, radius=0.35, strength=2.0) -> "WarpField":
        """
        从折线顶点构造 WarpField，每个顶点一个 CurveHandle。
        切线由相邻顶点平均得到。
        """
        points = np.asarray(points, dtype=float)
        if len(points) < 2:
            raise ValueError("折线至少需要 2 个点")

        handles = []
        for i in range(len(points)):
            if i == 0:
                tangent = points[1] - points[0]
            elif i == len(points) - 1:
                tangent = points[-1] - points[-2]
            else:
                tangent = points[i + 1] - points[i - 1]
            handles.append(CurveHandle(points[i], tangent, radius, strength))

        return WarpField(handles)


# ---------------------------------------------------------------------------
# 数值 Jacobian 验证（用于单元测试）
# ---------------------------------------------------------------------------
def numerical_jacobian(field: WarpField, p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """对单个点 p (2,) 做中心差分验证 J。"""
    p = np.asarray(p, dtype=float).reshape(1, 2)
    J_num = np.zeros((2, 2), dtype=float)
    for i in range(2):
        dp = np.zeros((1, 2))
        dp[0, i] = eps
        f_plus = field.warp(p + dp)[0]
        f_minus = field.warp(p - dp)[0]
        J_num[:, i] = (f_plus - f_minus) / (2.0 * eps)
    return J_num


# ---------------------------------------------------------------------------
# 基于折线最近投影的 WarpField（推荐用于曲线）
# ---------------------------------------------------------------------------
class CurveWarpField:
    """
    把折线当作一条“管道”：每个查询点投影到折线上最近点，
    沿法向做局部拉伸。无控制柄重叠问题，Jacobian 解析、稳定。

    位移：
        d(p) = (s - 1) · w(r/R) · ((p - q)·n) · n
    其中 q 是 p 在折线上的最近投影，n 是该处法向。

    Jacobian：
        J = I + (s - 1) · (w + r·w') · n n^T
        det(J) = 1 + (s - 1)·(w + r·w')
    因此只要 s > 0，就不会有折叠。
    """

    def __init__(self, points: np.ndarray, radius: float = 0.35, strength: float = 2.5):
        self.points = np.asarray(points, dtype=float)
        if self.points.shape[0] < 2:
            raise ValueError("折线至少需要 2 个点")

        self.a = self.points[:-1]                       # (M-1, 2)
        self.b = self.points[1:]                        # (M-1, 2)
        self.seg = self.b - self.a                      # (M-1, 2)
        self.seg_len2 = np.sum(self.seg ** 2, axis=1)   # (M-1,)
        self.tangents = self.seg / np.sqrt(self.seg_len2)[:, None]
        self.radius = float(radius)
        self.strength = float(strength)

    def _project(self, P: np.ndarray):
        """返回每个点在折线上的最近投影 q、切线 t、法线 n、距离 r。"""
        P = np.asarray(P, dtype=float)
        # P: (N,2), a: (M-1,2) -> diff: (N, M-1, 2)
        diff = P[:, None, :] - self.a[None, :, :]
        # 投影参数 t = dot(diff, seg) / |seg|^2
        t = np.sum(diff * self.seg[None, :, :], axis=2) / self.seg_len2[None, :]
        t = np.clip(t, 0.0, 1.0)
        # 最近点
        q = self.a[None, :, :] + t[:, :, None] * self.seg[None, :, :]
        # 到各段距离的平方
        d2 = np.sum((P[:, None, :] - q) ** 2, axis=2)
        idx = np.argmin(d2, axis=1)
        N = P.shape[0]
        q_best = q[np.arange(N), idx, :]
        t_best = self.tangents[idx]
        n_best = np.stack([-t_best[:, 1], t_best[:, 0]], axis=1)
        r = np.sqrt(d2[np.arange(N), idx])
        return q_best, t_best, n_best, r

    def warp(self, P: np.ndarray) -> np.ndarray:
        q, t, n, r = self._project(P)
        v = P - q
        w = smoothstep(r / self.radius)
        vn = np.sum(v * n, axis=1)
        return P + (self.strength - 1.0) * w[:, None] * vn[:, None] * n

    def jacobian(self, P: np.ndarray) -> np.ndarray:
        _, t, n, r = self._project(P)
        N = P.shape[0]
        u = r / self.radius
        w = smoothstep(u)
        dw_du = dsmoothstep_dt(u)
        # w + r * dw/dr = w + u * dw_du
        alpha = w + u * dw_du

        J = np.tile(np.eye(2, dtype=float)[None, :, :], (N, 1, 1))
        outer = n[:, :, None] * n[:, None, :]  # (N,2,2)
        J += (self.strength - 1.0) * alpha[:, None, None] * outer
        return J

    def det_jacobian(self, P: np.ndarray) -> np.ndarray:
        _, _, n, r = self._project(P)
        u = r / self.radius
        w = smoothstep(u)
        dw_du = dsmoothstep_dt(u)
        alpha = w + u * dw_du
        return 1.0 + (self.strength - 1.0) * alpha

    def regularize(self, P: np.ndarray, eps: float = 0.15):
        """在保持无折叠的前提下，尽量保留 strength。"""
        _, _, _, r = self._project(P)
        u = r / self.radius
        w = smoothstep(u)
        dw_du = dsmoothstep_dt(u)
        alpha = w + u * dw_du
        alpha_min = alpha.min()

        # det = 1 + (s-1) * alpha; 若 alpha_min < 0，需限制 s 使得 det_min >= eps
        if alpha_min >= 0.0:
            return 1.0
        s_max = 1.0 + (eps - 1.0) / alpha_min
        if self.strength <= s_max:
            return 1.0
        scale = (s_max - 1.0) / (self.strength - 1.0)
        self.strength = s_max
        return scale


# ---------------------------------------------------------------------------
# 闭式 ε-正则化 CurveWarpField（构造性 Theorem 3，AA2 白盒化）
# ---------------------------------------------------------------------------
class RegularizedCurveWarpField(CurveWarpField):
    """
    逐点 det 预算保证的曲线扭曲场。

    设计空间备注（step23d 实测）：对位移做线性混合 d_ε = β·d（β 由 det_raw 线性
    映射）会因 ∇β 交叉项 u·(βw)' 引入巨大压缩，min det 可达深负——位移空间混合
    不可用。正确构造是在**各向异性剖面空间**做下钳位，并用补偿环恢复紧支撑：

        α_reg(u) = max(α_c(u), α_ε)          u ∈ [0,1],  α_ε = (ε−1)/(s−1)
        α_reg(u) = −ρ(u)                     u ∈ (1, 1+Δ]   （补偿被钳位救起的
                                             正质量 m，使 ∫α_reg = 0 → 紧支撑）
        α_reg(u) = 0                         u > 1+Δ

    位移 d(p) = (s−1)·G(u)·vn·n，G(u) = (1/u)∫₀^u α_reg(t)dt（C¹，G(0)=1）。
    直线段内解析 Jacobian：J = I + (s−1)·α_reg(u)·nnᵀ
    ⇒ det J = 1 + (s−1)·α_reg(u) ≥ ε **逐点成立**（α_reg ≥ α_ε 处处）。

    语义：核心拉伸区（det_raw ≥ 1）完全保留；压缩区只把 det_raw < ε 的部分
    抬升到恰好 ε（"几何预算"）；预算外（钳位环）纹理被均匀 ε 压缩——艺术家
    失去精细控制（诚实饱和，而非折叠）。
    """

    def __init__(self, points, radius=0.35, strength=2.5, eps=0.15,
                 n_grid=4096, margin=2.2):
        super().__init__(points, radius=radius, strength=strength)
        if self.strength <= 1.0:
            raise ValueError("strength > 1 required")
        if not (0.0 < eps < 1.0):
            raise ValueError("eps must be in (0,1)")
        self.eps = float(eps)

        s = self.strength
        alpha_eps = (eps - 1.0) / (s - 1.0)          # 负数

        # 细网格上构造 α_reg
        u = np.linspace(0.0, 1.0, n_grid)
        w = smoothstep(u)
        dw = dsmoothstep_dt(u)
        alpha_c = w + u * dw                          # 1 − 9u² + 8u³
        a_reg = np.maximum(alpha_c, alpha_eps)
        # 被钳位救起的正质量（需在 u>1 的补偿环中偿还）
        m = float(np.trapezoid(np.maximum(alpha_eps - alpha_c, 0.0), u)) \
            if hasattr(np, "trapezoid") else float(np.trapz(np.maximum(alpha_eps - alpha_c, 0.0), u))

        if m > 1e-12:
            rho_max = (1.0 - eps) / (s - 1.0)         # 补偿环峰值约束: 1−(s−1)ρ ≥ ε
            delta = margin * m / rho_max
            # 归一化 [t(1−t)]² 补偿形状（C¹：两端值为 0、导数为 0），峰值为 1.875·均值
            ub = np.linspace(1.0, 1.0 + delta, n_grid)
            t = (ub - 1.0) / delta
            shape = 30.0 * t ** 2 * (1.0 - t) ** 2
            rho = (m / delta) * shape
            a_out = -rho
            u_end = 1.0 + delta
        else:
            ub = np.array([1.0, 1.0000001])
            a_out = np.array([0.0, 0.0])
            u_end = 1.0

        self.u_grid = np.concatenate([u[:-1], ub])    # 无重复接缝
        self.a_grid = np.concatenate([a_reg[:-1], a_out])
        self.u_end = u_end
        # G(u) = (1/u)∫₀^u α_reg dt（累积梯形），G(0) := α_reg(0) = 1
        cum = np.concatenate([[0.0], np.cumsum(
            0.5 * (self.a_grid[1:] + self.a_grid[:-1]) * np.diff(self.u_grid))])
        self.G_grid = np.concatenate([[1.0], cum[1:] / self.u_grid[1:]])
        # PCHIP C¹ 插值（u > u_end → 0）
        from scipy.interpolate import PchipInterpolator
        self._a_fun = PchipInterpolator(self.u_grid, self.a_grid, extrapolate=False)
        self._G_fun = PchipInterpolator(self.u_grid, self.G_grid, extrapolate=False)
        self.G_end = float(self.G_grid[-1])           # ≈ 0（质量守恒，脚本中验证）

    def _profile(self, u):
        """返回 α_reg(u), G(u)。u ≥ u_end → (0, 0)。"""
        u = np.asarray(u, dtype=float)
        a = np.where(u < self.u_end, self._a_fun(np.minimum(u, self.u_end)), 0.0)
        G = np.where(u < self.u_end, self._G_fun(np.minimum(u, self.u_end)), 0.0)
        return a, G

    def warp(self, P):
        q, t, n, r = self._project(P)
        v = P - q
        u = r / self.radius
        _, G = self._profile(u)
        vn = np.sum(v * n, axis=1)
        return P + (self.strength - 1.0) * G[:, None] * vn[:, None] * n

    def jacobian(self, P):
        _, t, n, r = self._project(P)
        u = r / self.radius
        a, _ = self._profile(u)
        N = P.shape[0]
        J = np.tile(np.eye(2, dtype=float)[None, :, :], (N, 1, 1))
        outer = n[:, :, None] * n[:, None, :]
        J += (self.strength - 1.0) * a[:, None, None] * outer
        return J

    def det_jacobian(self, P):
        _, _, _, r = self._project(P)
        u = r / self.radius
        a, _ = self._profile(u)
        return 1.0 + (self.strength - 1.0) * a


if __name__ == "__main__":
    # 简单自检
    pts = np.array([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]], dtype=float)
    wf = WarpField.from_polyline(pts, radius=0.4, strength=2.0)

    test_p = np.array([[0.0, 0.2]])
    J_ana = wf.jacobian(test_p)[0]
    J_num = numerical_jacobian(wf, test_p[0])

    print("解析 Jacobian:\n", J_ana)
    print("数值 Jacobian:\n", J_num)
    print("误差 Frobenius:", np.linalg.norm(J_ana - J_num))

    dets = wf.det_jacobian(np.random.rand(1000, 2) * 2 - 1)
    print("1000 随机点 det(J) min/max:", dets.min(), dets.max())

    print("\n--- CurveWarpField 自检 ---")
    cwf = CurveWarpField(pts, radius=0.4, strength=3.0)
    test_q = np.array([[0.0, 0.15]])
    print("det(J):", cwf.det_jacobian(test_q))
    print("解析 J:\n", cwf.jacobian(test_q)[0])
    print("数值 J:\n", numerical_jacobian(cwf, test_q[0]))
