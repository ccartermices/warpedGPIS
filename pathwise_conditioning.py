"""
Pathwise Conditioning（路径条件作用）原型。

对 2D GP 场施加“值 + 梯度”约束：
    f(c_i)    = v_i
    ∇f(c_i)   = g_i

通过求解小型线性系统 K α = residual，得到修正项 δ(p)，
使得 f_cond(p) = f_prior(p) + δ(p) 严格满足所有约束。
"""

import numpy as np


class PathwiseConditioner:
    """
    基于平稳高斯核 k(r) = exp(-||r||^2 / (4 σ^2)) 的路径条件作用。
    """

    def __init__(self, sigma: float, jitter: float = 1e-5):
        self.sigma = float(sigma)
        self.sigma2 = sigma ** 2
        self.jitter = jitter
        self.constraints = []  # list of dicts

    def add_constraint(self, position, value: float, gradient):
        """
        添加一个约束点。
        position: (2,) 或 (3,)
        value:    标量目标值
        gradient: (2,) 或 (3,) 目标梯度
        """
        self.constraints.append({
            "position": np.asarray(position, dtype=float),
            "value": float(value),
            "gradient": np.asarray(gradient, dtype=float),
        })

    def clear(self):
        self.constraints.clear()

    def _kernel(self, r: np.ndarray) -> np.ndarray:
        """r: (..., d)，返回 k(r) = exp(-||r||^2 / (4σ^2))。"""
        return np.exp(-np.sum(r ** 2, axis=-1) / (4.0 * self.sigma2))

    def _build_system(self) -> tuple:
        """
        构造 K 矩阵与 residual 向量。
        每个约束贡献 3 个方程（值 + 2 个梯度分量）。
        返回 K (3N,3N), residual (3N,), prior_values (N,), prior_grads (N,2)
        """
        N = len(self.constraints)
        dim = self.constraints[0]["position"].shape[0]
        assert dim == 2, "当前原型只支持 2D"

        M = 3 * N
        K = np.zeros((M, M), dtype=float)
        residual = np.zeros(M, dtype=float)

        positions = np.stack([c["position"] for c in self.constraints])
        targets_v = np.array([c["value"] for c in self.constraints])
        targets_g = np.stack([c["gradient"] for c in self.constraints])

        # 这里先占位，prior 由外部传入；实际在 condition 里组装
        return N, positions, targets_v, targets_g, K, residual

    def condition(self, P: np.ndarray, f_prior: np.ndarray, grad_prior: np.ndarray,
                  f_at_constraints: np.ndarray = None, grad_at_constraints: np.ndarray = None):
        """
        输入：
            P:         (Np, 2)  查询点
            f_prior:   (Np,)    先验标量值
            grad_prior:(Np, 2)   先验梯度
            f_at_constraints:   (N,) 先验值在**约束点坐标**上的直接采样（推荐）
            grad_at_constraints:(N,2) 先验梯度在约束点坐标上的直接采样
        输出：
            f_cond, grad_cond

        说明：修正项 δ 的插值恒等式 δ(c_j) = target_j - f(c_j) 建立在**约束点坐标 c_j** 上。
        若 fC 改用最近的查询点近似（不传 f_at_constraints 时的回退路径），
        则残差恒等式落在 c_j 而先验取自邻点，手柄处会出现约等于场在
        两处取值之差的伪误差。
        """
        if len(self.constraints) == 0:
            return f_prior.copy(), grad_prior.copy()

        N = len(self.constraints)
        dim = 2
        M = 3 * N

        positions = np.stack([c["position"] for c in self.constraints])
        targets_v = np.array([c["value"] for c in self.constraints])
        targets_g = np.stack([c["gradient"] for c in self.constraints])

        if f_at_constraints is None:
            # 回退路径：取最近查询点（近似），残差恒等式与先验采样点不一致
            idx = np.argmin(np.linalg.norm(P[:, None, :] - positions[None, :, :], axis=2), axis=0)
            fC = f_prior[idx]
            gC = grad_prior[idx]
        else:
            fC = np.asarray(f_at_constraints, dtype=float).reshape(N)
            gC = np.asarray(grad_at_constraints, dtype=float).reshape(N, 2)

        residual = np.empty(M, dtype=float)
        residual[0::3] = targets_v - fC
        residual[1::3] = targets_g[:, 0] - gC[:, 0]
        residual[2::3] = targets_g[:, 1] - gC[:, 1]

        # 构造 K
        K = np.zeros((M, M), dtype=float)
        for i in range(N):
            for j in range(N):
                r = positions[j] - positions[i]
                k = self._kernel(r)
                rx, ry = r

                # 行 j, 列 i 的 3x3 块
                block = np.zeros((3, 3), dtype=float)
                block[0, 0] = k
                block[0, 1] = rx / (2 * self.sigma2) * k
                block[0, 2] = ry / (2 * self.sigma2) * k

                block[1, 0] = -rx / (2 * self.sigma2) * k
                block[2, 0] = -ry / (2 * self.sigma2) * k

                block[1, 1] = (1.0 / (2 * self.sigma2) - rx * rx / (4 * self.sigma2 ** 2)) * k
                block[1, 2] = (-rx * ry / (4 * self.sigma2 ** 2)) * k
                block[2, 1] = block[1, 2]
                block[2, 2] = (1.0 / (2 * self.sigma2) - ry * ry / (4 * self.sigma2 ** 2)) * k

                K[j * 3:(j + 1) * 3, i * 3:(i + 1) * 3] = block

        # 加 jitter 改善条件数
        K += np.eye(M) * self.jitter

        alpha = np.linalg.solve(K, residual)

        delta, delta_grad = self._delta(P, alpha, positions)

        # 在**约束点坐标**上度量条件化后场的残差（诊断口径，与网格采样无关）
        delta_C, delta_grad_C = self._delta(positions, alpha, positions)
        self.handle_residual = (
            float(np.sqrt(np.mean((fC + delta_C - targets_v) ** 2))),
            float(np.sqrt(np.mean((gC + delta_grad_C - targets_g) ** 2))),
        )

        return f_prior + delta, grad_prior + delta_grad

    def _delta(self, P: np.ndarray, alpha: np.ndarray, positions: np.ndarray):
        """修正项 δ(p) 及其梯度。positions 为约束点坐标 (N,2)。"""
        a = alpha[0::3]                 # (N,)
        b = np.stack([alpha[1::3], alpha[2::3]], axis=1)  # (N,2)

        # r_i = P - positions[i] -> shape (N, Np, 2)
        r = P[None, :, :] - positions[:, None, :]
        k = self._kernel(r)             # (N, Np)

        # δ = Σ_i [ a_i k_i + b_i · (r_i/(2σ^2) k_i) ]
        r_k = r / (2.0 * self.sigma2) * k[..., None]   # (N, Np, 2)
        delta = np.sum(a[:, None] * k, axis=0) + np.sum(np.sum(b[:, None, :] * r_k, axis=2), axis=0)

        # δ 的梯度
        # term1: a_i * (-r_i/(2σ^2) k_i)
        term1 = -np.sum(a[:, None, None] * r_k, axis=0)  # (Np,2)

        # term2: Σ_i M_i @ b_i, M_i = k_i [ I/(2σ^2) - r_i r_i^T / (4σ^4) ]
        I2 = np.eye(2) / (2.0 * self.sigma2)
        rr = r[:, :, :, None] * r[:, :, None, :]         # (N,Np,2,2)
        M_i = k[:, :, None, None] * (I2[None, None, :, :] - rr / (4.0 * self.sigma2 ** 2))
        term2 = np.sum(M_i @ b[:, None, :, None], axis=0).squeeze(-1)  # (Np,2)

        return delta, term1 + term2


if __name__ == "__main__":
    # 简单自检：对单个约束，field 在该点的值与梯度是否匹配
    from scnoise_sandbox import evaluate_noise2d, SIGMA2_X, SIGMA2_Y, KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL, SEED, AMPLITUDE, DENSITY

    sigma = np.sqrt(SIGMA2_X)
    P = np.random.rand(2000, 2).astype(np.float32) * 2.0 - 1.0
    f_prior, grad_prior = evaluate_noise2d(P, SEED, 1.0, SIGMA2_X, SIGMA2_Y, KERNEL_RADIUS, IMPULSE_DENSITY_PER_KERNEL, amplitude=AMPLITUDE, density=DENSITY)

    cond = PathwiseConditioner(sigma=sigma)
    cond.add_constraint(position=np.array([0.0, 0.0]), value=1.5, gradient=np.array([0.0, 0.0]))

    f_cond, grad_cond = cond.condition(P, f_prior, grad_prior)

    idx = np.argmin(np.linalg.norm(P - np.array([0.0, 0.0]), axis=1))
    print("约束点先验值/梯度:", f_prior[idx], grad_prior[idx])
    print("约束点条件后值/梯度:", f_cond[idx], grad_cond[idx])
