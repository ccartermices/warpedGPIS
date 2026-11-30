#pragma once
#include "hash.hpp"
#include "rng.hpp"
#include "types.hpp"
#include <vector>
#include <unordered_map>
#include <cmath>
#include <cstdint>

namespace wgp {

struct SCNoise2DResult {
    float value;
    Vec2f grad;
};

inline void kernel2d(float K, float x, float y, float sigma2_x, float sigma2_y,
                     float& out_f, float& out_dfdx, float& out_dfdy) {
    float r2 = (x * x) / sigma2_x + (y * y) / sigma2_y;
    float f = K * std::exp(-0.5f * r2);
    out_f = f;
    out_dfdx = -(x / sigma2_x) * f;
    out_dfdy = -(y / sigma2_y) * f;
}

class SCNoise2D {
public:
    SCNoise2D(uint32_t seed, float K, float sigma2_x, float sigma2_y,
              float kernel_radius, int n_impulses, float amplitude, float density)
        : seed_(seed), K_(K), sigma2_x_(sigma2_x), sigma2_y_(sigma2_y),
          kernel_radius_(kernel_radius), n_impulses_(n_impulses),
          amplitude_(amplitude), density_(density) {}

    SCNoise2DResult evaluate(float px, float py) const {
        float norm_x = px / kernel_radius_;
        float norm_y = py / kernel_radius_;
        int cell_x = static_cast<int>(std::floor(norm_x));
        int cell_y = static_cast<int>(std::floor(norm_y));
        float frac_x = norm_x - static_cast<float>(cell_x);
        float frac_y = norm_y - static_cast<float>(cell_y);

        float value = 0.0f;
        float dfdx = 0.0f;
        float dfdy = 0.0f;
        float std_per_impulse = amplitude_ / std::sqrt(density_);

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int ci = cell_x + dx;
                int cj = cell_y + dy;

                uint32_t h = simple_hash2d(ci, cj, seed_);
                uint32_t state = (h + 1) & 0xFFFFFFFFu;

                for (int k = 0; k < n_impulses_; ++k) {
                    float ix, iy;
                    uniform2(state, ix, iy);
                    float z = sample_standard_normal(state);
                    float w = std_per_impulse * z;

                    float to_x = frac_x - static_cast<float>(dx) - ix;
                    float to_y = frac_y - static_cast<float>(dy) - iy;

                    if (to_x * to_x + to_y * to_y >= 1.0f) continue;

                    float f, gx, gy;
                    kernel2d(K_, to_x * kernel_radius_, to_y * kernel_radius_,
                             sigma2_x_, sigma2_y_, f, gx, gy);

                    value += w * f;
                    dfdx += w * gx;
                    dfdy += w * gy;
                }
            }
        }

        return {value, {dfdx, dfdy}};
    }

    // 批量求值，便于对拍
    std::vector<float> evaluate_batch(const std::vector<Vec2f>& points) const {
        std::vector<float> out(points.size());
        for (size_t i = 0; i < points.size(); ++i) {
            out[i] = evaluate(points[i][0], points[i][1]).value;
        }
        return out;
    }

private:
    uint32_t seed_;
    float K_;
    float sigma2_x_;
    float sigma2_y_;
    float kernel_radius_;
    int n_impulses_;
    float amplitude_;
    float density_;
};

} // namespace wgp
