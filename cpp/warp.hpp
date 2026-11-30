#pragma once
#include "types.hpp"
#include <cmath>

namespace wgp {

// 2D 线性 warp 矩阵：angle_deg 度旋转 + stretch 倍单轴拉伸
inline void make_linear_warp_matrix_2d(float angle_deg, float stretch, float M[4]) {
    float a = angle_deg * 3.14159265358979323846f / 180.0f;
    float c = std::cos(a);
    float s = std::sin(a);
    // R @ diag(stretch, 1) @ R^T
    M[0] = c * c * stretch + s * s;
    M[1] = c * s * (stretch - 1.0f);
    M[2] = M[1];
    M[3] = s * s * stretch + c * c;
}

inline Vec2f apply_linear_warp(const float M[4], const Vec2f& p) {
    return {
        M[0] * p[0] + M[1] * p[1],
        M[2] * p[0] + M[3] * p[1]
    };
}

} // namespace wgp
