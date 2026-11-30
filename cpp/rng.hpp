#pragma once
#include <cstdint>
#include <cmath>

namespace wgp {

// LCG uniform01，与 Python lcg_uniform01 对齐：
// state = state * 1664525u + 1013904223u
inline float lcg_uniform01(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return static_cast<float>(state) / static_cast<float>(0xFFFFFFFFu);
}

// 返回 [0,1)^2 均匀采样
inline void uniform2(uint32_t& state, float& out_x, float& out_y) {
    out_x = lcg_uniform01(state);
    out_y = lcg_uniform01(state);
}

inline void uniform3(uint32_t& state, float& out_x, float& out_y, float& out_z) {
    out_x = lcg_uniform01(state);
    out_y = lcg_uniform01(state);
    out_z = lcg_uniform01(state);
}

// Box-Muller 生成一个标准正态
inline float sample_standard_normal(uint32_t& state) {
    float u1, u2;
    do {
        u1 = lcg_uniform01(state);
    } while (u1 <= 1e-12f);
    u2 = lcg_uniform01(state);
    float mag = std::sqrt(-2.0f * std::log(u1));
    return mag * std::cos(2.0f * 3.14159265358979323846f * u2);
}

} // namespace wgp
