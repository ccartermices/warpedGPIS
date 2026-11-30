#pragma once
#include <cstdint>

namespace wgp {

// 与 Python 端 simple_hash2d / simple_hash3d 对齐的确定性 hash。
inline uint32_t simple_hash2d(int32_t i, int32_t j, uint32_t seed) {
    uint32_t h = (static_cast<uint32_t>(i) * 73856093u) ^
                 (static_cast<uint32_t>(j) * 19349663u) ^
                 seed;
    h = (h ^ (h >> 13)) * 0x5bd1e995u;
    h = (h ^ (h >> 15));
    return h;
}

inline uint32_t simple_hash3d(int32_t i, int32_t j, int32_t k, uint32_t seed) {
    uint32_t h = (static_cast<uint32_t>(i) * 73856093u) ^
                 (static_cast<uint32_t>(j) * 19349663u) ^
                 (static_cast<uint32_t>(k) * 83492791u) ^
                 seed;
    h = (h ^ (h >> 13)) * 0x5bd1e995u;
    h = (h ^ (h >> 15));
    return h;
}

} // namespace wgp
