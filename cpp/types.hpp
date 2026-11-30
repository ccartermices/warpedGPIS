#pragma once
#include <array>
#include <cmath>

namespace wgp {

template <typename T, size_t N>
using Vec = std::array<T, N>;

using Vec2f = Vec<float, 2>;
using Vec3f = Vec<float, 3>;
using Vec2i = Vec<int, 2>;
using Vec3i = Vec<int, 3>;

inline float dot(const Vec2f& a, const Vec2f& b) {
    return a[0] * b[0] + a[1] * b[1];
}

inline Vec2f operator+(const Vec2f& a, const Vec2f& b) {
    return {a[0] + b[0], a[1] + b[1]};
}
inline Vec2f operator-(const Vec2f& a, const Vec2f& b) {
    return {a[0] - b[0], a[1] - b[1]};
}
inline Vec2f operator*(const Vec2f& a, float s) {
    return {a[0] * s, a[1] * s};
}

inline Vec3f operator+(const Vec3f& a, const Vec3f& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
inline Vec3f operator-(const Vec3f& a, const Vec3f& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
inline Vec3f operator*(const Vec3f& a, float s) {
    return {a[0] * s, a[1] * s, a[2] * s};
}

} // namespace wgp
