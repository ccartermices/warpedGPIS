#include <warped_gpis/scnoise.hpp>
#include <warped_gpis/warp.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>

using namespace wgp;

int main(int argc, char** argv) {
    // 默认参数与 Python 对拍脚本一致
    int res = 64;
    if (argc > 1) res = std::atoi(argv[1]);

    uint32_t seed = 2026;
    float kernel_radius = 0.1f;
    float sigma_frac = 0.2f;
    float sigma2 = (sigma_frac * kernel_radius) * (sigma_frac * kernel_radius);
    int n_impulses = 8;
    float Ki = static_cast<float>(M_PI) * sigma2;
    float amplitude = 1.0f / std::sqrt(Ki);
    float density = static_cast<float>(n_impulses) / (kernel_radius * kernel_radius);

    float angle = 45.0f;
    float stretch = 2.5f;
    float M[4];
    make_linear_warp_matrix_2d(angle, stretch, M);

    SCNoise2D noise(seed, 1.0f, sigma2, sigma2, kernel_radius, n_impulses, amplitude, density);

    std::vector<Vec2f> points;
    points.reserve(res * res);
    for (int y = 0; y < res; ++y) {
        for (int x = 0; x < res; ++x) {
            float px = -1.0f + 2.0f * x / (res - 1.0f);
            float py = -1.0f + 2.0f * y / (res - 1.0f);
            Vec2f p = {px, py};
            points.push_back(apply_linear_warp(M, p));
        }
    }

    auto values = noise.evaluate_batch(points);

    std::ofstream out("cpp_noise_out.bin", std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    out.close();

    float vmin = values[0], vmax = values[0];
    for (float v : values) {
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
    }

    std::cout << "C++ SCNoise2D\n";
    std::cout << "  resolution: " << res << "x" << res << "\n";
    std::cout << "  points: " << points.size() << "\n";
    std::cout << "  value range: [" << vmin << ", " << vmax << "]\n";
    std::cout << "  written: cpp_noise_out.bin\n";
    return 0;
}
