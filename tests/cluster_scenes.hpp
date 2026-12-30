#pragma once
#include <cmath>
#include <random>
#include <vector>

#include "voxelrake/voxel_key.hpp"

inline std::vector<voxelrake::Point4> random_cube(std::uint32_t n, float half_width,
                                                  std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<float> position(-half_width, half_width);
    std::vector<voxelrake::Point4> points(n);
    for (auto& p : points) {
        p = {position(random), position(random), position(random), 0};
    }
    return points;
}

// Neighbours that are approximately one radius apart, on both sides of the origin, where the
// rounding of the cell number is the most difficult.
inline std::vector<voxelrake::Point4> chain_at_radius(float radius, std::uint32_t n) {
    std::vector<voxelrake::Point4> points;
    float x = -radius * static_cast<float>(n / 2) - 1e-9F;
    for (std::uint32_t i = 0; i < n; ++i) {
        points.push_back({x, std::nextafter(0.0F, i % 2 == 0 ? -1.0F : 1.0F), -radius, 0});
        x += radius;
    }
    return points;
}

// Pairs that are within the radius after rounding, but have a complete cell of size `radius`
// between them: -tiny is in cell -1 and `radius` is in cell 1. Each pair is far from the others.
inline std::vector<voxelrake::Point4> pairs_across_a_cell(float radius) {
    std::vector<voxelrake::Point4> points;
    const float far = 20 * radius;
    points.push_back({-1e-12F, far, far, 0});
    points.push_back({radius, far, far, 0});
    points.push_back({far, -1e-12F, far, 0});
    points.push_back({far, radius, far, 0});
    points.push_back({far, far, -1e-12F, 0});
    points.push_back({far, far, radius, 0});
    return points;
}
