#pragma once
// Voxel oracle that shares no arithmetic with the library: a std::map of cells, and centroids from
// long double sums. It gives the true mean of the points to much better than one float step.
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <span>

#include "voxelrake/voxel_key.hpp"

struct OracleVoxel {
    long double x = 0, y = 0, z = 0;
    std::uint32_t count = 0;
};
struct OracleResult {
    std::map<std::array<long, 3>, OracleVoxel> voxels;  // (z, y, x) order, as in the key
    std::uint32_t non_finite = 0;
    std::uint32_t out_of_range = 0;
};

inline OracleResult voxel_oracle(std::span<const voxelrake::Point4> points, float leaf,
                                 unsigned axis_bits) {
    OracleResult result;
    const long half = std::lround(std::pow(2.0, axis_bits - 1));
    const auto cell = [&](float v) {
        volatile float quotient = v / leaf;  // volatile: force the rounding to float
        return std::floor(static_cast<long double>(quotient));
    };
    for (const auto& p : points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            ++result.non_finite;
            continue;
        }
        const std::array<long double, 3> c{cell(p.z), cell(p.y), cell(p.x)};
        bool inside = true;
        for (const long double v : c) {
            inside = inside && v >= -half && v <= half - 1;
        }
        if (!inside) {
            ++result.out_of_range;
            continue;
        }
        OracleVoxel& voxel = result.voxels[{static_cast<long>(c[0]), static_cast<long>(c[1]),
                                            static_cast<long>(c[2])}];
        voxel.x += p.x;
        voxel.y += p.y;
        voxel.z += p.z;
        ++voxel.count;
    }
    for (auto& [key, voxel] : result.voxels) {
        voxel.x /= voxel.count;
        voxel.y /= voxel.count;
        voxel.z /= voxel.count;
    }
    return result;
}

// Bound on |centroid - true mean|: the fixed-point step (leaf * 2^-25 for each point), plus the
// final rounding to float (half a step), plus a small part for the double arithmetic.
inline double centroid_bound(double coordinate, double leaf) {
    const auto value = static_cast<float>(std::fabs(coordinate));
    const double float_step = std::nextafter(value, INFINITY) - value;
    return leaf * std::pow(2.0, -25) + 0.5 * float_step + 1e-12 * (std::fabs(coordinate) + leaf);
}
