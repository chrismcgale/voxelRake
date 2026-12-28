#pragma once
// Scenes with a known ground plane.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "voxelrake/voxel_key.hpp"

struct KnownPlane {
    double nx, ny, nz, d;  // as in GroundPlane
};

// tilt and heading in radians; the sensor is `height` above the plane.
inline KnownPlane known_plane(double tilt, double heading, double height) {
    return {std::sin(tilt) * std::cos(heading), std::sin(tilt) * std::sin(heading), std::cos(tilt),
            height};
}

inline double plane_z(const KnownPlane& p, double x, double y) {
    return -(p.nx * x + p.ny * y + p.d) / p.nz;
}

// Ground with noise, and `clutter` points that are 0.3 m to 6 m above it.
inline std::vector<voxelrake::Point4> plane_scene(const KnownPlane& plane, std::uint32_t ground,
                                                  std::uint32_t clutter, double noise,
                                                  std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<double> position(-60, 60);
    std::uniform_real_distribution<double> height(0.3, 6);
    std::normal_distribution<double> error(0, 1);
    std::vector<voxelrake::Point4> points;
    for (std::uint32_t i = 0; i < ground + clutter; ++i) {
        const double x = position(random);
        const double y = position(random);
        const double up = i < ground ? noise * error(random) : height(random);
        points.push_back({static_cast<float>(x), static_cast<float>(y),
                          static_cast<float>(plane_z(plane, x, y) + up), 0});
    }
    std::shuffle(points.begin(), points.end(), random);
    return points;
}
