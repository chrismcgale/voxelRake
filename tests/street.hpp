#pragma once
// A street with walls, boxes and poles that a sensor sees from a known pose.
#include <random>
#include <vector>

#include "voxelrake/pose.hpp"
#include "voxelrake/voxel_key.hpp"

// Random points on the surfaces. Two seeds give two scans with no common point.
inline std::vector<voxelrake::Point4> street_scan(const voxelrake::Pose& street_from_sensor,
                                                  std::uint32_t count, double noise,
                                                  std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<double> unit(0, 1);
    std::normal_distribution<double> error(0, noise);
    const voxelrake::Pose sensor_from_street = voxelrake::inverse(street_from_sensor);
    std::vector<voxelrake::Point4> points;
    while (points.size() < count) {
        const double x = 80 * unit(random) - 40;
        const double u = unit(random);
        voxelrake::Vector3 p;
        switch (random() % 5) {
            case 0:
            case 1:  // road
                p = {x, 24 * u - 12, error(random)};
                break;
            case 2:  // walls on two sides, with a gap every 10 m
                if (std::fmod(x + 40, 10) > 8) {
                    continue;
                }
                p = {x, (random() % 2 == 0 ? 12 : -12) + error(random), 6 * u};
                break;
            case 3:  // ends of the wall parts
                p = {10 * std::floor(x / 10) + (random() % 2 == 0 ? 0 : 8) + error(random),
                     (random() % 2 == 0 ? 12 + 3 * u : -12 - 3 * u), 6 * unit(random)};
                break;
            default: {  // poles
                const double angle = 6.2831853 * u;
                p = {8 * std::floor(x / 8) + 0.15 * std::cos(angle),
                     (random() % 2 == 0 ? 7 : -7) + 0.15 * std::sin(angle), 5 * unit(random)};
            }
        }
        // Irregular distances. With equal distances, a step of one period is also a solution.
        p[0] += 3.0 * std::sin(0.13 * p[0]);
        const voxelrake::Vector3 q = transform(sensor_from_street, p);
        points.push_back(
            {static_cast<float>(q[0]), static_cast<float>(q[1]), static_cast<float>(q[2]), 0});
    }
    return points;
}

inline voxelrake::Pose make_pose(const voxelrake::Vector3& turn, const voxelrake::Vector3& shift) {
    return {voxelrake::exp_rotation(turn), shift};
}

struct PoseError {
    double angle, distance;  // radians, metres
};
inline PoseError pose_error(const voxelrake::Pose& a, const voxelrake::Pose& b) {
    const voxelrake::Pose d = inverse(a) * b;
    const auto w = voxelrake::log_rotation(d.rotation);
    const auto& t = d.translation;
    return {std::hypot(w[0], w[1], w[2]), std::hypot(t[0], t[1], t[2])};
}
