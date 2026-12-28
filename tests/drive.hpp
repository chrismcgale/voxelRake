#pragma once
// A sensor that turns 10 times each second while it moves through the street of street.hpp.
#include "street.hpp"

// 10 m/s forward, with a slow turn. The path is not a part of the odometry: its speed and its rate
// of turn are constant, but the direction of the speed changes with the heading.
inline voxelrake::Pose drive_pose(double seconds) {
    constexpr double kRate = 0.15;  // radians for each second
    constexpr double kSpeed = 10.0;
    const double heading = kRate * seconds;
    return make_pose({0, 0, heading}, {-15 + kSpeed / kRate * std::sin(heading),
                                       kSpeed / kRate * (1 - std::cos(heading)), 2});
}

struct MovingScan {
    std::vector<voxelrake::Point4> points;
    std::vector<float> times;
};

// The sensor sees the points of 64 directions at 64 times, from -0.05 s to 0.05 s.
inline MovingScan moving_scan(double seconds, std::uint32_t count, std::uint64_t seed) {
    constexpr int kParts = 64;
    constexpr double kTurn = 6.283185307179586;
    MovingScan scan;
    const auto in_street = street_scan({}, count, 0.01, seed);
    for (int part = 0; part < kParts; ++part) {
        const double time = 0.1 * (part + 0.5) / kParts - 0.05;
        const voxelrake::Pose sensor_from_street = inverse(drive_pose(seconds + time));
        for (const voxelrake::Point4& p : in_street) {
            const auto q = transform(sensor_from_street, {p.x, p.y, p.z});
            const double direction = std::atan2(q[1], q[0]) / kTurn + 0.5;
            if (static_cast<int>(direction * kParts) % kParts == part) {
                scan.points.push_back({static_cast<float>(q[0]), static_cast<float>(q[1]),
                                       static_cast<float>(q[2]), 0});
                scan.times.push_back(static_cast<float>(time));
            }
        }
    }
    return scan;
}
