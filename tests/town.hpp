#pragma once
// A town with irregular houses, poles and hedges along a closed road, and a drive on this road.
#include <random>
#include <vector>

#include "street.hpp"

class Town {
public:
    static constexpr double kWidth = 90, kHeight = 60, kLap = 2 * (kWidth + kHeight);

    explicit Town(std::uint64_t seed) : random_(seed) {
        // Houses on both sides of each road, with different widths, heights and distances.
        for (double s = 0; s < kLap;) {
            const double width = 5 + 9 * unit();
            for (const double side : {-1.0, 1.0}) {
                if (unit() < 0.8) {
                    const double back = 7 + 7 * unit(), height = 3 + 8 * unit();
                    wall(at(s, side * back), at(s + width - 1, side * back), height);
                    wall(at(s, side * back), at(s, side * (back + 6)), height);
                }
                if (unit() < 0.6) {
                    const voxelrake::Vector3 p = at(s + width * unit(), side * 5);
                    wall(p, {p[0] + 0.3, p[1], 0}, 4 + 4 * unit());
                    wall(p, {p[0], p[1] + 0.3, 0}, 5);
                }
            }
            s += width + 3 * unit();
        }
    }

    // Laps with rounded corners. The sensor is 2 m above the road.
    static voxelrake::Pose pose(double s) {
        const voxelrake::Vector3 before = middle(s - 3), after = middle(s + 3);
        return make_pose({0, 0, std::atan2(after[1] - before[1], after[0] - before[0])},
                         {(before[0] + after[0]) / 2, (before[1] + after[1]) / 2, 2});
    }

    // Each scan has other points.
    std::vector<voxelrake::Point4> scan(const voxelrake::Pose& town_from_sensor,
                                        std::uint32_t count) {
        const voxelrake::Pose sensor_from_town = inverse(town_from_sensor);
        std::normal_distribution<double> noise(0, 0.02);
        std::vector<voxelrake::Point4> out;
        while (out.size() < count) {
            voxelrake::Vector3 p;
            if (random_() % 3 == 0) {
                p = {town_from_sensor.translation[0] + 80 * unit() - 40,
                     town_from_sensor.translation[1] + 80 * unit() - 40, 0};
            } else {
                const Wall& w = walls_[random_() % walls_.size()];
                const double u = unit();
                p = {w.a[0] + u * (w.b[0] - w.a[0]), w.a[1] + u * (w.b[1] - w.a[1]),
                     w.height * unit()};
            }
            const voxelrake::Vector3 q = transform(sensor_from_town, p);
            if (std::hypot(q[0], q[1]) < 40) {
                out.push_back({static_cast<float>(q[0] + noise(random_)),
                               static_cast<float>(q[1] + noise(random_)),
                               static_cast<float>(q[2] + noise(random_)), 0});
            }
        }
        return out;
    }

private:
    struct Wall {
        voxelrake::Vector3 a, b;
        double height;
    };
    double unit() { return std::uniform_real_distribution<double>(0, 1)(random_); }
    void wall(const voxelrake::Vector3& a, const voxelrake::Vector3& b, double height) {
        walls_.push_back({a, b, height});
    }
    static voxelrake::Vector3 middle(double s) {
        s = std::fmod(std::fmod(s, kLap) + kLap, kLap);
        if (s < kWidth) return {s, 0, 0};
        if (s < kWidth + kHeight) return {kWidth, s - kWidth, 0};
        if (s < 2 * kWidth + kHeight) return {2 * kWidth + kHeight - s, kHeight, 0};
        return {0, kLap - s, 0};
    }
    static voxelrake::Vector3 at(double s, double side) {
        const voxelrake::Vector3 p = middle(s), q = middle(s + 0.01);
        const double dx = (q[0] - p[0]) / 0.01, dy = (q[1] - p[1]) / 0.01;
        return {p[0] - side * dy, p[1] + side * dx, 0};
    }

    std::mt19937_64 random_;
    std::vector<Wall> walls_;
};
