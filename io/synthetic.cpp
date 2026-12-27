#include "synthetic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>

namespace voxelrake::io {
namespace {

struct Vec3 {
    float x, y, z;
};
struct Box {
    Vec3 low, high;
};
struct Slab {
    float direction, low, high;
};

constexpr float kSensorHeight = 2.1F;
constexpr float kNoHit = std::numeric_limits<float>::infinity();

// Distance along the unit ray d from the origin to the box (slab method), or infinity.
float intersect(const Box& box, const Vec3& d) {
    float near = 0.0F;
    float far = kNoHit;
    const std::array<Slab, 3> slabs{Slab{d.x, box.low.x, box.high.x},
                                    Slab{d.y, box.low.y, box.high.y},
                                    Slab{d.z, box.low.z, box.high.z}};
    for (const auto& [direction, low, high] : slabs) {
        if (direction == 0.0F) {
            if (low > 0.0F || high < 0.0F) {
                return kNoHit;
            }
            continue;
        }
        const float a = low / direction;
        const float b = high / direction;
        near = std::max(near, std::min(a, b));
        far = std::min(far, std::max(a, b));
    }
    return near > 0.0F && near <= far ? near : kNoHit;
}

std::vector<Box> make_scene(std::mt19937_64& random) {
    std::uniform_real_distribution<float> jitter(-1.0F, 1.0F);
    constexpr float kGround = -kSensorHeight;
    std::vector<Box> scene{{{-150, 11, kGround}, {150, 14, 7}},
                           {{-150, -16, kGround}, {60, -13, 5}}};
    for (int i = -6; i <= 6; ++i) {
        const float x = 11.0F * static_cast<float>(i) + jitter(random);
        const float side = i % 2 == 0 ? 6.5F : -7.5F;
        const Box car{{x + 2, side - 0.9F, kGround + 0.2F},
                      {x + 6.4F, side + 0.9F, kGround + 1.6F}};
        const Box pole{{x, 9.0F, kGround}, {x + 0.25F, 9.25F, 5.0F}};
        scene.push_back(car);
        scene.push_back(pole);
    }
    return scene;
}

}  // namespace

std::vector<Point4> make_synthetic_scan(const SyntheticScanConfig& config) {
    std::mt19937_64 random(config.seed);
    std::normal_distribution<float> noise(0.0F, config.range_noise);
    const std::vector<Box> scene = make_scene(random);
    constexpr float kRadians = std::numbers::pi_v<float> / 180.0F;
    const auto steps = static_cast<float>(config.azimuth_steps);
    const auto last_beam = static_cast<float>(std::max(config.beams, 2U) - 1);

    std::vector<Point4> points;
    points.reserve(std::size_t{config.beams} * config.azimuth_steps);
    for (std::uint32_t a = 0; a < config.azimuth_steps; ++a) {
        const float azimuth = 360.0F * kRadians * static_cast<float>(a) / steps;
        for (std::uint32_t b = 0; b < config.beams; ++b) {
            // Elevation from -25 to +15 degrees, the 40 degree field of view of the sensor.
            const float elevation = (-25.0F + 40.0F * static_cast<float>(b) / last_beam) * kRadians;
            const Vec3 d{std::cos(elevation) * std::cos(azimuth),
                         std::cos(elevation) * std::sin(azimuth), std::sin(elevation)};
            float range = d.z < 0.0F ? -kSensorHeight / d.z : kNoHit;
            for (const Box& box : scene) {
                range = std::min(range, intersect(box, d));
            }
            if (range > config.max_range) {
                continue;
            }
            range += noise(random);
            points.push_back({range * d.x, range * d.y, range * d.z, 1.0F});
        }
    }
    return points;
}

}  // namespace voxelrake::io
