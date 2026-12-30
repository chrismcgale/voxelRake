#pragma once
// One upright box for each cluster. The box can turn around the z axis of the sensor.
//
// Method: a search over kBoxDirections directions, as in Zhang et al., "Efficient L-Shape Fitting
// for Vehicle Detection Using Laser Scanners", IV 2017. A LiDAR sees one or two sides of a car, so
// the best direction is the one that puts the most points within `edge` of the border of the box.
// This count is a simpler form of their closeness score. If two directions have the same count, the
// smaller box wins, and then the smaller angle.
//
// All extents and counts are integers (steps of 1/1024 m), so the thread order has no effect. The
// CPU reference in cpu_boxes.hpp gives the same bits.
#include <cstdint>

#include "voxelrake/status.hpp"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake {

inline constexpr std::uint32_t kBoxDirections = 32;  // steps of 90 / 32 = 2.8 degrees
inline constexpr float kMaxBoxPosition = 524288.0F;  // metres; keeps the products in 64 bits

struct BoxConfig {
    float edge = 0.2F;  // metres
};

struct ObjectBox {
    float x, y, z;                // centre, metres, sensor frame
    float length, width, height;  // length >= width, metres
    float yaw;                    // direction of the length, radians, 0 <= yaw < pi
    std::uint32_t points;
};

bool is_valid(const BoxConfig& config);

}  // namespace voxelrake
