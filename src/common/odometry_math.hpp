#pragma once
// Arithmetic of the odometry for the host and the device, compiled without fused multiply-add.
#include "registration_math.hpp"
#include "voxelrake/motion_model.hpp"
#include "voxelrake/odometry_config.hpp"

#if defined(__CUDACC__)
#define HOST_DEVICE_INLINE __host__ __device__ inline
#else
#define HOST_DEVICE_INLINE inline
#endif

namespace voxelrake::detail {

inline float table_scale(const OdometryConfig& config) {  // steps for each second
    return static_cast<float>(kMotionSteps / 2 / config.point_time);
}
HOST_DEVICE_INLINE float table_position(float seconds, float steps_per_second) {
    return seconds * steps_per_second + static_cast<float>(kMotionSteps / 2);
}
// The point at the reference time. A point that is too near, too far or not finite becomes NaN: the
// voxel filter then rejects it. `position` is the place in the
// table, and a value out of the table uses its border.
HOST_DEVICE_INLINE Point4 deskew(const Point4& p, float position, const MotionTable& table,
                                 float min_range, float max_range) {
    const float squared = p.x * p.x + p.y * p.y + p.z * p.z;
    if (!(squared >= min_range * min_range && squared <= max_range * max_range)) {
        return {NAN, NAN, NAN, 0};
    }
    constexpr float kLast = kMotionSteps;
    position = position >= 0.0F ? (position <= kLast ? position : kLast) : 0.0F;
    const int entry = position < kMotionSteps - 1 ? static_cast<int>(position) : kMotionSteps - 1;
    const float f = position - static_cast<float>(entry);
    const MotionTable::Entry& a = table.entries[entry];
    const MotionTable::Entry& b = table.entries[entry + 1];
    float r[9];
    float t[3];
    for (int k = 0; k < 9; ++k) {
        r[k] = a.r[k] + f * (b.r[k] - a.r[k]);
    }
    for (int k = 0; k < 3; ++k) {
        t[k] = a.t[k] + f * (b.t[k] - a.t[k]);
    }
    return {r[0] * p.x + r[1] * p.y + r[2] * p.z + t[0],
            r[3] * p.x + r[4] * p.y + r[5] * p.z + t[1],
            r[6] * p.x + r[7] * p.y + r[8] * p.z + t[2], p.w};
}

}  // namespace voxelrake::detail

#undef HOST_DEVICE_INLINE
