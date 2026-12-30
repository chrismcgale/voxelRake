#pragma once
// Odometry on the device. See odometry_config.hpp for the method.
#include "voxelrake/gaussian_map.hpp"
#include "voxelrake/motion_model.hpp"
#include "voxelrake/odometry_config.hpp"
#include "voxelrake/voxel_filter.hpp"

namespace voxelrake {

struct OdometryLimits {
    std::uint32_t max_points;
    std::uint32_t max_voxels;  // of one scan
    std::uint32_t max_map_voxels;
};

class Odometry {
public:
    // Throws std::invalid_argument if the configuration is not valid.
    Odometry(const OdometryConfig& config, const OdometryLimits& limits);

    // Finds the pose of the scan and waits for it. It does not allocate.
    // times: seconds from the time of the scan, one for each point, or empty.
    // time: of the scan, seconds, from any fixed origin.
    Status run(DeviceSpan<const Point4> scan, DeviceSpan<const float> times, double time,
               cudaStream_t stream, OdometryResult& result) noexcept;

    // The filtered scan at the reference time, valid until the next run.
    DeviceSpan<const Point4> points() const { return filter_.centroids(); }
    DeviceSpan<const Point4> normals() const { return normals_.normals(); }

private:
    Status prepare(DeviceSpan<const Point4> scan, DeviceSpan<const float> times,
                   cudaStream_t stream, VoxelStats& stats) noexcept;

    OdometryConfig config_;
    OdometryLimits limits_;
    PinnedBuffer<detail::MotionTable> host_table_;
    DeviceBuffer<detail::MotionTable> table_;
    DeviceBuffer<Point4> deskewed_;
    VoxelFilter filter_;
    NormalFinder normals_;
    GaussianMap map_;
    detail::MotionModel motion_;
};

}  // namespace voxelrake
