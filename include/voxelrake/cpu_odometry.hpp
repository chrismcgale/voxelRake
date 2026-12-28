#pragma once
// Reference odometry on one CPU thread. It gives the same bits as the device.
#include "voxelrake/cpu_registration.hpp"
#include "voxelrake/cpu_voxel_filter.hpp"
#include "voxelrake/motion_model.hpp"
#include "voxelrake/odometry_config.hpp"

namespace voxelrake::cpu {

class Odometry {
public:
    explicit Odometry(const OdometryConfig& config);  // throws std::invalid_argument

    // times: seconds from the time of the scan, one for each point, or empty.
    // time: of the scan, seconds, from any fixed origin.
    Status run(std::span<const Point4> scan, std::span<const float> times, double time,
               OdometryResult& result);

    std::span<const Point4> points() const { return cloud_.centroids; }  // at the reference time
    std::span<const Point4> normals() const { return normals_; }

private:
    Status prepare(std::span<const Point4> scan, std::span<const float> times);

    OdometryConfig config_;
    VoxelFilter filter_;
    VoxelCloud cloud_;
    std::vector<Point4> deskewed_, normals_;
    GaussianMap map_;
    detail::MotionModel motion_;
};

}  // namespace voxelrake::cpu
