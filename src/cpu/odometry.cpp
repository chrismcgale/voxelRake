#include <cmath>
#include <stdexcept>

#include "../common/odometry_math.hpp"
#include "voxelrake/cpu_odometry.hpp"

namespace voxelrake {

bool is_valid(const OdometryConfig& c) {
    return c.point_time > 0 && c.min_range >= 0 && c.max_range > c.min_range &&
           c.max_range <= kMaxRegistrationRange && is_valid(c.voxel) && is_valid(c.normals) &&
           is_valid(c.map) && is_valid(c.registration) && c.map_range > 0;
}

namespace detail {

MotionTable MotionModel::table(double span) const {
    MotionTable table;
    for (int k = 0; k <= kMotionSteps; ++k) {
        const double seconds = span * (2.0 * k / kMotionSteps - 1.0);
        const Pose pose = interpolate(motion_, seconds / motion_seconds_);
        for (int i = 0; i < 9; ++i) {
            table.entries[k].r[i] = static_cast<float>(pose.rotation[i]);
        }
        for (int i = 0; i < 3; ++i) {
            table.entries[k].t[i] = static_cast<float>(pose.translation[i]);
        }
    }
    return table;
}

void MotionModel::update(const Pose& pose, double time, bool tracked) {
    if (started_ && time > time_) {
        motion_ = inverse(pose_) * pose;
        motion_seconds_ = time - time_;
        has_motion_ = has_motion_ || tracked;
    }
    pose_ = pose;
    time_ = time;
    started_ = true;
}

}  // namespace detail

namespace cpu {

Odometry::Odometry(const OdometryConfig& config) : config_(config), map_(config.map) {
    if (!is_valid(config)) {
        throw std::invalid_argument("the odometry configuration is not valid");
    }
}

Status Odometry::prepare(std::span<const Point4> scan, std::span<const float> times) {
    const detail::MotionTable table = motion_.table(config_.point_time);
    const float scale = detail::table_scale(config_);
    deskewed_.resize(scan.size());
    for (std::size_t i = 0; i < scan.size(); ++i) {
        const float position = detail::table_position(times.empty() ? 0.0F : times[i], scale);
        deskewed_[i] =
            detail::deskew(scan[i], position, table, config_.min_range, config_.max_range);
    }
    const Status status = filter_.run(deskewed_, config_.voxel, cloud_);
    return status.ok() ? find_normals(cloud_.centroids, config_.normals, normals_) : status;
}

Status Odometry::run(std::span<const Point4> scan, std::span<const float> times, double time,
                     OdometryResult& result) {
    result = {};
    if (!std::isfinite(time) || (!times.empty() && times.size() != scan.size())) {
        return Status::invalid_argument();
    }
    Status status = prepare(scan, times);
    result.voxels = {static_cast<std::uint32_t>(cloud_.keys.size()), cloud_.non_finite,
                     cloud_.out_of_range};
    if (!status.ok()) {
        return status;
    }
    result.map_from_sensor = motion_.predict(time);
    result.tracked = true;
    if (motion_.started()) {
        status = map_.align(cloud_.centroids, normals_, result.map_from_sensor,
                            config_.registration, result.registration);
        result.tracked = result.registration.converged;
        if (result.tracked) {
            result.map_from_sensor = result.registration.map_from_sensor;
        }
    }
    if (!status.ok()) {
        return status;
    }
    const bool restart = motion_.started() && !motion_.has_motion() && result.tracked;
    motion_.update(result.map_from_sensor, time, result.tracked);
    if (restart) {
        status = prepare(scan, times);
        map_ = GaussianMap(config_.map);
    }
    if (status.ok() && result.tracked) {
        status = map_.insert(cloud_.centroids, normals_, result.map_from_sensor);
        map_.remove_far(result.map_from_sensor.translation, config_.map_range);
    }
    result.map_voxels = static_cast<std::uint32_t>(map_.size());
    return status;
}

}  // namespace cpu
}  // namespace voxelrake
