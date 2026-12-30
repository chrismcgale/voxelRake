#include <cmath>
#include <stdexcept>

#include "../common/odometry_flow.hpp"
#include "voxelrake/cpu_odometry.hpp"
#include "voxelrake/cpu_registration.hpp"
#include "voxelrake/cpu_voxel_filter.hpp"

namespace voxelrake {

bool is_valid(const OdometryConfig& c) {
    return c.point_time > 0 && c.min_range >= 0 && c.max_range > c.min_range &&
           c.max_range <= kMaxRegistrationRange && is_valid(c.voxel) && is_valid(c.normals) &&
           is_valid(c.map) && is_valid(c.registration) && c.map_range > 0 &&
           is_valid(MapConfig{c.coarse_leaf, c.map.axis_bits}) && c.max_misfit >= 0 &&
           c.max_misfit <= 1 && c.max_lost >= 1;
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

struct Odometry::State {
    explicit State(const OdometryConfig& c)
        : config(c), map(c.map), coarse_map({c.coarse_leaf, c.map.axis_bits}) {}

    Status prepare(const detail::MotionTable& table, VoxelStats& stats) {
        const float scale = detail::table_scale(config);
        deskewed.resize(scan.size());
        for (std::size_t i = 0; i < scan.size(); ++i) {
            const float position = detail::table_position(times.empty() ? 0.0F : times[i], scale);
            deskewed[i] =
                detail::deskew(scan[i], position, table, config.min_range, config.max_range);
        }
        const Status status = filter.run(deskewed, config.voxel, cloud);
        stats = {static_cast<std::uint32_t>(cloud.keys.size()), cloud.non_finite,
                 cloud.out_of_range};
        return status.ok() ? find_normals(cloud.centroids, config.normals, normals) : status;
    }
    Status align(const Pose& guess, RegistrationResult& result) {
        return map.align(cloud.centroids, normals, guess, config.registration, result);
    }
    Status align_coarse(const Pose& guess, RegistrationResult& result) {
        coarse_map = GaussianMap({config.coarse_leaf, config.map.axis_bits});
        const Status status = coarse_map.insert(kept_points, kept_normals, kept_pose);
        return status.ok()
                   ? coarse_map.align(cloud.centroids, normals, guess, config.registration, result)
                   : status;
    }
    Status insert(const Pose& pose) { return map.insert(cloud.centroids, normals, pose); }
    Status remove_far(const Vector3& position) {
        map.remove_far(position, config.map_range);
        return Status::success();
    }
    Status clear_map() {
        map = GaussianMap(config.map);
        return Status::success();
    }
    Status keep(const Pose& pose) {
        kept_points = cloud.centroids;
        kept_normals = normals;
        kept_pose = pose;
        return Status::success();
    }
    std::uint32_t map_size() const { return static_cast<std::uint32_t>(map.size()); }

    OdometryConfig config;
    std::span<const Point4> scan;
    std::span<const float> times;
    VoxelFilter filter;
    VoxelCloud cloud;
    std::vector<Point4> deskewed, normals, kept_points, kept_normals;
    Pose kept_pose;
    GaussianMap map, coarse_map;
    detail::OdometryFlow<State> flow;
};

Odometry::Odometry(const OdometryConfig& config) {
    if (!is_valid(config)) {
        throw std::invalid_argument("the odometry configuration is not valid");
    }
    state_ = std::make_unique<State>(config);
}
Odometry::~Odometry() = default;
Odometry::Odometry(Odometry&&) noexcept = default;
Odometry& Odometry::operator=(Odometry&&) noexcept = default;

std::span<const Point4> Odometry::points() const { return state_->cloud.centroids; }
std::span<const Point4> Odometry::normals() const { return state_->normals; }

Status Odometry::run(std::span<const Point4> scan, std::span<const float> times, double time,
                     OdometryResult& result) {
    result = {};
    if (!std::isfinite(time) || (!times.empty() && times.size() != scan.size())) {
        return Status::invalid_argument();
    }
    state_->scan = scan;
    state_->times = times;
    return state_->flow.run(*state_, state_->config, time, result);
}

}  // namespace cpu
}  // namespace voxelrake
