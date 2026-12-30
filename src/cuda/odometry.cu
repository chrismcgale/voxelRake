#include "voxelrake/odometry.hpp"

#include <cmath>

#include "../common/odometry_flow.hpp"
#include "voxelrake/gaussian_map.hpp"
#include "voxelrake/voxel_filter.hpp"
#include "work.cuh"

namespace voxelrake {
namespace detail {
namespace {

__global__ void deskew_kernel(const Point4* scan, const float* times, std::uint32_t n,
                              const MotionTable* table, float scale, float min_range,
                              float max_range, Point4* out) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float position = table_position(times == nullptr ? 0.0F : times[i], scale);
        out[i] = deskew(scan[i], position, *table, min_range, max_range);
    }
}

}  // namespace
}  // namespace detail

struct Odometry::State {
    State(const OdometryConfig& c, const OdometryLimits& l)
        : config(c),
          limits(l),
          host_table(1),
          table(1),
          deskewed(l.max_points),
          kept_points(l.max_voxels),
          kept_normals(l.max_voxels),
          filter({l.max_points, l.max_voxels}),
          normal_finder(l.max_voxels),
          map(c.map, {l.max_map_voxels}),
          coarse_map({c.coarse_leaf, c.map.axis_bits}, {l.max_voxels}) {}

    DeviceSpan<const Point4> points() const { return filter.centroids(); }
    DeviceSpan<const Point4> normals() const { return normal_finder.normals(); }

    Status prepare(const detail::MotionTable& motion, VoxelStats& stats) {
        detail::Work work(stream);
        work.upload(table.data(), host_table.data(), motion);
        work.launch(detail::blocks_for(scan.size, detail::kThreads), detail::deskew_kernel,
                    scan.data, times.size == 0 ? nullptr : times.data, scan.size, table.data(),
                    detail::table_scale(config), config.min_range, config.max_range,
                    deskewed.data());
        if (!work.ok()) {
            return work.status();
        }
        const Status status = filter.run(deskewed.first(scan.size), config.voxel, stream, stats);
        return status.ok() ? normal_finder.run(points(), config.normals, stream) : status;
    }
    Status align(const Pose& guess, RegistrationResult& result) {
        return map.align(points(), normals(), guess, config.registration, stream, result);
    }
    Status align_coarse(const Pose& guess, RegistrationResult& result) {
        Status status = coarse_map.clear(stream);
        if (status.ok()) {
            status = coarse_map.insert(kept_points.first(kept), kept_normals.first(kept), kept_pose,
                                       stream);
        }
        return status.ok() ? coarse_map.align(points(), normals(), guess, config.registration,
                                              stream, result)
                           : status;
    }
    Status insert(const Pose& pose) { return map.insert(points(), normals(), pose, stream); }
    Status remove_far(const Vector3& position) {
        return map.remove_far(position, config.map_range, stream);
    }
    Status clear_map() { return map.clear(stream); }
    Status keep(const Pose& pose) {
        detail::Work work(stream);
        work.copy(kept_points.data(), points().data, points().size);
        work.copy(kept_normals.data(), normals().data, normals().size);
        kept = work.ok() ? points().size : 0;
        kept_pose = pose;
        return work.status();
    }
    std::uint32_t map_size() const { return map.size(); }

    OdometryConfig config;
    OdometryLimits limits;
    DeviceSpan<const Point4> scan;
    DeviceSpan<const float> times;
    cudaStream_t stream = nullptr;
    PinnedBuffer<detail::MotionTable> host_table;
    DeviceBuffer<detail::MotionTable> table;
    DeviceBuffer<Point4> deskewed, kept_points, kept_normals;
    std::uint32_t kept = 0;
    Pose kept_pose;
    VoxelFilter filter;
    NormalFinder normal_finder;
    GaussianMap map, coarse_map;
    detail::OdometryFlow<State> flow;
};

Odometry::Odometry(const OdometryConfig& config, const OdometryLimits& limits) {
    if (!is_valid(config)) {
        throw std::invalid_argument("the odometry configuration is not valid");
    }
    state_ = std::make_unique<State>(config, limits);
}
Odometry::~Odometry() = default;
Odometry::Odometry(Odometry&&) noexcept = default;
Odometry& Odometry::operator=(Odometry&&) noexcept = default;

DeviceSpan<const Point4> Odometry::points() const { return state_->points(); }
DeviceSpan<const Point4> Odometry::normals() const { return state_->normals(); }

Status Odometry::run(DeviceSpan<const Point4> scan, DeviceSpan<const float> times, double time,
                     cudaStream_t stream, OdometryResult& result) noexcept {
    result = {};
    if (!std::isfinite(time) || (scan.size != 0 && scan.data == nullptr) ||
        (times.size != 0 && (times.data == nullptr || times.size != scan.size))) {
        return Status::invalid_argument();
    }
    if (scan.size > state_->limits.max_points) {
        return Status::capacity(scan.size);
    }
    state_->scan = scan;
    state_->times = times;
    state_->stream = stream;
    return state_->flow.run(*state_, state_->config, time, result);
}

}  // namespace voxelrake
