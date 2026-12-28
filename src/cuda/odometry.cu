#include "voxelrake/odometry.hpp"

#include <cmath>

#include "../common/odometry_math.hpp"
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

Odometry::Odometry(const OdometryConfig& config, const OdometryLimits& limits)
    : config_(config),
      limits_(limits),
      host_table_(1),
      table_(1),
      deskewed_(limits.max_points),
      filter_({limits.max_points, limits.max_voxels}),
      normals_(limits.max_voxels),
      map_(config.map, {limits.max_map_voxels}) {
    if (!is_valid(config)) {
        throw std::invalid_argument("the odometry configuration is not valid");
    }
}

Status Odometry::prepare(DeviceSpan<const Point4> scan, DeviceSpan<const float> times,
                         cudaStream_t stream, VoxelStats& stats) noexcept {
    detail::Work work(stream);
    work.upload(table_.data(), host_table_.data(), motion_.table(config_.point_time));
    work.launch(detail::blocks_for(scan.size, detail::kThreads), detail::deskew_kernel, scan.data,
                times.size == 0 ? nullptr : times.data, scan.size, table_.data(),
                detail::table_scale(config_), config_.min_range, config_.max_range,
                deskewed_.data());
    if (!work.ok()) {
        return work.status();
    }
    const Status status = filter_.run(deskewed_.first(scan.size), config_.voxel, stream, stats);
    return status.ok() ? normals_.run(points(), config_.normals, stream) : status;
}

Status Odometry::run(DeviceSpan<const Point4> scan, DeviceSpan<const float> times, double time,
                     cudaStream_t stream, OdometryResult& result) noexcept {
    result = {};
    if (!std::isfinite(time) || (scan.size != 0 && scan.data == nullptr) ||
        (times.size != 0 && (times.data == nullptr || times.size != scan.size))) {
        return Status::invalid_argument();
    }
    if (scan.size > limits_.max_points) {
        return Status::capacity(scan.size);
    }
    Status status = prepare(scan, times, stream, result.voxels);
    if (!status.ok()) {
        return status;
    }
    result.map_from_sensor = motion_.predict(time);
    result.tracked = true;
    if (motion_.started()) {
        status = map_.align(points(), normals(), result.map_from_sensor, config_.registration,
                            stream, result.registration);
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
        VoxelStats stats;
        status = prepare(scan, times, stream, stats);
        if (status.ok()) {
            status = map_.clear(stream);
        }
    }
    if (status.ok() && result.tracked) {
        status = map_.insert(points(), normals(), result.map_from_sensor, stream);
    }
    if (status.ok() && result.tracked) {
        status = map_.remove_far(result.map_from_sensor.translation, config_.map_range, stream);
    }
    result.map_voxels = map_.size();
    return status;
}

}  // namespace voxelrake
