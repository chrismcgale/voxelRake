#include "voxelrake/voxel_filter.hpp"

#include "scan_kernel.cuh"
#include "voxel_stages.cuh"

namespace voxelrake {
namespace detail {
namespace {

__global__ void make_keys_kernel(const Point4* points, std::uint32_t n, VoxelConfig config,
                                 std::uint64_t* keys, std::uint32_t* order, VoxelStats* stats) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const KeyedPoint keyed = make_key(points[i], config);
    keys[i] = keyed.key;
    order[i] = i;
    if (keyed.point_class == PointClass::kNonFinite) {
        atomicAdd(&stats->non_finite, 1U);
    } else if (keyed.point_class == PointClass::kOutOfRange) {
        atomicAdd(&stats->out_of_range, 1U);
    }
}

// Atomic additions run in any order. The sums are integers, so the result does not depend on it.
__global__ void add_points_kernel(const Point4* points, std::uint32_t n, VoxelConfig config,
                                  const std::uint64_t* sorted_keys, const std::uint32_t* order,
                                  const std::uint32_t* voxel_numbers, VoxelArrays out,
                                  VoxelStats* stats) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const std::uint32_t number = voxel_numbers[i];
    if (i == n - 1) {
        stats->voxels = number;
    }
    const std::uint64_t key = sorted_keys[i];
    if (key == kRejectedKey || number > out.max_voxels) {
        return;
    }
    const std::uint32_t v = number - 1;
    if (i == 0 || voxel_numbers[i - 1] != number) {
        out.keys[v] = key;
    }
    const Point4 p = points[order[i]];
    const Cell cell = cell_of_key(key, config.axis_bits);
    // Two's complement: an unsigned addition gives the same bits as a signed addition.
    using Word = unsigned long long;
    auto* const sums = reinterpret_cast<Word*>(out.offset_sums + std::size_t{3} * v);
    atomicAdd(&sums[0], static_cast<Word>(fixed_offset(p.x, config.leaf, cell.x)));
    atomicAdd(&sums[1], static_cast<Word>(fixed_offset(p.y, config.leaf, cell.y)));
    atomicAdd(&sums[2], static_cast<Word>(fixed_offset(p.z, config.leaf, cell.z)));
    atomicAdd(&out.counts[v], 1U);
}

__global__ void centroid_kernel(VoxelConfig config, VoxelArrays out, const VoxelStats* stats) {
    const std::uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= min(stats->voxels, out.max_voxels)) {
        return;
    }
    const Cell cell = cell_of_key(out.keys[v], config.axis_bits);
    const std::int64_t* const sums = out.offset_sums + std::size_t{3} * v;
    const std::uint32_t count = out.counts[v];
    out.centroids[v] = {centroid_coordinate(sums[0], count, cell.x, config.leaf),
                        centroid_coordinate(sums[1], count, cell.y, config.leaf),
                        centroid_coordinate(sums[2], count, cell.z, config.leaf), 1.0F};
}

}  // namespace

Status launch_make_keys(DeviceSpan<const Point4> points, const VoxelConfig& config,
                        std::uint64_t* keys, std::uint32_t* order, VoxelStats* stats,
                        cudaStream_t stream) {
    if (const cudaError_t error = cudaMemsetAsync(stats, 0, sizeof(*stats), stream);
        error != cudaSuccess) {
        return Status::device(error);
    }
    make_keys_kernel<<<blocks_for(points.size, kThreads), kThreads, 0, stream>>>(
        points.data, points.size, config, keys, order, stats);
    return launch_status();
}

Status launch_voxel_means(DeviceSpan<const Point4> points, const VoxelConfig& config,
                          const std::uint64_t* sorted_keys, const std::uint32_t* order,
                          const std::uint32_t* voxel_numbers, const VoxelArrays& out,
                          VoxelStats* stats, cudaStream_t stream) {
    const std::uint32_t most_voxels = std::min(points.size, out.max_voxels);
    if (most_voxels != 0) {
        cudaMemsetAsync(out.offset_sums, 0, std::size_t{most_voxels} * 3 * sizeof(std::int64_t),
                        stream);
        cudaMemsetAsync(out.counts, 0, std::size_t{most_voxels} * sizeof(std::uint32_t), stream);
    }
    add_points_kernel<<<blocks_for(points.size, kThreads), kThreads, 0, stream>>>(
        points.data, points.size, config, sorted_keys, order, voxel_numbers, out, stats);
    if (most_voxels != 0) {
        centroid_kernel<<<blocks_for(most_voxels, kThreads), kThreads, 0, stream>>>(config, out,
                                                                                    stats);
    }
    return launch_status();
}

Status finish_voxels(const VoxelStats* device_stats, VoxelStats* pinned_stats,
                     std::uint32_t max_voxels, cudaStream_t stream, VoxelStats& stats) {
    cudaError_t error = cudaMemcpyAsync(pinned_stats, device_stats, sizeof(VoxelStats),
                                        cudaMemcpyDeviceToHost, stream);
    if (error == cudaSuccess) {
        error = cudaStreamSynchronize(stream);
    }
    if (error != cudaSuccess) {
        return Status::device(error);
    }
    stats = *pinned_stats;
    return stats.voxels > max_voxels ? Status::capacity(stats.voxels) : Status::success();
}

}  // namespace detail

VoxelFilter::VoxelFilter(const VoxelLimits& limits)
    : limits_(limits),
      point_keys_(limits.max_points),
      spare_keys_(limits.max_points),
      order_(limits.max_points),
      spare_order_(limits.max_points),
      voxel_numbers_(limits.max_points),
      offset_sums_(limits.max_voxels > UINT32_MAX / 3
                       ? throw std::invalid_argument("max_voxels is too large")
                       : 3 * limits.max_voxels),
      centroids_(limits.max_voxels),
      counts_(limits.max_voxels),
      voxel_keys_(limits.max_voxels),
      device_stats_(1),
      host_stats_(1),
      scan_workspace_(limits.max_points),
      sort_workspace_(limits.max_points, 3 * kMaxAxisBits + 1) {}

Status VoxelFilter::run(DeviceSpan<const Point4> points, const VoxelConfig& config,
                        cudaStream_t stream, VoxelStats& stats) noexcept {
    voxels_ = 0;
    stats = {};
    if (!is_valid(config) || (points.data == nullptr && points.size != 0)) {
        return Status::invalid_argument();
    }
    if (points.size > limits_.max_points) {
        return Status::capacity(points.size);
    }
    if (points.size == 0) {
        return Status::success();
    }
    const std::uint32_t n = points.size;
    Status status = detail::launch_make_keys(points, config, point_keys_.data(), order_.data(),
                                             device_stats_.data(), stream);
    if (!status.ok()) {
        return status;
    }
    SortPairs<std::uint64_t> sorted{point_keys_.first(n), spare_keys_.first(n), order_.first(n),
                                    spare_order_.first(n)};
    status = radix_sort(sorted, sort_bits(config), sort_workspace_, stream);
    if (!status.ok()) {
        return status;
    }
    status = detail::launch_scan<true>(detail::VoxelHead{sorted.keys.data}, voxel_numbers_.data(),
                                       n, scan_workspace_, stream);
    if (!status.ok()) {
        return status;
    }
    const detail::VoxelArrays out{offset_sums_.data(), centroids_.data(), counts_.data(),
                                  voxel_keys_.data(), limits_.max_voxels};
    status = detail::launch_voxel_means(points, config, sorted.keys.data, sorted.values.data,
                                        voxel_numbers_.data(), out, device_stats_.data(), stream);
    if (!status.ok()) {
        return status;
    }
    status = detail::finish_voxels(device_stats_.data(), host_stats_.data(), limits_.max_voxels,
                                   stream, stats);
    voxels_ = std::min(stats.voxels, limits_.max_voxels);
    return status;
}

}  // namespace voxelrake
