#include "../common/box_math.hpp"
#include "kernel_util.cuh"
#include "voxelrake/box_finder.hpp"

namespace voxelrake {
namespace detail {
namespace {

struct BoxArrays {
    Extent* extents;
    std::uint32_t* edge_counts;
    ClusterHeight* heights;
    std::uint32_t clusters;
};

__global__ void clear_boxes_kernel(BoxArrays out) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= out.clusters) {
        return;
    }
    out.heights[c] = kEmptyHeight;
    for (std::uint32_t k = 0; k < kBoxDirections; ++k) {
        out.extents[c * kBoxDirections + k] = kEmptyExtent;
        out.edge_counts[c * kBoxDirections + k] = 0;
    }
}

__global__ void add_extents_kernel(const Point4* points, const std::uint32_t* labels,
                                   std::uint32_t n, Directions directions, BoxArrays out) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || labels[i] >= out.clusters || !usable(points[i])) {
        return;
    }
    const StepPoint p = to_steps(points[i]);
    ClusterHeight& height = out.heights[labels[i]];
    atomicMin(&height.min_z, p.z);
    atomicMax(&height.max_z, p.z);
    atomicAdd(&height.points, 1);
    for (std::uint32_t k = 0; k < kBoxDirections; ++k) {
        const PlanePoint q = rotate(p, directions.cosine[k], directions.sine[k]);
        Extent& extent = out.extents[labels[i] * kBoxDirections + k];
        // The stored range only grows, so a read shows if the atomic operation is not necessary.
        const volatile Extent& seen = extent;
        if (q.u < seen.min_u) {
            atomicMin(&extent.min_u, q.u);
        }
        if (q.u > seen.max_u) {
            atomicMax(&extent.max_u, q.u);
        }
        if (q.v < seen.min_v) {
            atomicMin(&extent.min_v, q.v);
        }
        if (q.v > seen.max_v) {
            atomicMax(&extent.max_v, q.v);
        }
    }
}

__global__ void count_edges_kernel(const Point4* points, const std::uint32_t* labels,
                                   std::uint32_t n, Directions directions, std::int32_t edge,
                                   BoxArrays out) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || labels[i] >= out.clusters || !usable(points[i])) {
        return;
    }
    const StepPoint p = to_steps(points[i]);
    for (std::uint32_t k = 0; k < kBoxDirections; ++k) {
        const std::uint32_t slot = labels[i] * kBoxDirections + k;
        if (near_edge(rotate(p, directions.cosine[k], directions.sine[k]), out.extents[slot],
                      edge)) {
            atomicAdd(&out.edge_counts[slot], 1U);
        }
    }
}

__global__ void make_boxes_kernel(Directions directions, BoxArrays arrays, ObjectBox* boxes) {
    const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= arrays.clusters) {
        return;
    }
    const std::uint32_t first = c * kBoxDirections;
    const std::uint32_t k = best_direction(&arrays.extents[first], &arrays.edge_counts[first]);
    boxes[c] = make_box(arrays.extents[first + k], arrays.heights[c], k, directions.cosine[k],
                        directions.sine[k]);
}

std::uint32_t checked_clusters(std::uint32_t clusters) {
    return clusters <= (1U << 24) ? clusters
                                  : throw std::invalid_argument("max_clusters is too large");
}

}  // namespace
}  // namespace detail

BoxFinder::BoxFinder(const BoxLimits& limits)
    : limits_(limits),
      extents_(detail::checked_clusters(limits.max_clusters) * kBoxDirections * 4),
      edge_counts_(limits.max_clusters * kBoxDirections),
      heights_(limits.max_clusters * 3),
      boxes_(limits.max_clusters),
      host_boxes_(limits.max_clusters) {}

Status BoxFinder::run(DeviceSpan<const Point4> points, DeviceSpan<const std::uint32_t> labels,
                      std::uint32_t clusters, const BoxConfig& config,
                      cudaStream_t stream) noexcept {
    clusters_ = 0;
    if (!is_valid(config) || points.size != labels.size ||
        (points.size != 0 && (points.data == nullptr || labels.data == nullptr))) {
        return Status::invalid_argument();
    }
    if (points.size > limits_.max_points) {
        return Status::capacity(points.size);
    }
    if (clusters > limits_.max_clusters) {
        return Status::capacity(clusters);
    }
    if (clusters == 0) {
        return Status::success();
    }
    const detail::Directions directions = detail::make_directions();
    const auto edge = static_cast<std::int32_t>(std::lrintf(config.edge * detail::kBoxSteps));
    static_assert(sizeof(detail::Extent) == 4 * sizeof(std::int32_t) &&
                  sizeof(detail::ClusterHeight) == 3 * sizeof(std::int32_t));
    const detail::BoxArrays arrays{
        reinterpret_cast<detail::Extent*>(extents_.data()), edge_counts_.data(),
        reinterpret_cast<detail::ClusterHeight*>(heights_.data()), clusters};
    const std::uint32_t cluster_blocks = detail::blocks_for(clusters, detail::kThreads);
    const std::uint32_t point_blocks = detail::blocks_for(points.size, detail::kThreads);
    detail::clear_boxes_kernel<<<cluster_blocks, detail::kThreads, 0, stream>>>(arrays);
    if (points.size != 0) {
        detail::add_extents_kernel<<<point_blocks, detail::kThreads, 0, stream>>>(
            points.data, labels.data, points.size, directions, arrays);
        detail::count_edges_kernel<<<point_blocks, detail::kThreads, 0, stream>>>(
            points.data, labels.data, points.size, directions, edge, arrays);
    }
    detail::make_boxes_kernel<<<cluster_blocks, detail::kThreads, 0, stream>>>(directions, arrays,
                                                                               boxes_.data());
    if (const Status status = detail::launch_status(); !status.ok()) {
        return status;
    }
    cudaError_t error =
        cudaMemcpyAsync(host_boxes_.data(), boxes_.data(), clusters * sizeof(ObjectBox),
                        cudaMemcpyDeviceToHost, stream);
    if (error == cudaSuccess) {
        error = cudaStreamSynchronize(stream);
    }
    if (error != cudaSuccess) {
        return Status::device(error);
    }
    clusters_ = clusters;
    return Status::success();
}

}  // namespace voxelrake
