#pragma once
// The stages of the voxel filter that are not primitives. The CUB reference uses the same stages, so
// a comparison of the two filters shows only the effect of the sort and the scan.
#include "kernel_util.cuh"
#include "voxelrake/voxel_filter.hpp"

namespace voxelrake::detail {

// 1 at the first point of each voxel in the sorted keys. Its inclusive scan gives the voxel number
// of each point, from 1.
struct VoxelHead {
    const std::uint64_t* keys;
    __host__ __device__ std::uint32_t operator()(std::uint32_t i) const {
        return keys[i] != kRejectedKey && (i == 0 || keys[i] != keys[i - 1]) ? 1 : 0;
    }
};

struct VoxelArrays {
    std::int64_t* offset_sums;
    Point4* centroids;
    std::uint32_t* counts;
    std::uint64_t* keys;
    std::uint32_t max_voxels;
};

// Clears the rejected counts, then writes a key and an index for each point.
Status launch_make_keys(DeviceSpan<const Point4> points, const VoxelConfig& config,
                        std::uint64_t* keys, std::uint32_t* order, VoxelStats* stats,
                        cudaStream_t stream);

// Adds the points to their voxels, then writes the centroids and stats->voxels.
Status launch_voxel_means(DeviceSpan<const Point4> points, const VoxelConfig& config,
                          const std::uint64_t* sorted_keys, const std::uint32_t* order,
                          const std::uint32_t* voxel_numbers, const VoxelArrays& out,
                          VoxelStats* stats, cudaStream_t stream);

// Copies the counts to the host, waits, and checks the voxel capacity.
Status finish_voxels(const VoxelStats* device_stats, VoxelStats* pinned_stats,
                     std::uint32_t max_voxels, cudaStream_t stream, VoxelStats& stats);

}  // namespace voxelrake::detail
