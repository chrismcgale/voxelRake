#pragma once
// Voxel filter: one centroid and one point count for each occupied voxel.
//
// Steps: 64-bit keys, radix sort, voxel numbers by scan, integer sums, centroids.
// See voxel_key.hpp for the frame, the range, the rejected points and the bit-exact sums.
#include <cstdint>

#include "voxelrake/buffer.hpp"
#include "voxelrake/primitives.hpp"
#include "voxelrake/status.hpp"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake {

struct VoxelLimits {
    std::uint32_t max_points;
    std::uint32_t max_voxels;
};

struct VoxelStats {
    std::uint32_t voxels;        // occupied voxels, also when they do not fit
    std::uint32_t non_finite;    // rejected points with NaN or infinity
    std::uint32_t out_of_range;  // rejected points outside of the key range
};

class VoxelFilter {
public:
    explicit VoxelFilter(const VoxelLimits& limits);

    // Filters `points` and waits for the result. It does not allocate.
    // kCapacity: there are more points or more voxels than the limits; `required` gives the number.
    // If the voxels do not fit, stats is valid, but the output is not complete: do not use it.
    Status run(DeviceSpan<const Point4> points, const VoxelConfig& config, cudaStream_t stream,
               VoxelStats& stats) noexcept;

    // Device output of the last run, in ascending key order. Valid until the next run.
    DeviceSpan<const Point4> centroids() const { return centroids_.first(voxels_); }  // w = 1
    DeviceSpan<const std::uint32_t> counts() const { return counts_.first(voxels_); }
    DeviceSpan<const std::uint64_t> keys() const { return voxel_keys_.first(voxels_); }

private:
    VoxelLimits limits_;
    std::uint32_t voxels_ = 0;
    DeviceBuffer<std::uint64_t> point_keys_, spare_keys_;
    DeviceBuffer<std::uint32_t> order_, spare_order_, voxel_numbers_;
    DeviceBuffer<std::int64_t> offset_sums_;  // x, y and z sums of each voxel
    DeviceBuffer<Point4> centroids_;
    DeviceBuffer<std::uint32_t> counts_;
    DeviceBuffer<std::uint64_t> voxel_keys_;
    DeviceBuffer<VoxelStats> device_stats_;
    PinnedBuffer<VoxelStats> host_stats_;
    ScanWorkspace scan_workspace_;
    SortWorkspace sort_workspace_;
};

}  // namespace voxelrake
