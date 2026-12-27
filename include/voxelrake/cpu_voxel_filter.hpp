#pragma once
// Reference voxel filter on one CPU thread. It needs no CUDA and gives the same bits as the device.
#include <cstdint>
#include <span>
#include <vector>

#include "voxelrake/cpu_radix_sort.hpp"
#include "voxelrake/status.hpp"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake::cpu {

struct VoxelCloud {
    std::vector<std::uint64_t> keys;  // ascending
    std::vector<Point4> centroids;    // w = 1
    std::vector<std::uint32_t> counts;
    std::uint32_t non_finite = 0;
    std::uint32_t out_of_range = 0;
};

// Keeps the memory between frames, so that a repeated call with the same size does not allocate.
class VoxelFilter {
public:
    Status run(std::span<const Point4> points, const VoxelConfig& config, VoxelCloud& out);

private:
    std::vector<KeyValue<std::uint64_t>> entries_;  // key and point index
    std::vector<KeyValue<std::uint64_t>> spare_;
};

}  // namespace voxelrake::cpu
