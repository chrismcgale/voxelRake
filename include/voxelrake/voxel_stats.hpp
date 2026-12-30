#pragma once
#include <cstdint>

namespace voxelrake {

struct VoxelStats {
    std::uint32_t voxels;        // occupied voxels, also when they do not fit
    std::uint32_t non_finite;    // rejected points with NaN or infinity
    std::uint32_t out_of_range;  // rejected points outside of the key range
};

}  // namespace voxelrake
