#pragma once
// Arithmetic of the clusters for the host and the device, compiled without fused multiply-add.
#include "voxelrake/clusters.hpp"

#if defined(__CUDACC__)
#define HOST_DEVICE_INLINE __host__ __device__ inline
#else
#define HOST_DEVICE_INLINE inline
#endif

namespace voxelrake::detail {

// Two points within the radius must be in the same cell or in cells that touch. The distance test
// and the cell numbers are rounded. With 13 bits, a cell number has an error of less than 2^-11
// cells, so a cell that is 2^-9 larger than the radius is sufficient.
HOST_DEVICE_INLINE VoxelConfig grid_cells(float radius, std::uint32_t axis_bits) {
    return {radius * (1.0F + 0x1p-9F), axis_bits};
}

HOST_DEVICE_INLINE bool within(const Point4& a, const Point4& b, float squared_radius) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    const float dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz <= squared_radius;
}

// The 13 cells that touch a cell and have a smaller key. dz comes first because z has the highest
// bits of the key.
struct CellStep {
    std::int8_t x, y, z;
};
HOST_DEVICE_INLINE CellStep near_cell(int k) {  // k: 0 to 26; 13 is the cell itself
    return {static_cast<std::int8_t>(k % 3 - 1), static_cast<std::int8_t>(k / 3 % 3 - 1),
            static_cast<std::int8_t>(k / 9 - 1)};
}

HOST_DEVICE_INLINE CellStep earlier_cell(int k) { return near_cell(k); }  // k: 0 to 12

// The key of cell + step, or kRejectedKey if it is out of the range.
HOST_DEVICE_INLINE std::uint64_t neighbour_key(const Cell& cell, const CellStep& step,
                                               std::uint32_t axis_bits) {
    const std::int32_t half = std::int32_t{1} << (axis_bits - 1);
    const std::int32_t x = cell.x + step.x;
    const std::int32_t y = cell.y + step.y;
    const std::int32_t z = cell.z + step.z;
    if (x < -half || x >= half || y < -half || y >= half || z < -half || z >= half) {
        return kRejectedKey;
    }
    return static_cast<std::uint64_t>(z + half) << (2 * axis_bits) |
           static_cast<std::uint64_t>(y + half) << axis_bits | static_cast<std::uint64_t>(x + half);
}

}  // namespace voxelrake::detail

#undef HOST_DEVICE_INLINE
