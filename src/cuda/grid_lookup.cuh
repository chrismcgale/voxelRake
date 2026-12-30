#pragma once
// Search in the cell table of a NeighbourGrid.
#include "../common/hash.hpp"
#include "voxelrake/neighbour_grid.hpp"

namespace voxelrake::detail {

__device__ __forceinline__ CellRange find_cell(const GridView& grid, std::uint64_t key) {
    if (key == kRejectedKey) {
        return {0, 0};
    }
    // The table is at most half full, so an empty slot ends each search.
    for (std::uint32_t slot = static_cast<std::uint32_t>(mix_bits(key)) & grid.slot_mask;;
         slot = (slot + 1) & grid.slot_mask) {
        const std::uint64_t found = grid.slots[slot];
        if (found == key) {
            return grid.ranges[slot];
        }
        if (found == kRejectedKey) {
            return {0, 0};
        }
    }
}

}  // namespace voxelrake::detail
