#pragma once
// Sorted grid with a hash table of the occupied cells, for searches within a fixed radius.
//
// The points of one cell are neighbours in memory (Green, "Particle Simulation using CUDA", 2010).
// The table has open addressing with linear probing, and it is at most half full.
#include "voxelrake/buffer.hpp"
#include "voxelrake/primitives.hpp"
#include "voxelrake/status.hpp"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake {

struct CellRange {
    std::uint32_t begin, end;  // sorted points; begin == end: no points
};

// Device pointers for the kernels.
struct GridView {
    const Point4* points;        // in ascending key order
    const std::uint64_t* keys;   // key of each sorted point; kRejectedKey comes last
    const std::uint32_t* order;  // input index of each sorted point
    const std::uint64_t* slots;  // cell key of each slot, or kRejectedKey
    const CellRange* ranges;     // points of the cell in each slot
    std::uint32_t slot_mask;
    std::uint32_t size;
    VoxelConfig cells;  // leaf = edge of a cell
};

class NeighbourGrid {
public:
    explicit NeighbourGrid(std::uint32_t max_points);

    // Puts the work on the stream and returns before it ends. cells.leaf is the edge of a cell.
    Status build(DeviceSpan<const Point4> points, const VoxelConfig& cells,
                 cudaStream_t stream) noexcept;
    // Valid until the next build.
    const GridView& view() const { return view_; }
    // Points without a cell. Valid on the device after the work of build().
    const std::uint32_t* device_rejected() const { return rejected_.data(); }

private:
    std::uint32_t max_points_;
    GridView view_{};
    DeviceBuffer<std::uint64_t> keys_, spare_keys_, slots_;
    DeviceBuffer<std::uint32_t> order_, spare_order_, rejected_;
    DeviceBuffer<Point4> sorted_;
    DeviceBuffer<CellRange> ranges_;
    SortWorkspace sort_workspace_;
};

}  // namespace voxelrake
