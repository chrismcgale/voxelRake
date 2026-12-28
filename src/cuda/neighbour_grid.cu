#include "voxelrake/neighbour_grid.hpp"

#include <bit>

#include "grid_lookup.cuh"
#include "kernel_util.cuh"

namespace voxelrake {
namespace detail {
namespace {

std::uint32_t slots_for(std::uint32_t points) { return std::bit_ceil(std::max(points, 1U)) * 2; }

__global__ void cell_keys_kernel(const Point4* points, std::uint32_t n, VoxelConfig cells,
                                 std::uint64_t* keys, std::uint32_t* order,
                                 std::uint32_t* rejected) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    keys[i] = make_key(points[i], cells).key;
    order[i] = i;
    if (keys[i] == kRejectedKey) {
        atomicAdd(rejected, 1U);
    }
}

// Copies the points to the sorted order. The first point of each cell puts the cell in the table.
// The slot of a cell can change between runs, but a search always gives the same range.
__global__ void fill_table_kernel(const Point4* points, GridView grid, Point4* sorted,
                                  std::uint64_t* slots, CellRange* ranges) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= grid.size) {
        return;
    }
    sorted[s] = points[grid.order[s]];
    const std::uint64_t key = grid.keys[s];
    if (key == kRejectedKey || (s != 0 && grid.keys[s - 1] == key)) {
        return;
    }
    using Word = unsigned long long;
    for (std::uint32_t slot = static_cast<std::uint32_t>(mix_bits(key)) & grid.slot_mask;;
         slot = (slot + 1) & grid.slot_mask) {
        if (atomicCAS(reinterpret_cast<Word*>(&slots[slot]), static_cast<Word>(kRejectedKey),
                      static_cast<Word>(key)) == kRejectedKey) {
            ranges[slot].begin = s;
            return;
        }
    }
}

// The last point of each cell writes the end of the range.
__global__ void close_ranges_kernel(GridView grid, CellRange* ranges) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= grid.size) {
        return;
    }
    const std::uint64_t key = grid.keys[s];
    if (key == kRejectedKey || (s + 1 != grid.size && grid.keys[s + 1] == key)) {
        return;
    }
    std::uint32_t slot = static_cast<std::uint32_t>(mix_bits(key)) & grid.slot_mask;
    while (grid.slots[slot] != key) {
        slot = (slot + 1) & grid.slot_mask;
    }
    ranges[slot].end = s + 1;
}

}  // namespace
}  // namespace detail

NeighbourGrid::NeighbourGrid(std::uint32_t max_points)
    : max_points_(max_points <= kMaxElements
                      ? max_points
                      : throw std::invalid_argument("max_points is too large")),
      keys_(max_points),
      spare_keys_(max_points),
      slots_(detail::slots_for(max_points)),
      order_(max_points),
      spare_order_(max_points),
      rejected_(1),
      sorted_(max_points),
      ranges_(detail::slots_for(max_points)),
      sort_workspace_(max_points, 3 * kMaxAxisBits + 1) {}

Status NeighbourGrid::build(DeviceSpan<const Point4> points, const VoxelConfig& cells,
                            cudaStream_t stream) noexcept {
    view_ = {};
    if (!is_valid(cells) || (points.data == nullptr && points.size != 0)) {
        return Status::invalid_argument();
    }
    if (points.size > max_points_) {
        return Status::capacity(points.size);
    }
    const std::uint32_t n = points.size;
    // A smaller cloud uses a smaller part of the table, so the clear costs less.
    const std::uint32_t slot_count = detail::slots_for(n);
    cudaError_t error = cudaMemsetAsync(rejected_.data(), 0, sizeof(std::uint32_t), stream);
    if (error == cudaSuccess) {
        static_assert(kRejectedKey == ~std::uint64_t{0});
        error = cudaMemsetAsync(slots_.data(), 0xff, slot_count * sizeof(std::uint64_t), stream);
    }
    if (error != cudaSuccess) {
        return Status::device(error);
    }
    SortPairs<std::uint64_t> sorted{keys_.first(n), spare_keys_.first(n), order_.first(n),
                                    spare_order_.first(n)};
    const std::uint32_t blocks = detail::blocks_for(n, detail::kThreads);
    if (n != 0) {
        detail::cell_keys_kernel<<<blocks, detail::kThreads, 0, stream>>>(
            points.data, n, cells, keys_.data(), order_.data(), rejected_.data());
        Status status = detail::launch_status();
        if (status.ok()) {
            status = radix_sort(sorted, sort_bits(cells), sort_workspace_, stream);
        }
        if (!status.ok()) {
            return status;
        }
    }
    const GridView view{sorted_.data(),
                        sorted.keys.data,
                        sorted.values.data,
                        slots_.data(),
                        ranges_.data(),
                        slot_count - 1,
                        n,
                        cells};
    if (n != 0) {
        detail::fill_table_kernel<<<blocks, detail::kThreads, 0, stream>>>(
            points.data, view, sorted_.data(), slots_.data(), ranges_.data());
        detail::close_ranges_kernel<<<blocks, detail::kThreads, 0, stream>>>(view, ranges_.data());
    }
    const Status status = detail::launch_status();
    if (status.ok()) {
        view_ = view;
    }
    return status;
}

}  // namespace voxelrake
