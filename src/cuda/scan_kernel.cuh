#pragma once
// Single-pass scan with decoupled look-back. The input is a functor, so that a caller can compute
// the values from other data and does not need one more kernel and one more array.
//
// Each block takes the next tile number from a counter. The tile order is then the start order, and
// each block waits only for blocks that already run. This gives forward progress.
//
// workspace.states()[0] is the tile counter; states()[1 + tile] is the state of a tile.
#include "kernel_util.cuh"
#include "voxelrake/primitives.hpp"

namespace voxelrake::detail {

inline constexpr std::uint32_t kScanItems = 16;  // values for each thread
inline constexpr std::uint32_t kScanTile = kThreads * kScanItems;

// Publishes the sum of this tile and returns the sum of all earlier tiles. One thread calls it.
__device__ __forceinline__ std::uint32_t scan_look_back(std::uint64_t* states, std::uint32_t tile,
                                                        std::uint32_t tile_sum) {
    const auto pack = [](std::uint32_t flag, std::uint32_t sum) {
        return std::uint64_t{flag} << 32 | sum;
    };
    if (tile == 0) {
        store_state(&states[0], pack(kStateComplete, tile_sum));
        return 0;
    }
    store_state(&states[tile], pack(kStateLocal, tile_sum));
    std::uint32_t before = 0;
    for (std::uint32_t t = tile - 1;;) {
        const std::uint64_t state = load_state(&states[t]);
        const auto flag = static_cast<std::uint32_t>(state >> 32);
        if (flag == kStateEmpty) {
            continue;
        }
        before += static_cast<std::uint32_t>(state);
        if (flag == kStateComplete) {
            break;
        }
        --t;  // tile 0 is always complete, so t cannot go below 0
    }
    store_state(&states[tile], pack(kStateComplete, before + tile_sum));
    return before;
}

__device__ __forceinline__ std::uint32_t take_tile(std::uint64_t* states) {
    return static_cast<std::uint32_t>(
        atomicAdd(reinterpret_cast<unsigned long long*>(states), 1ULL));
}

template <bool kInclusive, class Input>
__global__ void scan_kernel(Input input, std::uint32_t* out, std::uint32_t n,
                            std::uint64_t* states) {
    __shared__ std::uint32_t values[kScanTile];
    __shared__ std::uint32_t warp_totals[kWarps];
    __shared__ std::uint32_t shared_tile;
    __shared__ std::uint32_t shared_before;
    const std::uint32_t t = threadIdx.x;
    if (t == 0) {
        shared_tile = take_tile(states);
    }
    __syncthreads();
    const std::uint32_t tile = shared_tile;
    const std::uint32_t base = tile * kScanTile;

    // Neighbour threads read neighbour addresses. Shared memory then gives each thread one run.
    for (std::uint32_t k = t; k < kScanTile; k += kThreads) {
        values[k] = base + k < n ? input(base + k) : 0;
    }
    __syncthreads();
    std::uint32_t run_sum = 0;
    for (std::uint32_t k = 0; k < kScanItems; ++k) {
        run_sum += values[t * kScanItems + k];
    }
    const BlockSum<std::uint32_t> sum = block_exclusive_sum(run_sum, warp_totals);
    if (t == 0) {
        shared_before = scan_look_back(states + 1, tile, sum.total);
    }
    __syncthreads();
    std::uint32_t running = shared_before + sum.before;
    for (std::uint32_t k = 0; k < kScanItems; ++k) {
        std::uint32_t& slot = values[t * kScanItems + k];
        const std::uint32_t value = slot;
        slot = kInclusive ? running + value : running;
        running += value;
    }
    __syncthreads();
    for (std::uint32_t k = t; k < kScanTile; k += kThreads) {
        if (base + k < n) {
            out[base + k] = values[k];
        }
    }
}

inline cudaError_t clear_scan_states(const ScanWorkspace& workspace, std::uint32_t tiles,
                                     cudaStream_t stream) {
    return cudaMemsetAsync(workspace.states(), 0, (std::size_t{tiles} + 1) * sizeof(std::uint64_t),
                           stream);
}

template <bool kInclusive, class Input>
Status launch_scan(Input input, std::uint32_t* out, std::uint32_t n, const ScanWorkspace& workspace,
                   cudaStream_t stream) {
    if (n > workspace.max_elements()) {
        return Status::capacity(n);
    }
    if (n == 0) {
        return Status::success();
    }
    const std::uint32_t tiles = blocks_for(n, kScanTile);
    if (const cudaError_t error = clear_scan_states(workspace, tiles, stream);
        error != cudaSuccess) {
        return Status::device(error);
    }
    scan_kernel<kInclusive><<<tiles, kThreads, 0, stream>>>(input, out, n, workspace.states());
    return launch_status();
}

}  // namespace voxelrake::detail
