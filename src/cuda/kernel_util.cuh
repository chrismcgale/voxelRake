#pragma once
// Small device functions that the native kernels share.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "voxelrake/status.hpp"

namespace voxelrake::detail {

inline constexpr std::uint32_t kThreads = 256;
inline constexpr std::uint32_t kWarpSize = 32;
inline constexpr std::uint32_t kWarps = kThreads / kWarpSize;

constexpr std::uint32_t blocks_for(std::uint64_t items, std::uint32_t items_per_block) {
    return static_cast<std::uint32_t>((items + items_per_block - 1) / items_per_block);
}

// True if [a, a + a_count) and [b, b + b_count) have a common byte.
template <class A, class B>
bool overlap(const A* a, std::size_t a_count, const B* b, std::size_t b_count) {
    const auto a_begin = reinterpret_cast<std::uintptr_t>(a);
    const auto b_begin = reinterpret_cast<std::uintptr_t>(b);
    return a_begin < b_begin + b_count * sizeof(B) && b_begin < a_begin + a_count * sizeof(A);
}

template <class T>
struct BlockSum {
    T before;  // sum of the values of all threads with a smaller index
    T total;
};

// Exclusive scan of one value for each thread of a block of kThreads threads.
// warp_totals: shared memory for kWarps values.
template <class T>
__device__ __forceinline__ BlockSum<T> block_exclusive_sum(T value, T* warp_totals) {
    const std::uint32_t lane = threadIdx.x % kWarpSize;
    const std::uint32_t warp = threadIdx.x / kWarpSize;
    T inclusive = value;
    for (std::uint32_t distance = 1; distance < kWarpSize; distance *= 2) {
        const T other = __shfl_up_sync(0xffffffffU, inclusive, distance);
        if (lane >= distance) {
            inclusive += other;
        }
    }
    if (lane == kWarpSize - 1) {
        warp_totals[warp] = inclusive;
    }
    __syncthreads();
    BlockSum<T> sum{inclusive - value, 0};
    for (std::uint32_t w = 0; w < kWarps; ++w) {
        if (w < warp) {
            sum.before += warp_totals[w];
        }
        sum.total += warp_totals[w];
    }
    return sum;
}

// Look-back states. An aligned store of the whole word publishes the flag and the value together,
// so a reader can never see a new flag with an old value.
template <class Word>
__device__ __forceinline__ Word load_state(const Word* address) {
    return *static_cast<const volatile Word*>(address);
}
template <class Word>
__device__ __forceinline__ void store_state(Word* address, Word word) {
    *static_cast<volatile Word*>(address) = word;
}

inline constexpr std::uint32_t kStateEmpty = 0;     // the memset value
inline constexpr std::uint32_t kStateLocal = 1;     // the sum of this tile
inline constexpr std::uint32_t kStateComplete = 2;  // the sum of this tile and all earlier tiles

}  // namespace voxelrake::detail
