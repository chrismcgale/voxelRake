// LSD radix sort with 8-bit digits, in the style of Onesweep (Adinets and Merrill).
// One kernel counts the digits of all passes. Then each pass moves the data one time: a block ranks
// its tile, finds the number of equal digits in earlier tiles by look-back, and writes the output.
//
// Workspace layout, in 32-bit words, with P passes:
//     [P]              tile counters
//     [P * 256]        global histograms, then the first output index of each digit
//     [P * tiles * 256] look-back states: flag in the top 2 bits, count in the low 30 bits
#include <type_traits>

#include "kernel_util.cuh"
#include "voxelrake/primitives.hpp"

namespace voxelrake {
namespace detail {
namespace {

constexpr std::uint32_t kDigitBits = 8;
constexpr std::uint32_t kDigits = 1U << kDigitBits;
static_assert(kDigits == kThreads, "one thread owns one digit in the look-back");

// Fewer items for 64-bit keys keep the shared memory of a block below 48 KB.
template <class Key>
constexpr std::uint32_t kSortItems = sizeof(Key) == 4 ? 16 : 12;
template <class Key>
constexpr std::uint32_t kSortTile = kThreads * kSortItems<Key>;
constexpr std::uint32_t kSmallestSortTile = kSortTile<std::uint64_t>;

__host__ __device__ constexpr std::uint32_t passes_for(std::uint32_t key_bits) {
    return (key_bits + kDigitBits - 1) / kDigitBits;
}

template <class Key>
__device__ __forceinline__ std::uint32_t digit_of(Key key, std::uint32_t shift,
                                                  std::uint32_t mask) {
    return static_cast<std::uint32_t>(key >> shift) & mask;
}

template <class Key>
__global__ void digit_count_kernel(const Key* keys, std::uint32_t n, std::uint32_t key_bits,
                                   std::uint32_t* histograms) {
    __shared__ std::uint32_t local[sizeof(Key) * kDigits];
    const std::uint32_t passes = passes_for(key_bits);
    for (std::uint32_t i = threadIdx.x; i < passes * kDigits; i += kThreads) {
        local[i] = 0;
    }
    __syncthreads();
    const std::uint32_t step = gridDim.x * kThreads;
    for (std::uint64_t i = blockIdx.x * kThreads + threadIdx.x; i < n; i += step) {
        const Key key = keys[i];
        for (std::uint32_t p = 0; p < passes; ++p) {
            const std::uint32_t shift = p * kDigitBits;
            const std::uint32_t mask = (1U << min(kDigitBits, key_bits - shift)) - 1;
            atomicAdd(&local[p * kDigits + digit_of(key, shift, mask)], 1U);
        }
    }
    __syncthreads();
    for (std::uint32_t i = threadIdx.x; i < passes * kDigits; i += kThreads) {
        if (local[i] != 0) {
            atomicAdd(&histograms[i], local[i]);
        }
    }
}

// One block turns one histogram into the first output index of each digit.
__global__ void digit_start_kernel(std::uint32_t* histograms) {
    __shared__ std::uint32_t warp_totals[kWarps];
    std::uint32_t* const slot = histograms + blockIdx.x * kDigits + threadIdx.x;
    *slot = block_exclusive_sum(*slot, warp_totals).before;
}

// Number of keys with this digit in all earlier tiles. One thread for each digit calls it.
__device__ __forceinline__ std::uint32_t digit_look_back(std::uint32_t* states, std::uint32_t tile,
                                                         std::uint32_t digit, std::uint32_t count) {
    constexpr std::uint32_t kValueMask = (1U << 30) - 1;
    std::uint32_t* const own = states + std::size_t{tile} * kDigits + digit;
    if (tile == 0) {
        store_state(own, kStateComplete << 30 | count);
        return 0;
    }
    store_state(own, kStateLocal << 30 | count);
    std::uint32_t before = 0;
    for (const std::uint32_t* other = own - kDigits;;) {
        const std::uint32_t state = load_state(other);
        if (state >> 30 == kStateEmpty) {
            continue;
        }
        before += state & kValueMask;
        if (state >> 30 == kStateComplete) {
            break;
        }
        other -= kDigits;
    }
    store_state(own, kStateComplete << 30 | (before + count));
    return before;
}

template <class Key, bool kHasValues>
__global__ void sort_pass_kernel(const Key* keys_in, const std::uint32_t* values_in, Key* keys_out,
                                 std::uint32_t* values_out, std::uint32_t n, std::uint32_t shift,
                                 std::uint32_t mask, std::uint32_t* tile_counter,
                                 const std::uint32_t* digit_starts, std::uint32_t* states) {
    constexpr std::uint32_t kItems = kSortItems<Key>;
    constexpr std::uint32_t kTile = kSortTile<Key>;
    __shared__ Key sorted[kTile];
    __shared__ std::uint16_t warp_counts[kWarps][kDigits];
    __shared__ std::uint32_t digit_first[kDigits];  // first slot of a digit in the sorted tile
    __shared__ std::uint32_t digit_shift[kDigits];  // output index minus slot
    __shared__ std::uint32_t warp_totals[kWarps];
    __shared__ std::uint32_t shared_tile;

    const std::uint32_t t = threadIdx.x;
    const std::uint32_t lane = t % kWarpSize;
    const std::uint32_t warp = t / kWarpSize;
    if (t == 0) {
        shared_tile = atomicAdd(tile_counter, 1U);
    }
    for (std::uint32_t i = t; i < kWarps * kDigits; i += kThreads) {
        warp_counts[i / kDigits][i % kDigits] = 0;
    }
    __syncthreads();
    const std::uint32_t tile = shared_tile;
    const std::uint32_t base = tile * kTile;
    const std::uint32_t valid = min(kTile, n - base);

    // Each warp owns one run of the tile and reads it row by row, so (warp, k, lane) is the input
    // order and the ranks below are stable. Empty slots after the last key get the largest digit:
    // they are last in the input order, so they take the last slots of the tile.
    const std::uint32_t source = base + warp * kWarpSize * kItems + lane;
    Key keys[kItems];
    std::uint16_t ranks[kItems];
    for (std::uint32_t k = 0; k < kItems; ++k) {
        const std::uint32_t i = source + k * kWarpSize;
        keys[k] = i < n ? keys_in[i] : ~Key{0};
        const std::uint32_t digit = digit_of(keys[k], shift, mask);
        std::uint32_t peers = 0xffffffffU;  // lanes of this row with the same digit
        for (std::uint32_t bit = 0; bit < kDigitBits; ++bit) {
            const bool is_set = (digit >> bit & 1U) != 0;
            const std::uint32_t votes = __ballot_sync(0xffffffffU, is_set);
            peers &= is_set ? votes : ~votes;
        }
        const std::uint32_t earlier = __popc(peers & ((1U << lane) - 1));
        const std::uint32_t row_start = warp_counts[warp][digit];
        __syncwarp();
        if (earlier == 0) {
            warp_counts[warp][digit] = static_cast<std::uint16_t>(row_start + __popc(peers));
        }
        __syncwarp();
        ranks[k] = static_cast<std::uint16_t>(row_start + earlier);
    }
    __syncthreads();

    // From here to the next barrier, thread t works for digit t.
    std::uint32_t tile_count = 0;
    for (std::uint32_t w = 0; w < kWarps; ++w) {
        const std::uint32_t count = warp_counts[w][t];
        warp_counts[w][t] = static_cast<std::uint16_t>(tile_count);
        tile_count += count;
    }
    // Only the last tile has empty slots, and no tile reads the count of the last tile.
    const std::uint32_t before = digit_look_back(states, tile, t, tile_count);
    const std::uint32_t first = block_exclusive_sum(tile_count, warp_totals).before;
    digit_first[t] = first;
    digit_shift[t] = digit_starts[t] + before - first;  // can wrap; the sum below is correct
    __syncthreads();

    for (std::uint32_t k = 0; k < kItems; ++k) {
        const std::uint32_t digit = digit_of(keys[k], shift, mask);
        ranks[k] =
            static_cast<std::uint16_t>(ranks[k] + digit_first[digit] + warp_counts[warp][digit]);
        sorted[ranks[k]] = keys[k];
    }
    __syncthreads();
    std::uint32_t targets[kItems];
    for (std::uint32_t k = 0; k < kItems; ++k) {
        const std::uint32_t slot = t + k * kThreads;
        if (slot < valid) {
            const Key key = sorted[slot];
            targets[k] = slot + digit_shift[digit_of(key, shift, mask)];
            keys_out[targets[k]] = key;
        }
    }
    if constexpr (kHasValues) {
        __syncthreads();
        auto* const sorted_values = reinterpret_cast<std::uint32_t*>(sorted);
        for (std::uint32_t k = 0; k < kItems; ++k) {
            const std::uint32_t i = source + k * kWarpSize;
            if (i < n) {
                sorted_values[ranks[k]] = values_in[i];
            }
        }
        __syncthreads();
        for (std::uint32_t k = 0; k < kItems; ++k) {
            const std::uint32_t slot = t + k * kThreads;
            if (slot < valid) {
                values_out[targets[k]] = sorted_values[slot];
            }
        }
    }
}

template <class Key, bool kHasValues>
Status sort(SortPairs<Key>& data, std::uint32_t key_bits, const SortWorkspace& workspace,
            cudaStream_t stream) {
    const std::uint32_t n = data.keys.size;
    if (key_bits == 0 || key_bits > sizeof(Key) * 8) {
        return Status::invalid_argument();
    }
    const std::uint32_t passes = passes_for(key_bits);
    if (passes > workspace.max_passes()) {
        return Status::invalid_argument();
    }
    if (n > workspace.max_elements() || data.spare_keys.size < n) {
        return Status::capacity(n);
    }
    if (kHasValues && (data.values.size < n || data.spare_values.size < n)) {
        return Status::capacity(n);
    }
    if (n <= 1) {
        return Status::success();
    }
    if (data.keys.data == nullptr || data.spare_keys.data == nullptr ||
        (kHasValues && (data.values.data == nullptr || data.spare_values.data == nullptr))) {
        return Status::invalid_argument();
    }

    const std::uint32_t tiles = blocks_for(n, kSortTile<Key>);
    std::uint32_t* const tile_counters = workspace.counters();
    std::uint32_t* const digit_starts = tile_counters + passes;
    std::uint32_t* const states = digit_starts + std::size_t{passes} * kDigits;
    const std::size_t words = passes * (1 + kDigits + std::size_t{tiles} * kDigits);
    if (const cudaError_t error =
            cudaMemsetAsync(tile_counters, 0, words * sizeof(std::uint32_t), stream);
        error != cudaSuccess) {
        return Status::device(error);
    }
    constexpr std::uint32_t kMaxCountBlocks = 256;
    const std::uint32_t count_blocks = std::min(blocks_for(n, kThreads * 16), kMaxCountBlocks);
    digit_count_kernel<<<count_blocks, kThreads, 0, stream>>>(data.keys.data, n, key_bits,
                                                              digit_starts);
    digit_start_kernel<<<passes, kThreads, 0, stream>>>(digit_starts);
    for (std::uint32_t p = 0; p < passes; ++p) {
        const std::uint32_t shift = p * kDigitBits;
        const std::uint32_t mask = (1U << std::min(kDigitBits, key_bits - shift)) - 1;
        sort_pass_kernel<Key, kHasValues><<<tiles, kThreads, 0, stream>>>(
            data.keys.data, data.values.data, data.spare_keys.data, data.spare_values.data, n,
            shift, mask, tile_counters + p, digit_starts + p * kDigits,
            states + std::size_t{p} * tiles * kDigits);
        std::swap(data.keys, data.spare_keys);
        std::swap(data.values, data.spare_values);
    }
    data.keys.size = n;
    data.values.size = kHasValues ? n : 0;
    return launch_status();
}

std::uint32_t counter_words(std::uint32_t max_elements, std::uint32_t passes) {
    const std::uint64_t tiles = blocks_for(max_elements, kSmallestSortTile);
    const std::uint64_t words = passes * (1 + kDigits + tiles * kDigits);
    if (max_elements > kMaxElements || passes == 0 || passes > sizeof(std::uint64_t) ||
        words > UINT32_MAX) {
        throw std::invalid_argument("the sort workspace is too large or has a bad key size");
    }
    return static_cast<std::uint32_t>(words);
}

}  // namespace
}  // namespace detail

SortWorkspace::SortWorkspace(std::uint32_t max_elements, std::uint32_t max_key_bits)
    : max_elements_(max_elements),
      max_passes_(detail::passes_for(max_key_bits)),
      counters_(detail::counter_words(max_elements, max_passes_)) {}

template <class Key>
Status radix_sort(SortKeys<Key>& data, std::uint32_t key_bits, const SortWorkspace& workspace,
                  cudaStream_t stream) noexcept {
    SortPairs<Key> pairs{data.keys, data.spare_keys, {}, {}};
    const Status status = detail::sort<Key, false>(pairs, key_bits, workspace, stream);
    data = {pairs.keys, pairs.spare_keys};
    return status;
}
template <class Key>
Status radix_sort(SortPairs<Key>& data, std::uint32_t key_bits, const SortWorkspace& workspace,
                  cudaStream_t stream) noexcept {
    return detail::sort<Key, true>(data, key_bits, workspace, stream);
}

template Status radix_sort(SortKeys<std::uint32_t>&, std::uint32_t, const SortWorkspace&,
                           cudaStream_t) noexcept;
template Status radix_sort(SortKeys<std::uint64_t>&, std::uint32_t, const SortWorkspace&,
                           cudaStream_t) noexcept;
template Status radix_sort(SortPairs<std::uint32_t>&, std::uint32_t, const SortWorkspace&,
                           cudaStream_t) noexcept;
template Status radix_sort(SortPairs<std::uint64_t>&, std::uint32_t, const SortWorkspace&,
                           cudaStream_t) noexcept;

}  // namespace voxelrake
