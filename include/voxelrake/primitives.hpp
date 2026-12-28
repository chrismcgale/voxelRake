#pragma once
// Scan, reduction, compaction and radix sort on the device.
//
// Each function puts its work on the stream and returns before the work ends. An error in the
// arguments or in the launch comes back as a Status. An error during the work comes back from the
// wait on the stream. No function allocates: the workspace holds the temporary memory.
// One workspace serves one stream at a time.
//
// Methods:
//   scan, compaction: decoupled look-back. Merrill and Garland, "Single-pass Parallel Prefix Scan
//                     with Decoupled Look-back", NVIDIA NVR-2016-002.
//   radix sort:       Adinets and Merrill, "Onesweep: A Faster Least Significant Digit Radix Sort
//                     for GPUs", arXiv:2206.01784.
//   terms and block-level scans: Kirk, Hwu and El Hajj, "Programming Massively Parallel
//   Processors".
#include <cstdint>

#include "voxelrake/buffer.hpp"
#include "voxelrake/status.hpp"

namespace voxelrake {

// The look-back states keep the counts in 30 bits.
inline constexpr std::uint32_t kMaxElements = (1U << 30) - 1;

class ScanWorkspace {
public:
    explicit ScanWorkspace(std::uint32_t max_elements);
    std::uint32_t max_elements() const { return max_elements_; }
    std::uint64_t* states() const { return states_.data(); }

private:
    std::uint32_t max_elements_;
    DeviceBuffer<std::uint64_t> states_;
};

class ReduceWorkspace {
public:
    explicit ReduceWorkspace(std::uint32_t max_elements);
    std::uint32_t max_elements() const { return max_elements_; }
    std::uint64_t* partials() const { return partials_.data(); }

private:
    std::uint32_t max_elements_;
    DeviceBuffer<std::uint64_t> partials_;
};

class SortWorkspace {
public:
    // max_key_bits: the largest key_bits value that a later sort will use.
    SortWorkspace(std::uint32_t max_elements, std::uint32_t max_key_bits);
    std::uint32_t max_elements() const { return max_elements_; }
    std::uint32_t max_passes() const { return max_passes_; }
    std::uint32_t* counters() const { return counters_.data(); }

private:
    std::uint32_t max_elements_;
    std::uint32_t max_passes_;
    DeviceBuffer<std::uint32_t> counters_;
};

// Sums wrap modulo 2^32. `out` can be the same memory as `in`.
Status exclusive_scan(DeviceSpan<const std::uint32_t> in, DeviceSpan<std::uint32_t> out,
                      const ScanWorkspace& workspace, cudaStream_t stream) noexcept;
Status inclusive_scan(DeviceSpan<const std::uint32_t> in, DeviceSpan<std::uint32_t> out,
                      const ScanWorkspace& workspace, cudaStream_t stream) noexcept;

// T: std::uint32_t or std::uint64_t. Sums wrap. An empty input gives 0.
template <class T>
Status reduce_sum(DeviceSpan<const T> in, T* device_result, const ReduceWorkspace& workspace,
                  cudaStream_t stream) noexcept;
// NaN values have no effect. An empty input gives +infinity (minimum) or -infinity (maximum).
Status reduce_min(DeviceSpan<const float> in, float* device_result,
                  const ReduceWorkspace& workspace, cudaStream_t stream) noexcept;
Status reduce_max(DeviceSpan<const float> in, float* device_result,
                  const ReduceWorkspace& workspace, cudaStream_t stream) noexcept;

// Copies in[i] to `out` for each i with flags[i] != 0, in the input order, and writes the number of
// copies to *device_count. `out` must hold in.size elements, so that no element can be lost.
// kInvalidArgument: flags.size is not in.size, or `out` overlaps `in`. T: std::uint32_t or Point4.
template <class T>
Status compact(DeviceSpan<const T> in, DeviceSpan<const std::uint8_t> flags, DeviceSpan<T> out,
               std::uint32_t* device_count, const ScanWorkspace& workspace,
               cudaStream_t stream) noexcept;

// The sort reads and writes both buffers. On return, `keys` and `values` name the sorted data: the
// function swaps the spans when the number of passes is odd.
template <class Key>
struct SortKeys {
    DeviceSpan<Key> keys;
    DeviceSpan<Key> spare_keys;
};
template <class Key>
struct SortPairs {
    DeviceSpan<Key> keys;
    DeviceSpan<Key> spare_keys;
    DeviceSpan<std::uint32_t> values;
    DeviceSpan<std::uint32_t> spare_values;
};

// Stable ascending sort by the low key_bits bits. It uses ceil(key_bits / 8) passes.
// Key: std::uint32_t or std::uint64_t. kInvalidArgument: a buffer overlaps its spare buffer.
template <class Key>
Status radix_sort(SortKeys<Key>& data, std::uint32_t key_bits, const SortWorkspace& workspace,
                  cudaStream_t stream) noexcept;
template <class Key>
Status radix_sort(SortPairs<Key>& data, std::uint32_t key_bits, const SortWorkspace& workspace,
                  cudaStream_t stream) noexcept;

}  // namespace voxelrake
