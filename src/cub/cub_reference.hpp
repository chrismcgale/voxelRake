#pragma once
// The same operations through CUB from the CUDA toolkit. This is a second oracle for the tests and
// a baseline for the benchmark. The library does not use it.
#include "voxelrake/voxel_filter.hpp"

namespace voxelrake::cub_reference {

// Temporary memory for one operation. bytes: from the matching *_bytes function.
class Workspace {
public:
    explicit Workspace(std::size_t bytes);
    void* data() const { return bytes_.data(); }
    std::size_t size() const { return bytes_.capacity(); }

private:
    DeviceBuffer<unsigned char> bytes_;
};

std::size_t bytes_for(std::uint32_t max_elements);  // enough for each operation below

Status inclusive_scan(DeviceSpan<const std::uint32_t> in, std::uint32_t* out, const Workspace&,
                      cudaStream_t) noexcept;
Status exclusive_scan(DeviceSpan<const std::uint32_t> in, std::uint32_t* out, const Workspace&,
                      cudaStream_t) noexcept;
Status reduce_sum(DeviceSpan<const std::uint32_t> in, std::uint32_t* result, const Workspace&,
                  cudaStream_t) noexcept;
Status compact(DeviceSpan<const std::uint32_t> in, const std::uint8_t* flags, std::uint32_t* out,
               std::uint32_t* count, const Workspace&, cudaStream_t) noexcept;
template <class Key>
Status radix_sort(SortKeys<Key>& data, std::uint32_t key_bits, const Workspace&,
                  cudaStream_t) noexcept;
template <class Key>
Status radix_sort(SortPairs<Key>& data, std::uint32_t key_bits, const Workspace&,
                  cudaStream_t) noexcept;

// The native filter with the CUB sort and the CUB scan in place of the native ones.
class VoxelFilter {
public:
    explicit VoxelFilter(const VoxelLimits& limits);
    Status run(DeviceSpan<const Point4> points, const VoxelConfig& config, cudaStream_t stream,
               VoxelStats& stats) noexcept;
    DeviceSpan<const Point4> centroids() const { return centroids_.first(voxels_); }
    DeviceSpan<const std::uint32_t> counts() const { return counts_.first(voxels_); }
    DeviceSpan<const std::uint64_t> keys() const { return voxel_keys_.first(voxels_); }

private:
    VoxelLimits limits_;
    std::uint32_t voxels_ = 0;
    DeviceBuffer<std::uint64_t> point_keys_, spare_keys_;
    DeviceBuffer<std::uint32_t> order_, spare_order_, voxel_numbers_;
    DeviceBuffer<std::int64_t> offset_sums_;
    DeviceBuffer<Point4> centroids_;
    DeviceBuffer<std::uint32_t> counts_;
    DeviceBuffer<std::uint64_t> voxel_keys_;
    DeviceBuffer<VoxelStats> device_stats_;
    PinnedBuffer<VoxelStats> host_stats_;
    Workspace workspace_;
};

}  // namespace voxelrake::cub_reference
