#include "cub_reference.hpp"

#include <cub/cub.cuh>
#include <cuda/iterator>

#include "../cuda/voxel_stages.cuh"

namespace voxelrake::cub_reference {
namespace {

Status to_status(cudaError_t error) {
    return error == cudaSuccess ? Status::success() : Status::device(error);
}

// CUB writes the needed size to `bytes` when the pointer is null.
template <class Call>
std::size_t query(Call call) {
    std::size_t bytes = 0;
    voxelrake::detail::require_cuda(call(nullptr, bytes), "query the CUB workspace");
    return bytes;
}

template <class Key>
cudaError_t sort_pairs(void* temporary, std::size_t& bytes, cub::DoubleBuffer<Key>& keys,
                       cub::DoubleBuffer<std::uint32_t>& values, std::uint32_t n,
                       std::uint32_t key_bits, cudaStream_t stream) {
    return cub::DeviceRadixSort::SortPairs(temporary, bytes, keys, values, n, 0,
                                           static_cast<int>(key_bits), stream);
}

}  // namespace

Workspace::Workspace(std::size_t bytes) : bytes_(static_cast<std::uint32_t>(bytes)) {
    if (bytes > UINT32_MAX) {
        throw std::invalid_argument("the CUB workspace is too large");
    }
}

std::size_t bytes_for(std::uint32_t n) {
    std::uint32_t* const p32 = nullptr;
    std::uint64_t* const p64 = nullptr;
    std::uint8_t* const p8 = nullptr;
    const std::size_t sizes[] = {
        query([&](void* t, std::size_t& b) {
            return cub::DeviceScan::InclusiveSum(t, b, p32, p32, n);
        }),
        query([&](void* t, std::size_t& b) {
            return cub::DeviceScan::ExclusiveSum(t, b, p32, p32, n);
        }),
        query([&](void* t, std::size_t& b) { return cub::DeviceReduce::Sum(t, b, p32, p32, n); }),
        query([&](void* t, std::size_t& b) {
            return cub::DeviceSelect::Flagged(t, b, p32, p8, p32, p32, n);
        }),
        query([&](void* t, std::size_t& b) {
            cub::DoubleBuffer<std::uint64_t> keys(p64, p64);
            cub::DoubleBuffer<std::uint32_t> values(p32, p32);
            return sort_pairs(t, b, keys, values, n, 64, nullptr);
        }),
        query([&](void* t, std::size_t& b) {
            cub::DoubleBuffer<std::uint32_t> keys(p32, p32);
            cub::DoubleBuffer<std::uint32_t> values(p32, p32);
            return sort_pairs(t, b, keys, values, n, 32, nullptr);
        }),
        std::size_t{1} << 20,
    };
    return *std::max_element(std::begin(sizes), std::end(sizes));
}

Status inclusive_scan(DeviceSpan<const std::uint32_t> in, std::uint32_t* out, const Workspace& w,
                      cudaStream_t stream) noexcept {
    std::size_t bytes = w.size();
    return to_status(cub::DeviceScan::InclusiveSum(w.data(), bytes, in.data, out, in.size, stream));
}
Status exclusive_scan(DeviceSpan<const std::uint32_t> in, std::uint32_t* out, const Workspace& w,
                      cudaStream_t stream) noexcept {
    std::size_t bytes = w.size();
    return to_status(cub::DeviceScan::ExclusiveSum(w.data(), bytes, in.data, out, in.size, stream));
}
Status reduce_sum(DeviceSpan<const std::uint32_t> in, std::uint32_t* result, const Workspace& w,
                  cudaStream_t stream) noexcept {
    std::size_t bytes = w.size();
    return to_status(cub::DeviceReduce::Sum(w.data(), bytes, in.data, result, in.size, stream));
}
Status compact(DeviceSpan<const std::uint32_t> in, const std::uint8_t* flags, std::uint32_t* out,
               std::uint32_t* count, const Workspace& w, cudaStream_t stream) noexcept {
    std::size_t bytes = w.size();
    return to_status(
        cub::DeviceSelect::Flagged(w.data(), bytes, in.data, flags, out, count, in.size, stream));
}

template <class Key>
Status radix_sort(SortKeys<Key>& data, std::uint32_t key_bits, const Workspace& w,
                  cudaStream_t stream) noexcept {
    std::size_t bytes = w.size();
    cub::DoubleBuffer<Key> keys(data.keys.data, data.spare_keys.data);
    const cudaError_t error = cub::DeviceRadixSort::SortKeys(w.data(), bytes, keys, data.keys.size,
                                                             0, static_cast<int>(key_bits), stream);
    if (keys.Current() != data.keys.data) {
        std::swap(data.keys, data.spare_keys);
    }
    return to_status(error);
}
template <class Key>
Status radix_sort(SortPairs<Key>& data, std::uint32_t key_bits, const Workspace& w,
                  cudaStream_t stream) noexcept {
    std::size_t bytes = w.size();
    cub::DoubleBuffer<Key> keys(data.keys.data, data.spare_keys.data);
    cub::DoubleBuffer<std::uint32_t> values(data.values.data, data.spare_values.data);
    const cudaError_t error =
        sort_pairs(w.data(), bytes, keys, values, data.keys.size, key_bits, stream);
    if (keys.Current() != data.keys.data) {
        std::swap(data.keys, data.spare_keys);
    }
    if (values.Current() != data.values.data) {
        std::swap(data.values, data.spare_values);
    }
    return to_status(error);
}

template Status radix_sort(SortKeys<std::uint32_t>&, std::uint32_t, const Workspace&,
                           cudaStream_t) noexcept;
template Status radix_sort(SortKeys<std::uint64_t>&, std::uint32_t, const Workspace&,
                           cudaStream_t) noexcept;
template Status radix_sort(SortPairs<std::uint32_t>&, std::uint32_t, const Workspace&,
                           cudaStream_t) noexcept;
template Status radix_sort(SortPairs<std::uint64_t>&, std::uint32_t, const Workspace&,
                           cudaStream_t) noexcept;

VoxelFilter::VoxelFilter(const VoxelLimits& limits)
    : limits_(limits),
      point_keys_(limits.max_points),
      spare_keys_(limits.max_points),
      order_(limits.max_points),
      spare_order_(limits.max_points),
      voxel_numbers_(limits.max_points),
      offset_sums_(3 * limits.max_voxels),
      centroids_(limits.max_voxels),
      counts_(limits.max_voxels),
      voxel_keys_(limits.max_voxels),
      device_stats_(1),
      host_stats_(1),
      workspace_(bytes_for(limits.max_points)) {}

Status VoxelFilter::run(DeviceSpan<const Point4> points, const VoxelConfig& config,
                        cudaStream_t stream, VoxelStats& stats) noexcept {
    using namespace voxelrake::detail;
    voxels_ = 0;
    stats = {};
    const std::uint32_t n = points.size;
    if (n > limits_.max_points) {
        return Status::capacity(n);
    }
    if (n == 0) {
        return Status::success();
    }
    Status status = launch_make_keys(points, config, point_keys_.data(), order_.data(),
                                     device_stats_.data(), stream);
    if (!status.ok()) {
        return status;
    }
    SortPairs<std::uint64_t> sorted{point_keys_.first(n), spare_keys_.first(n), order_.first(n),
                                    spare_order_.first(n)};
    status = radix_sort(sorted, sort_bits(config), workspace_, stream);
    if (!status.ok()) {
        return status;
    }
    const auto heads = cuda::make_transform_iterator(cuda::make_counting_iterator(std::uint32_t{0}),
                                                     VoxelHead{sorted.keys.data});
    std::size_t bytes = workspace_.size();
    status = to_status(cub::DeviceScan::InclusiveSum(workspace_.data(), bytes, heads,
                                                     voxel_numbers_.data(), n, stream));
    if (!status.ok()) {
        return status;
    }
    const VoxelArrays out{offset_sums_.data(), centroids_.data(), counts_.data(),
                          voxel_keys_.data(), limits_.max_voxels};
    status = launch_voxel_means(points, config, sorted.keys.data, sorted.values.data,
                                voxel_numbers_.data(), out, device_stats_.data(), stream);
    if (!status.ok()) {
        return status;
    }
    status =
        finish_voxels(device_stats_.data(), host_stats_.data(), limits_.max_voxels, stream, stats);
    voxels_ = std::min(stats.voxels, limits_.max_voxels);
    return status;
}

}  // namespace voxelrake::cub_reference
