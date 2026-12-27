#include "scan_kernel.cuh"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake {
namespace detail {
namespace {

struct ReadArray {
    const std::uint32_t* data;
    __device__ std::uint32_t operator()(std::uint32_t i) const { return data[i]; }
};

template <class T>
__global__ void compact_kernel(const T* in, const std::uint8_t* flags, T* out, std::uint32_t* count,
                               std::uint32_t n, std::uint64_t* states) {
    __shared__ std::uint32_t warp_totals[kWarps];
    __shared__ std::uint32_t shared_tile;
    __shared__ std::uint32_t shared_before;
    const std::uint32_t t = threadIdx.x;
    if (t == 0) {
        shared_tile = take_tile(states);
    }
    __syncthreads();
    const std::uint32_t tile = shared_tile;
    const std::uint32_t first = tile * kScanTile + t * kScanItems;

    std::uint32_t selected = 0;  // bit k: keep item k of this thread
    for (std::uint32_t k = 0; k < kScanItems; ++k) {
        if (first + k < n && flags[first + k] != 0) {
            selected |= 1U << k;
        }
    }
    const auto kept = static_cast<std::uint32_t>(__popc(selected));
    const BlockSum<std::uint32_t> sum = block_exclusive_sum(kept, warp_totals);
    if (t == 0) {
        shared_before = scan_look_back(states + 1, tile, sum.total);
        if (tile == gridDim.x - 1) {
            *count = shared_before + sum.total;
        }
    }
    __syncthreads();
    std::uint32_t position = shared_before + sum.before;
    for (std::uint32_t k = 0; k < kScanItems; ++k) {
        if ((selected >> k & 1U) != 0) {
            out[position++] = in[first + k];
        }
    }
}

template <bool kInclusive>
Status scan(DeviceSpan<const std::uint32_t> in, DeviceSpan<std::uint32_t> out,
            const ScanWorkspace& workspace, cudaStream_t stream) {
    if (out.size < in.size) {
        return Status::capacity(in.size);
    }
    if (in.size != 0 && (in.data == nullptr || out.data == nullptr)) {
        return Status::invalid_argument();
    }
    return launch_scan<kInclusive>(ReadArray{in.data}, out.data, in.size, workspace, stream);
}

std::uint32_t checked_elements(std::uint32_t max_elements) {
    if (max_elements > kMaxElements) {
        throw std::invalid_argument("a workspace holds at most 2^30 - 1 elements");
    }
    return max_elements;
}

}  // namespace
}  // namespace detail

ScanWorkspace::ScanWorkspace(std::uint32_t max_elements)
    : max_elements_(detail::checked_elements(max_elements)),
      states_(detail::blocks_for(max_elements, detail::kScanTile) + 1) {}

Status exclusive_scan(DeviceSpan<const std::uint32_t> in, DeviceSpan<std::uint32_t> out,
                      const ScanWorkspace& workspace, cudaStream_t stream) noexcept {
    return detail::scan<false>(in, out, workspace, stream);
}

Status inclusive_scan(DeviceSpan<const std::uint32_t> in, DeviceSpan<std::uint32_t> out,
                      const ScanWorkspace& workspace, cudaStream_t stream) noexcept {
    return detail::scan<true>(in, out, workspace, stream);
}

template <class T>
Status compact(DeviceSpan<const T> in, const std::uint8_t* flags, DeviceSpan<T> out,
               std::uint32_t* device_count, const ScanWorkspace& workspace,
               cudaStream_t stream) noexcept {
    const std::uint32_t n = in.size;
    if (n > workspace.max_elements() || out.size < n) {
        return Status::capacity(n);
    }
    if (device_count == nullptr ||
        (n != 0 && (in.data == nullptr || flags == nullptr || out.data == nullptr))) {
        return Status::invalid_argument();
    }
    if (n == 0) {
        const cudaError_t error = cudaMemsetAsync(device_count, 0, sizeof(*device_count), stream);
        return error == cudaSuccess ? Status::success() : Status::device(error);
    }
    const std::uint32_t tiles = detail::blocks_for(n, detail::kScanTile);
    if (const cudaError_t error = detail::clear_scan_states(workspace, tiles, stream);
        error != cudaSuccess) {
        return Status::device(error);
    }
    detail::compact_kernel<<<tiles, detail::kThreads, 0, stream>>>(in.data, flags, out.data,
                                                                  device_count, n,
                                                                  workspace.states());
    return detail::launch_status();
}

template Status compact(DeviceSpan<const std::uint32_t>, const std::uint8_t*,
                        DeviceSpan<std::uint32_t>, std::uint32_t*, const ScanWorkspace&,
                        cudaStream_t) noexcept;
template Status compact(DeviceSpan<const Point4>, const std::uint8_t*, DeviceSpan<Point4>,
                        std::uint32_t*, const ScanWorkspace&, cudaStream_t) noexcept;

}  // namespace voxelrake
