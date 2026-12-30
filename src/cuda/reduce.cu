// Tree reduction. Each block reduces one tile of 4096 values to one partial result. The kernel runs
// again on the partial results until one value is left. The tree has a fixed shape for a given n.
#include <limits>

#include "voxelrake/primitives.hpp"
#include "work.cuh"

namespace voxelrake {
namespace detail {
namespace {

constexpr std::uint32_t kReduceTile = kThreads * 16;

template <class T>
struct Sum {
    using Value = T;
    static constexpr T kIdentity = 0;
    __device__ static T combine(T a, T b) { return a + b; }
};
struct Minimum {
    using Value = float;
    static constexpr float kIdentity = std::numeric_limits<float>::infinity();
    __device__ static float combine(float a, float b) { return fminf(a, b); }  // skips NaN
};
struct Maximum {
    using Value = float;
    static constexpr float kIdentity = -std::numeric_limits<float>::infinity();
    __device__ static float combine(float a, float b) { return fmaxf(a, b); }
};

template <class Op, class T = typename Op::Value>
__global__ void reduce_kernel(const T* in, std::uint32_t n, T* out) {
    __shared__ T warp_results[kWarps];
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t base = blockIdx.x * kReduceTile;
    T result = Op::kIdentity;
    for (std::uint32_t k = t; k < kReduceTile; k += kThreads) {
        if (base + k < n) {
            result = Op::combine(result, in[base + k]);
        }
    }
    for (std::uint32_t distance = kWarpSize / 2; distance > 0; distance /= 2) {
        result = Op::combine(result, __shfl_xor_sync(0xffffffffU, result, distance));
    }
    if (t % kWarpSize == 0) {
        warp_results[t / kWarpSize] = result;
    }
    __syncthreads();
    if (t == 0) {
        for (std::uint32_t w = 1; w < kWarps; ++w) {
            result = Op::combine(result, warp_results[w]);
        }
        out[blockIdx.x] = result;
    }
}

std::uint32_t partial_count(std::uint32_t max_elements) {
    std::uint32_t total = 0;
    for (std::uint32_t n = blocks_for(max_elements, kReduceTile); n > 1;
         n = blocks_for(n, kReduceTile)) {
        total += n;
    }
    return total;
}

template <class Op, class T = typename Op::Value>
Status reduce(DeviceSpan<const T> in, T* result, const ReduceWorkspace& workspace,
              cudaStream_t stream) {
    if (in.size > workspace.max_elements()) {
        return Status::capacity(in.size);
    }
    if (result == nullptr || (in.size != 0 && in.data == nullptr)) {
        return Status::invalid_argument();
    }
    const T* level_in = in.data;
    auto* level_out = reinterpret_cast<T*>(workspace.partials());
    std::uint32_t n = in.size;
    Work work(stream);
    for (;;) {
        const std::uint32_t blocks = std::max(blocks_for(n, kReduceTile), 1U);
        T* const out = blocks == 1 ? result : level_out;
        work.launch(blocks, reduce_kernel<Op>, level_in, n, out);
        if (blocks == 1) {
            return work.status();
        }
        level_in = level_out;
        level_out += blocks;
        n = blocks;
    }
}

}  // namespace
}  // namespace detail

ReduceWorkspace::ReduceWorkspace(std::uint32_t max_elements)
    : max_elements_(max_elements), partials_(detail::partial_count(max_elements)) {
    if (max_elements > kMaxElements) {
        throw std::invalid_argument("a workspace holds at most 2^30 - 1 elements");
    }
}

template <class T>
Status reduce_sum(DeviceSpan<const T> in, T* device_result, const ReduceWorkspace& workspace,
                  cudaStream_t stream) noexcept {
    return detail::reduce<detail::Sum<T>>(in, device_result, workspace, stream);
}
template Status reduce_sum(DeviceSpan<const std::uint32_t>, std::uint32_t*, const ReduceWorkspace&,
                           cudaStream_t) noexcept;
template Status reduce_sum(DeviceSpan<const std::uint64_t>, std::uint64_t*, const ReduceWorkspace&,
                           cudaStream_t) noexcept;

Status reduce_min(DeviceSpan<const float> in, float* device_result,
                  const ReduceWorkspace& workspace, cudaStream_t stream) noexcept {
    return detail::reduce<detail::Minimum>(in, device_result, workspace, stream);
}
Status reduce_max(DeviceSpan<const float> in, float* device_result,
                  const ReduceWorkspace& workspace, cudaStream_t stream) noexcept {
    return detail::reduce<detail::Maximum>(in, device_result, workspace, stream);
}

}  // namespace voxelrake
