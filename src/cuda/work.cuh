#pragma once
// Puts kernels, fills and copies on a stream and keeps the first error of these calls.
//
// cudaLaunchKernelEx returns the error of its own launch. The usual <<<...>>> launch only sets the
// last error of the thread, which can come from an earlier call of the user, and a read with
// cudaGetLastError also clears it. The library must do neither.
#include <cuda_runtime.h>

#include <utility>

#include "kernel_util.cuh"

namespace voxelrake::detail {

class Work {
public:
    explicit Work(cudaStream_t stream) : stream_(stream) {}

    // After an error, the next calls do nothing.
    template <class... Parameters, class... Arguments>
    void launch(std::uint32_t blocks, void (*kernel)(Parameters...), Arguments&&... arguments) {
        if (error_ != cudaSuccess || blocks == 0) {
            return;
        }
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(blocks);
        config.blockDim = dim3(kThreads);
        config.stream = stream_;
        error_ = cudaLaunchKernelEx(&config, kernel, std::forward<Arguments>(arguments)...);
    }
    template <class T>
    void fill_bytes(T* device, int byte, std::size_t count) {
        if (error_ == cudaSuccess && count != 0) {
            error_ = cudaMemsetAsync(device, byte, count * sizeof(T), stream_);
        }
    }
    // Copies one value to the device. `pinned` must not change before the stream reads it.
    template <class T>
    void upload(T* device, T* pinned, const T& value) {
        if (error_ == cudaSuccess) {
            *pinned = value;
            error_ = cudaMemcpyAsync(device, pinned, sizeof(T), cudaMemcpyHostToDevice, stream_);
        }
    }
    template <class T>
    void copy(T* to, const T* from, std::size_t count) {  // both on the device
        if (error_ == cudaSuccess && count != 0) {
            error_ =
                cudaMemcpyAsync(to, from, count * sizeof(T), cudaMemcpyDeviceToDevice, stream_);
        }
    }
    // Copies to host memory and waits for the stream.
    template <class T>
    void download(T* host, const T* device, std::size_t count) {
        if (error_ == cudaSuccess && count != 0) {
            error_ =
                cudaMemcpyAsync(host, device, count * sizeof(T), cudaMemcpyDeviceToHost, stream_);
        }
        if (error_ == cudaSuccess) {
            error_ = cudaStreamSynchronize(stream_);
        }
    }
    bool ok() const { return error_ == cudaSuccess; }
    Status status() const { return ok() ? Status::success() : Status::device(error_); }

private:
    cudaStream_t stream_;
    cudaError_t error_ = cudaSuccess;
};

}  // namespace voxelrake::detail
