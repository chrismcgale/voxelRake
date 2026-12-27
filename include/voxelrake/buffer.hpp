#pragma once
// Owners of device memory, pinned host memory and streams. Construction is the only place where the
// library allocates. Constructors throw std::runtime_error; destructors never throw.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace voxelrake {

// A view of device memory. The host must not read through it.
template <class T>
struct DeviceSpan {
    T* data = nullptr;
    std::uint32_t size = 0;

    constexpr DeviceSpan() = default;
    constexpr DeviceSpan(T* data_in, std::uint32_t size_in) : data(data_in), size(size_in) {}
    // DeviceSpan<T> converts to DeviceSpan<const T>.
    template <class U>
        requires(std::is_same_v<const U, T>)
    constexpr DeviceSpan(const DeviceSpan<U>& other) : data(other.data), size(other.size) {}
    constexpr DeviceSpan first(std::uint32_t count) const { return {data, count}; }
};

namespace detail {

// Total number of allocations by this library. A test uses it to show that a frame allocates
// nothing.
std::uint64_t allocation_count();
void* allocate_device(std::size_t bytes);
void* allocate_pinned(std::size_t bytes);

inline void require_cuda(cudaError_t error, const char* action) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(error));
    }
}

struct DeviceMemory {
    static void* allocate(std::size_t bytes) { return allocate_device(bytes); }
    static void release(void* p) noexcept { cudaFree(p); }
};
struct PinnedMemory {
    static void* allocate(std::size_t bytes) { return allocate_pinned(bytes); }
    static void release(void* p) noexcept { cudaFreeHost(p); }
};

template <class T, class Memory>
class Buffer {
    static_assert(std::is_trivially_copyable_v<T>);

public:
    Buffer() = default;
    explicit Buffer(std::uint32_t capacity)
        : data_(capacity == 0
                    ? nullptr
                    : static_cast<T*>(Memory::allocate(std::size_t{capacity} * sizeof(T)))),
          capacity_(capacity) {}
    ~Buffer() {
        if (data_ != nullptr) {
            Memory::release(data_);
        }
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          capacity_(std::exchange(other.capacity_, 0)) {}
    Buffer& operator=(Buffer&& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(capacity_, other.capacity_);
        return *this;
    }

    T* data() const { return data_; }
    std::uint32_t capacity() const { return capacity_; }

protected:
    T* data_ = nullptr;
    std::uint32_t capacity_ = 0;
};

}  // namespace detail

template <class T>
class DeviceBuffer : public detail::Buffer<T, detail::DeviceMemory> {
public:
    using detail::Buffer<T, detail::DeviceMemory>::Buffer;
    DeviceSpan<T> span() const { return {this->data_, this->capacity_}; }
    DeviceSpan<T> first(std::uint32_t count) const { return {this->data_, count}; }
};

template <class T>
class PinnedBuffer : public detail::Buffer<T, detail::PinnedMemory> {
public:
    using detail::Buffer<T, detail::PinnedMemory>::Buffer;
    std::span<T> span() const { return {this->data_, this->capacity_}; }
    T& operator[](std::uint32_t i) const { return this->data_[i]; }
};

class Stream {
public:
    Stream() { detail::require_cuda(cudaStreamCreate(&stream_), "create a stream"); }
    ~Stream() { cudaStreamDestroy(stream_); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    cudaStream_t get() const { return stream_; }
    void wait() const { detail::require_cuda(cudaStreamSynchronize(stream_), "wait for a stream"); }

private:
    cudaStream_t stream_ = nullptr;
};

}  // namespace voxelrake
