#include "voxelrake/buffer.hpp"

#include <atomic>

namespace voxelrake::detail {
namespace {
std::atomic<std::uint64_t> allocations{0};
}  // namespace

std::uint64_t allocation_count() { return allocations.load(); }

void* allocate_device(std::size_t bytes) {
    void* p = nullptr;
    require_cuda(cudaMalloc(&p, bytes), "allocate device memory");
    ++allocations;
    return p;
}

void* allocate_pinned(std::size_t bytes) {
    void* p = nullptr;
    require_cuda(cudaMallocHost(&p, bytes), "allocate pinned memory");
    ++allocations;
    return p;
}

}  // namespace voxelrake::detail
