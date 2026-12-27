#pragma once
#include <catch2/catch_test_macros.hpp>
#include <vector>

#include "voxelrake/buffer.hpp"

template <class T>
voxelrake::DeviceBuffer<T> to_device(const std::vector<T>& host) {
    voxelrake::DeviceBuffer<T> device(static_cast<std::uint32_t>(host.size()));
    if (!host.empty()) {
        REQUIRE(cudaMemcpy(device.data(), host.data(), host.size() * sizeof(T),
                           cudaMemcpyHostToDevice) == cudaSuccess);
    }
    return device;
}

template <class T>
std::vector<T> to_host(const T* device, std::size_t count) {
    std::vector<T> host(count);
    if (count != 0) {
        REQUIRE(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost) ==
                cudaSuccess);
    }
    return host;
}
template <class T>
std::vector<std::remove_const_t<T>> to_host(voxelrake::DeviceSpan<T> span) {
    return to_host(const_cast<const std::remove_const_t<T>*>(span.data), span.size);
}
