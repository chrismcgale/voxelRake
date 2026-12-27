#pragma once
// Result type of the functions that run in the frame loop. Constructors throw; frame functions do
// not.
#include <cstdint>

namespace voxelrake {

enum class StatusCode : std::uint8_t {
    kOk,
    kInvalidArgument,  // a null pointer, a leaf size of zero, a bad bit count
    kCapacity,         // a buffer is too small; `required` gives the necessary element count
    kDevice,           // a CUDA call failed; `device_error` holds the cudaError_t value
};

struct [[nodiscard]] Status {
    StatusCode code = StatusCode::kOk;
    int device_error = 0;
    std::uint64_t required = 0;

    constexpr bool ok() const { return code == StatusCode::kOk; }

    static constexpr Status success() { return {}; }
    static constexpr Status invalid_argument() { return {StatusCode::kInvalidArgument, 0, 0}; }
    static constexpr Status capacity(std::uint64_t required) {
        return {StatusCode::kCapacity, 0, required};
    }
    static constexpr Status device(int error) { return {StatusCode::kDevice, error, 0}; }
};

const char* to_string(StatusCode code);

}  // namespace voxelrake
