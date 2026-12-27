#include "voxelrake/status.hpp"

namespace voxelrake {

const char* to_string(StatusCode code) {
    switch (code) {
        case StatusCode::kOk: return "ok";
        case StatusCode::kInvalidArgument: return "invalid argument";
        case StatusCode::kCapacity: return "capacity";
        case StatusCode::kDevice: return "device error";
    }
    return "unknown";
}

}  // namespace voxelrake
