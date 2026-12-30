#pragma once
// Aligner of the mapper that uses the device. It gives the same bits as cpu::align_clouds.
#include <memory>

#include "voxelrake/mapper.hpp"

namespace voxelrake {

struct DeviceAlignerLimits {
    std::uint32_t max_points = 200'000;      // of one cloud
    std::uint32_t max_map_voxels = 400'000;  // of all target clouds together
};

// Allocates its buffers once. The copies of the result share them and must not run at the same
// time.
Aligner make_device_aligner(const DeviceAlignerLimits& limits = {});

}  // namespace voxelrake
