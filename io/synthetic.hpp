#pragma once
// A synthetic 128-beam scan of a street: ground, two walls, cars and poles, with range noise.
// It lets the tests and the demo run without a dataset. It is not a sensor model.
#include <cstdint>
#include <vector>

#include "voxelrake/voxel_key.hpp"

namespace voxelrake::io {

struct SyntheticScanConfig {
    std::uint32_t beams = 128;
    std::uint32_t azimuth_steps = 1800;  // 0.2 degrees, as in the Boreas sensor
    float max_range = 200.0F;            // metres
    float range_noise = 0.02F;           // standard deviation, metres
    std::uint64_t seed = 1;
};

// The same config gives the same points on each run of one build.
std::vector<Point4> make_synthetic_scan(const SyntheticScanConfig& config);

}  // namespace voxelrake::io
