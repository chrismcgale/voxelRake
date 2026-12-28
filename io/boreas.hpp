#pragma once
// Reader for one Boreas LiDAR scan: little-endian float32 records [x, y, z, intensity, laser,
// time]. Format: https://github.com/utiasASRL/pyboreas/blob/master/DATA_REFERENCE.md The file is
// untrusted input. The reader checks its size before it allocates memory.
#include <cstdint>
#include <filesystem>
#include <vector>

#include "voxelrake/voxel_key.hpp"

namespace voxelrake::io {

struct BoreasScan {
    std::vector<Point4> points;    // metres in the LiDAR frame; w = intensity
    std::vector<float> times;      // seconds from the time in the file name
    std::uint32_t suspicious = 0;  // points that are not finite or farther than kMaxPlausibleRange
};

inline constexpr float kMaxPlausibleRange = 1000.0F;  // metres; the sensor range is 300 m

// Throws std::runtime_error if the file is absent, larger than max_points records, or has a size
// that is not a multiple of one record. Suspicious points stay in the scan, and the voxel filter
// rejects those that are not finite or are out of its range.
BoreasScan read_boreas_scan(const std::filesystem::path& path, std::uint32_t max_points);

}  // namespace voxelrake::io
