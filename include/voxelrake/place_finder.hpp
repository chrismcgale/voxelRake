#pragma once
// Finds earlier scans that look like a scan, without a position.
//
// Method: a polar grid around the sensor holds the largest height in each cell. A turn of the
// sensor moves the columns of this grid. The mean of each ring does not change with a turn, so it
// selects some earlier scans fast. The full comparison of these scans also gives the turn. Kim and
// Kim, "Scan Context: Egocentric Spatial Descriptor for Place Recognition within 3D Point Cloud
// Map", IROS 2018.
//
// The z axis of the sensor must point up, with a tilt of some degrees at most. Two different places
// can look the same: a caller must check each candidate.
#include <cstdint>
#include <span>
#include <vector>

#include "voxelrake/voxel_key.hpp"

namespace voxelrake {

struct PlaceConfig {
    std::uint32_t rings = 20;
    std::uint32_t sectors = 60;
    float range = 80.0F;              // metres
    float height_offset = 2.0F;       // metres, added to z: approximately the height of the sensor
    std::uint32_t max_compared = 25;  // full comparisons for each search
};

struct PlaceCandidate {
    std::uint32_t place;  // number of the earlier scan
    double turn;          // yaw of the new scan in the frame of the earlier scan, radians
    double distance;      // 0: equal, 1: nothing in common
};

class PlaceFinder {
public:
    explicit PlaceFinder(const PlaceConfig& config = {});  // throws std::invalid_argument

    // Adds a scan in its sensor frame. The first scan has the number 0.
    std::uint32_t add(std::span<const Point4> points);
    std::uint32_t size() const { return static_cast<std::uint32_t>(ring_keys_.size()); }

    // Compares the scan `query` with the scans that have a true value in `allowed`, one for each
    // scan, and returns at most `count` candidates. The smallest distance is first.
    std::vector<PlaceCandidate> find(std::uint32_t query, const std::vector<bool>& allowed,
                                     std::uint32_t count) const;

private:
    PlaceCandidate compare(std::uint32_t place, std::uint32_t query) const;

    PlaceConfig config_;
    // One row of `rings` values for each sector. The rows have length 1, or 0 if there is no point.
    std::vector<std::vector<float>> grids_;
    std::vector<std::vector<float>> ring_keys_;
};

}  // namespace voxelrake
