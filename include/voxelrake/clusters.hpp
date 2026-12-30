#pragma once
// Euclidean clusters: two points are in the same cluster if a chain of points joins them, and each
// step of the chain is not longer than `radius`.
//
// The numbers do not depend on the threads: cluster 0 contains the smallest input index of all
// clusters, and so on. The CPU reference in cpu_clusters.hpp gives the same labels.
#include <cstdint>

#include "voxelrake/status.hpp"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake {

inline constexpr std::uint32_t kNoCluster = ~std::uint32_t{0};
inline constexpr std::uint32_t kMaxGridAxisBits = 13;

struct ClusterConfig {
    float radius = 0.5F;            // metres
    std::uint32_t min_points = 10;  // smaller clusters get the label kNoCluster
    // The grid range is +-2^(axis_bits - 1) * radius on each axis. A point out of the range, or
    // with NaN or infinity, gets the label kNoCluster and joins no other points.
    std::uint32_t axis_bits = 10;  // 1 to kMaxGridAxisBits
};

struct ClusterStats {
    std::uint32_t clusters;  // with min_points or more
    std::uint32_t rejected;  // points without a grid cell
    std::uint64_t pairs;     // pairs of points within the radius
};

bool is_valid(const ClusterConfig& config);

}  // namespace voxelrake
