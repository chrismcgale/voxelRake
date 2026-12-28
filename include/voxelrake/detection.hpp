#pragma once
// Settings and counts of the object detector. The stages are: voxel filter, ground plane, height
// selection, clusters, boxes.
#include "voxelrake/boxes.hpp"
#include "voxelrake/clusters.hpp"
#include "voxelrake/ground.hpp"
#include "voxelrake/voxel_stats.hpp"

namespace voxelrake {

struct DetectorConfig {
    VoxelConfig voxel{0.1F, 13};
    GroundConfig ground{};
    float min_height = 0.3F;  // metres above the plane; lower points belong to the ground
    float max_height = 1e6F;  // higher points are not used
    ClusterConfig clusters{};
    BoxConfig boxes{};
};

struct DetectionStats {
    VoxelStats voxels{};
    GroundPlane ground;               // inliers = 0: no plane was found, and there are no objects
    std::uint32_t object_points = 0;  // voxels in the height interval
    ClusterStats clusters{};
};

}  // namespace voxelrake
