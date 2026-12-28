#pragma once
// Odometry: the pose of the sensor for each scan, from the scans only.
//
// 1. Deskew: the sensor moves while it turns. The points go to the reference time of the scan, with
//    the motion between the last two scans.
// 2. Voxel filter, normals, and alignment to the map. The first guess is constant velocity.
// 3. The scan goes into the map, and the map forgets what is far away.
//
// The motion is not known during the first scan, so that scan is distorted. When the second scan
// gives the motion, the odometry deskews the second scan again and starts a new map with it.
//
// The map frame is the sensor frame of the first scan.
#include "voxelrake/registration.hpp"
#include "voxelrake/voxel_stats.hpp"

namespace voxelrake {

struct OdometryConfig {
    double point_time = 0.1;   // seconds: the largest |time| of a point relative to its scan
    float min_range = 2.5F;    // metres: nearer points are on the vehicle
    float max_range = 120.0F;  // metres, at most kMaxRegistrationRange
    VoxelConfig voxel{0.5F, 11};
    NormalConfig normals{};
    MapConfig map{};
    RegistrationConfig registration{};
    double map_range = 150.0;  // metres around the sensor
};

struct OdometryResult {
    Pose map_from_sensor;
    // False: the alignment did not converge. The pose is then the prediction, and the scan is not
    // in the map. Always true for the first scan.
    bool tracked = false;
    RegistrationResult registration;
    VoxelStats voxels;
    std::uint32_t map_voxels = 0;
};

bool is_valid(const OdometryConfig& config);

}  // namespace voxelrake
