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
// If the alignment is not good, a second search uses large voxels and the last good scan. If that
// also fails, the scan is lost, and after max_lost scans the odometry starts a new map.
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
    float coarse_leaf = 4.0F;    // metres, for the search after a loss
    double max_misfit = 0.4;     // see RegistrationResult; more: the pose is wrong
    std::uint32_t max_lost = 3;  // after this number of lost scans, start a new map
    double map_range = 150.0;    // metres around the sensor
};

struct OdometryResult {
    Pose map_from_sensor;
    // False: the alignment did not converge. The pose is then the prediction, and the scan is not
    // in the map. Always true for the first scan.
    bool tracked = false;
    bool coarse = false;  // the pose came from the search with large voxels
    // The map was lost. The scan is at the prediction in a new map, so the path before and after it
    // can have a step, also in the next scans.
    bool restarted = false;
    RegistrationResult registration;
    VoxelStats voxels;
    std::uint32_t map_voxels = 0;
};

bool is_valid(const OdometryConfig& config);

}  // namespace voxelrake
