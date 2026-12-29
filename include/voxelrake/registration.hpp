#pragma once
// Alignment of a point cloud to a voxel map of Gaussian distributions.
//
// Method: voxelized GICP. Koide et al., "Voxelized GICP for Fast and Accurate 3D Point Cloud
// Registration", ICRA 2021; Segal et al., "Generalized-ICP", RSS 2009.
//
// 1. Each point gets a normal from its neighbours. Its covariance is flat: variance kFlat along the
//    normal and 1 in the plane, in units that have no metric meaning. A point with no clear normal
//    gets the identity.
// 2. Each voxel of the map has the mean position and the mean covariance of its points.
// 3. Gauss-Newton moves the cloud. The weight of a point decreases when its error is large
//    (Geman-McClure kernel), so moving objects have a small effect.
//
// All sums are integers, so the result has the same bits for each run and on the CPU and the GPU.
#include <cstdint>

#include "voxelrake/pose.hpp"
#include "voxelrake/status.hpp"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake {

inline constexpr float kFlat = 1e-3F;                // variance along the normal
inline constexpr float kMaxRegistrationRange = 250;  // metres from the sensor; more is not used

struct NormalConfig {
    float radius = 1.0F;               // of the neighbours, metres, at most kMaxNormalRadius
    std::uint32_t min_neighbours = 6;  // with the point itself
    float min_spread = 0.05F;          // a line has no clear normal: the second eigenvalue must be
                                       // larger than min_spread times the largest eigenvalue
    std::uint32_t axis_bits = 10;
};
inline constexpr float kMaxNormalRadius = 16.0F;

struct MapConfig {
    float leaf = 1.0F;  // edge of a voxel, metres
    std::uint32_t axis_bits = kMaxAxisBits;
};

struct RegistrationConfig {
    std::uint32_t max_iterations = 30;
    // A point in an empty voxel takes the nearest of 3 adjacent voxels that has points.
    bool use_adjacent = true;
    double kernel = 10.0;                 // error with a weight of 1 / 4, in squared deviations
    double rotation_tolerance = 1e-4;     // radians: a smaller step ends the iterations
    double translation_tolerance = 1e-3;  // metres
    std::uint32_t min_matches = 100;
};

struct RegistrationResult {
    Pose map_from_sensor;
    std::uint32_t iterations = 0;
    std::uint32_t matches = 0;  // points with a voxel, in the last iteration
    // Mean cost of the points in the last iteration, 0 to 1. A point with no voxel or with a very
    // large error counts as 1.
    double misfit = 1.0;
    bool converged = false;  // false: too few matches, no unique solution, or no small step
};

// Sums over the points of one voxel, as fixed-point numbers: the count, the offset in the voxel,
// and the covariances of the points.
struct GaussianSums {
    std::int64_t n, x, y, z, xx, xy, xz, yy, yz, zz;
};

bool is_valid(const NormalConfig& config);
bool is_valid(const MapConfig& config);
bool is_valid(const RegistrationConfig& config);

}  // namespace voxelrake
