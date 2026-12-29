#pragma once
// Ground of one scan, and removal of the points near it.
//
// The first model is one plane for the full scan. A street that bends up or down is not a plane, so
// the height error increases with the range. GroundPatches corrects this.
//
// Method for the plane:
// 1. A fixed sequence of random point triples gives `hypotheses` planes (RANSAC: Fischler and
//    Bolles, 1981). Each plane gets a score on an even subset of the points: the points within
//    `tolerance` minus the points below the plane. Real surfaces are seldom below the ground, so
//    this score rejects a plane through roofs, hedges or a raised footpath. It fails if such a
//    surface has more than 2 times the points of the ground below it.
// 2. The best plane is refined by least squares on its points, with integer sums.
// Method for the patches (the idea of zones is from Patchwork: Lim, Oh and Myung, 2021; the steps
// here are different):
// 1. The area is divided into rings and sectors. Each patch gets a histogram of the heights above
//    the plane.
// 2. From the inner ring to the outer ring, each patch takes the lowest layer with many points,
// near
//    the height of the patch before it. A patch with few points continues that patch.
// 3. Least squares gives a small plane for each patch, with integer sums, for all patches together.
// Two patches can have a step at their border.
//
// The result depends only on the points, their order and the config. The CPU reference in
// cpu_ground.hpp gives the same bits.
#include <cstdint>

#include "voxelrake/status.hpp"
#include "voxelrake/voxel_key.hpp"

namespace voxelrake {

struct GroundConfig {
    float tolerance = 0.15F;         // half thickness of the ground layer, metres
    float max_range = 40.0F;         // the fit uses points within this horizontal range, metres
    float min_normal_z = 0.94F;      // limit of the tilt: 0.94 is approximately 20 degrees
    std::uint32_t hypotheses = 512;  // at most kMaxHypotheses
    std::uint32_t score_points = 16384;
    std::uint32_t refinements = 3;  // least-squares passes, at most 16
    std::uint32_t seed = 1;
};

inline constexpr std::uint32_t kMaxHypotheses = 4096;
inline constexpr float kMaxGroundRange = 500.0F;  // keeps the integer sums below 2^63

// Points p with nx * x + ny * y + nz * z + d = 0. The normal has length 1 and points up, so the
// expression is the height above the ground.
struct GroundPlane {
    float nx = 0, ny = 0, nz = 0, d = 0;
    std::uint32_t inliers = 0;  // points within the tolerance; 0: no plane was found
};

inline constexpr std::uint32_t kGroundRings = 7;
inline constexpr std::uint32_t kGroundSectors = 16;
inline constexpr std::uint32_t kGroundPatches = kGroundRings * kGroundSectors;
inline constexpr float kGroundRingWidth = 15.0F;  // metres; the last ring has no outer limit

// Corrections of the plane. In patch k, the ground is a[k] * x + b[k] * y + c[k] above the plane.
// All values are 0 by default: then the ground is the plane.
struct GroundPatches {
    float a[kGroundPatches]{};
    float b[kGroundPatches]{};
    float c[kGroundPatches]{};
};

bool is_valid(const GroundConfig& config);

}  // namespace voxelrake
