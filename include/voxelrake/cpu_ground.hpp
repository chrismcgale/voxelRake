#pragma once
// Reference ground fit on one CPU thread. It gives the same bits as the device.
#include <span>
#include <vector>

#include "voxelrake/ground.hpp"

namespace voxelrake::cpu {

// `plane.inliers` is 0 if no plane has the necessary tilt. This is not an error.
Status fit_ground(std::span<const Point4> points, const GroundConfig& config, GroundPlane& plane);

// Corrects the plane in each patch. If the plane has no inliers, all corrections are 0.
Status fit_patches(std::span<const Point4> points, const GroundPlane& plane,
                   const GroundConfig& config, GroundPatches& patches);

// Keeps the points with min_height < height < max_height above the ground, in the input order.
void select_heights(std::span<const Point4> points, const GroundPlane& plane,
                    const GroundPatches& patches, float min_height, float max_height,
                    std::vector<Point4>& out);

}  // namespace voxelrake::cpu
