#pragma once
// Reference ground fit on one CPU thread. It gives the same bits as the device.
#include <span>
#include <vector>

#include "voxelrake/ground.hpp"

namespace voxelrake::cpu {

// `plane.inliers` is 0 if no plane has the necessary tilt. This is not an error.
Status fit_ground(std::span<const Point4> points, const GroundConfig& config, GroundPlane& plane);

// Keeps the points with min_height < height < max_height above the plane, in the input order.
void select_heights(std::span<const Point4> points, const GroundPlane& plane, float min_height,
                    float max_height, std::vector<Point4>& out);

}  // namespace voxelrake::cpu
