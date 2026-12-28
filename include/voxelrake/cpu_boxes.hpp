#pragma once
// Reference boxes on one CPU thread.
#include <span>
#include <vector>

#include "voxelrake/boxes.hpp"

namespace voxelrake::cpu {

// labels: one for each point. Points with a label >= clusters, and points with a coordinate that is
// not finite or larger than kMaxBoxPosition, are not used. A cluster without points gets a box of
// zeros.
Status fit_boxes(std::span<const Point4> points, std::span<const std::uint32_t> labels,
                 std::uint32_t clusters, const BoxConfig& config, std::vector<ObjectBox>& boxes);

}  // namespace voxelrake::cpu
