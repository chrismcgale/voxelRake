#pragma once
// Reference detector on one CPU thread. It gives the same bits as the device.
#include <span>
#include <vector>

#include "voxelrake/cpu_clusters.hpp"
#include "voxelrake/cpu_voxel_filter.hpp"
#include "voxelrake/detection.hpp"

namespace voxelrake::cpu {

// Keeps the memory between frames.
class ObjectDetector {
public:
    Status run(std::span<const Point4> scan, const DetectorConfig& config, DetectionStats& stats);

    std::span<const Point4> object_points() const { return points_; }
    std::span<const std::uint32_t> labels() const { return clusters_.labels; }
    std::span<const ObjectBox> boxes() const { return boxes_; }

private:
    VoxelFilter filter_;
    VoxelCloud cloud_;
    std::vector<Point4> points_;
    ClusterFinder finder_;
    Clusters clusters_;
    std::vector<ObjectBox> boxes_;
};

}  // namespace voxelrake::cpu
