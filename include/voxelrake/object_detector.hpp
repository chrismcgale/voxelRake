#pragma once
// From one scan to object boxes, on the device.
#include "voxelrake/box_finder.hpp"
#include "voxelrake/cluster_finder.hpp"
#include "voxelrake/detection.hpp"
#include "voxelrake/ground_finder.hpp"
#include "voxelrake/voxel_filter.hpp"

namespace voxelrake {

struct DetectorLimits {
    std::uint32_t max_points;
    std::uint32_t max_voxels;
    std::uint32_t max_pairs;
    std::uint32_t max_clusters;
};

class ObjectDetector {
public:
    explicit ObjectDetector(const DetectorLimits& limits);

    // Runs all stages and waits for the boxes. It does not allocate. If a stage has too little
    // capacity, the status has the number that this stage needs, and stats is complete up to it.
    Status run(DeviceSpan<const Point4> scan, const DetectorConfig& config, cudaStream_t stream,
               DetectionStats& stats) noexcept;

    // Output of the last run, valid until the next run.
    std::span<const ObjectBox> boxes() const { return boxes_.boxes(); }  // host memory
    DeviceSpan<const Point4> object_points() const { return ground_.selected(); }
    DeviceSpan<const std::uint32_t> labels() const { return clusters_.labels(); }

private:
    VoxelFilter filter_;
    GroundFinder ground_;
    ClusterFinder clusters_;
    BoxFinder boxes_;
};

}  // namespace voxelrake
