#include "voxelrake/cpu_object_detector.hpp"

#include "voxelrake/cpu_boxes.hpp"
#include "voxelrake/cpu_ground.hpp"

namespace voxelrake::cpu {

Status ObjectDetector::run(std::span<const Point4> scan, const DetectorConfig& config,
                           DetectionStats& stats) {
    stats = {};
    points_.clear();
    clusters_ = {};
    boxes_.clear();
    Status status = filter_.run(scan, config.voxel, cloud_);
    stats.voxels = {static_cast<std::uint32_t>(cloud_.keys.size()), cloud_.non_finite,
                    cloud_.out_of_range};
    if (status.ok()) {
        status = fit_ground(cloud_.centroids, config.ground, stats.ground);
    }
    if (status.ok() && config.ground_patches) {
        status = fit_patches(cloud_.centroids, stats.ground, config.ground, stats.patches);
    }
    if (!status.ok()) {
        return status;
    }
    if (stats.ground.inliers != 0) {
        select_heights(cloud_.centroids, stats.ground, stats.patches, config.min_height,
                       config.max_height, points_);
    }
    stats.object_points = static_cast<std::uint32_t>(points_.size());
    status = finder_.run(points_, config.clusters, clusters_);
    stats.clusters = clusters_.stats;
    return status.ok() ? fit_boxes(points_, clusters_.labels, clusters_.stats.clusters,
                                   config.boxes, boxes_)
                       : status;
}

}  // namespace voxelrake::cpu
