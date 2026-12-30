#include "voxelrake/object_detector.hpp"

namespace voxelrake {

ObjectDetector::ObjectDetector(const DetectorLimits& limits)
    : filter_({limits.max_points, limits.max_voxels}),
      ground_(limits.max_voxels),
      clusters_({limits.max_voxels, limits.max_pairs}),
      boxes_({limits.max_voxels, limits.max_clusters}) {}

Status ObjectDetector::run(DeviceSpan<const Point4> scan, const DetectorConfig& config,
                           cudaStream_t stream, DetectionStats& stats) noexcept {
    stats = {};
    ground_.clear();
    clusters_.clear();
    boxes_.clear();
    Status status = filter_.run(scan, config.voxel, stream, stats.voxels);
    if (status.ok()) {
        status = ground_.fit(filter_.centroids(), config.ground, stream, stats.ground);
    }
    if (status.ok() && config.ground_patches) {
        status = ground_.fit_patches(filter_.centroids(), stats.ground, config.ground, stream,
                                     stats.patches);
    }
    if (status.ok() && stats.ground.inliers != 0) {
        status = ground_.select(filter_.centroids(), stats.ground, stats.patches, config.min_height,
                                config.max_height, stream);
    }
    if (!status.ok()) {
        return status;
    }
    stats.object_points = ground_.selected().size;
    status = clusters_.run(ground_.selected(), config.clusters, stream, stats.clusters);
    return status.ok() ? boxes_.run(ground_.selected(), clusters_.labels(), stats.clusters.clusters,
                                    config.boxes, stream)
                       : status;
}

}  // namespace voxelrake
