#pragma once
// Object boxes on the device. See boxes.hpp for the method.
#include "voxelrake/boxes.hpp"
#include "voxelrake/buffer.hpp"

namespace voxelrake {

struct BoxLimits {
    std::uint32_t max_points;
    std::uint32_t max_clusters;
};

class BoxFinder {
public:
    explicit BoxFinder(const BoxLimits& limits);

    // Fits a box to each cluster 0 to clusters - 1 and waits for the boxes. Points with a label
    // >= clusters, and points with a coordinate that is not finite or larger than kMaxBoxPosition,
    // are not used. A cluster without points gets a box of zeros.
    Status run(DeviceSpan<const Point4> points, DeviceSpan<const std::uint32_t> labels,
               std::uint32_t clusters, const BoxConfig& config, cudaStream_t stream) noexcept;

    // Pinned host memory, one box for each cluster. Valid until the next run.
    std::span<const ObjectBox> boxes() const { return {host_boxes_.data(), clusters_}; }
    void clear() { clusters_ = 0; }  // forgets the output of the last run

private:
    BoxLimits limits_;
    std::uint32_t clusters_ = 0;
    DeviceBuffer<std::int32_t> extents_;  // for each cluster and direction
    DeviceBuffer<std::uint32_t> edge_counts_;
    DeviceBuffer<std::int32_t> heights_;  // z range and number of points of each cluster
    DeviceBuffer<ObjectBox> boxes_;
    PinnedBuffer<ObjectBox> host_boxes_;
};

}  // namespace voxelrake
