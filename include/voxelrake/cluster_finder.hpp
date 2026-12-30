#pragma once
// Clusters on the device: grid, graph of the near pairs, connected components.
//
// Components: Jaiganesh and Burtscher, "A High-Performance Connected Components Implementation for
// GPUs" (ECL-CC), HPDC 2018.
#include "voxelrake/buffer.hpp"
#include "voxelrake/clusters.hpp"
#include "voxelrake/neighbour_grid.hpp"

namespace voxelrake {

struct ClusterLimits {
    std::uint32_t max_points;
    std::uint32_t max_pairs;  // pairs of points within the radius: 4 bytes for each pair
};

class ClusterFinder {
public:
    explicit ClusterFinder(const ClusterLimits& limits);

    // Finds the clusters and waits for the result. It does not allocate.
    // kCapacity: there are more points or more pairs than the limits. `required` gives the number,
    // or 2^32 - 1 if the number of pairs is larger. The labels are then not usable.
    Status run(DeviceSpan<const Point4> points, const ClusterConfig& config, cudaStream_t stream,
               ClusterStats& stats) noexcept;

    // Device output of the last run, valid until the next run.
    DeviceSpan<const std::uint32_t> labels() const { return labels_.first(points_); }
    DeviceSpan<const std::uint32_t> counts() const { return cluster_counts_.first(clusters_); }
    void clear() { points_ = clusters_ = 0; }  // forgets the output of the last run

private:
    ClusterLimits limits_;
    std::uint32_t points_ = 0;
    std::uint32_t clusters_ = 0;
    NeighbourGrid grid_;
    DeviceBuffer<std::uint32_t> degrees_, first_edges_, edges_;  // graph in compressed rows
    DeviceBuffer<std::uint32_t> parents_, roots_, root_counts_, root_first_, numbers_, labels_;
    DeviceBuffer<std::uint32_t> cluster_counts_;
    DeviceBuffer<ClusterStats> device_stats_;
    PinnedBuffer<ClusterStats> host_stats_;
    ScanWorkspace scan_workspace_;
};

}  // namespace voxelrake
