#pragma once
// Reference clusters on one CPU thread: sorted grid and union-find. No limit on the pairs.
#include <span>
#include <vector>

#include "voxelrake/clusters.hpp"
#include "voxelrake/cpu_radix_sort.hpp"

namespace voxelrake::cpu {

struct Clusters {
    std::vector<std::uint32_t> labels;  // one for each point: 0 to clusters - 1, or kNoCluster
    std::vector<std::uint32_t> counts;  // points of each cluster
    ClusterStats stats{};
};

// Keeps the memory between frames.
class ClusterFinder {
public:
    Status run(std::span<const Point4> points, const ClusterConfig& config, Clusters& out);

private:
    std::vector<KeyValue<std::uint64_t>> entries_, spare_;
    std::vector<Point4> sorted_;
    std::vector<std::uint32_t> cell_starts_, parents_, root_counts_, root_labels_;
};

}  // namespace voxelrake::cpu
