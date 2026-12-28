#include "../common/cluster_math.hpp"
#include "grid_lookup.cuh"
#include "scan_kernel.cuh"
#include "voxelrake/cluster_finder.hpp"

namespace voxelrake {
namespace detail {
namespace {

// Each edge goes from a sorted point to a near point that comes earlier. One direction is
// sufficient for the components and needs half of the memory.
struct Graph {
    std::uint32_t* degrees;
    std::uint32_t* first_edges;  // exclusive scan of the degrees
    std::uint32_t* edges;
    std::uint32_t max_edges;
};

// Calls visit(t) for each point t < s within the radius of point s.
template <class Visit>
__device__ __forceinline__ void for_earlier_neighbours(const GridView& grid, std::uint32_t s,
                                                       float squared_radius, Visit visit) {
    const Point4 p = grid.points[s];
    const std::uint64_t key = grid.keys[s];
    for (std::uint32_t t = s; t-- > 0 && grid.keys[t] == key;) {
        if (within(p, grid.points[t], squared_radius)) {
            visit(t);
        }
    }
    const Cell cell = cell_of_key(key, grid.cells.axis_bits);
    for (int k = 0; k < 13; ++k) {
        const CellRange range =
            find_cell(grid, neighbour_key(cell, earlier_cell(k), grid.cells.axis_bits));
        for (std::uint32_t t = range.begin; t < range.end; ++t) {
            if (within(p, grid.points[t], squared_radius)) {
                visit(t);
            }
        }
    }
}

__global__ void count_edges_kernel(GridView grid, float squared_radius, Graph graph,
                                   const std::uint32_t* rejected, ClusterStats* stats) {
    __shared__ std::uint64_t warp_sums[kWarps];
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t degree = 0;
    if (s < grid.size) {
        if (grid.keys[s] != kRejectedKey) {
            for_earlier_neighbours(grid, s, squared_radius, [&](std::uint32_t) { ++degree; });
        }
        graph.degrees[s] = degree;
    }
    // 64 bits: the number of pairs can be larger than 2^32 when the points are dense.
    const std::uint64_t total = block_exclusive_sum<std::uint64_t>(degree, warp_sums).total;
    if (threadIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&stats->pairs),
                  static_cast<unsigned long long>(total));
        if (blockIdx.x == 0) {
            stats->rejected = *rejected;
        }
    }
}

struct Degree {
    const std::uint32_t* degrees;
    __host__ __device__ std::uint32_t operator()(std::uint32_t s) const { return degrees[s]; }
};

// Writes the edges, and joins each point to its first neighbour.
__global__ void fill_edges_kernel(GridView grid, float squared_radius, Graph graph,
                                  std::uint32_t* parents, const ClusterStats* stats) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= grid.size || stats->pairs > graph.max_edges) {
        return;
    }
    std::uint32_t edge = graph.first_edges[s];
    std::uint32_t parent = s;
    if (graph.degrees[s] != 0) {
        for_earlier_neighbours(grid, s, squared_radius, [&](std::uint32_t t) {
            graph.edges[edge++] = t;
            parent = min(parent, t);
        });
    }
    parents[s] = parent;
}

__device__ __forceinline__ std::uint32_t load_parent(const std::uint32_t* parents,
                                                     std::uint32_t i) {
    return *const_cast<const volatile std::uint32_t*>(&parents[i]);
}

// Follows the parents to a root. Each point on the way gets the parent of its parent, so the next
// walk is shorter ("intermediate pointer jumping" in the paper). A parent is never larger than its
// child, so the walk ends. A store that comes late only makes a path longer.
__device__ __forceinline__ std::uint32_t find_root(std::uint32_t* parents, std::uint32_t i) {
    std::uint32_t parent = load_parent(parents, i);
    if (parent == i) {
        return i;
    }
    for (std::uint32_t previous = i;;) {
        const std::uint32_t next = load_parent(parents, parent);
        if (next == parent) {
            return parent;
        }
        *const_cast<volatile std::uint32_t*>(&parents[previous]) = next;
        previous = parent;
        parent = next;
    }
}

__global__ void join_edges_kernel(std::uint32_t n, Graph graph, std::uint32_t* parents,
                                  const ClusterStats* stats) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n || stats->pairs > graph.max_edges || graph.degrees[s] == 0) {
        return;
    }
    const std::uint32_t begin = graph.first_edges[s];
    const std::uint32_t end = begin + graph.degrees[s];
    std::uint32_t own = find_root(parents, s);
    for (std::uint32_t e = begin; e < end; ++e) {
        std::uint32_t other = find_root(parents, graph.edges[e]);
        // Put the larger root below the smaller root. If another thread changed the larger root
        // first, continue from its new parent.
        while (own != other) {
            const std::uint32_t high = max(own, other);
            const std::uint32_t low = min(own, other);
            const std::uint32_t seen = atomicCAS(&parents[high], high, low);
            own = low;
            other = seen == high ? low : seen;
        }
    }
}

// Only reads the parents, and writes the roots to another array. If this pass compressed the paths
// in place, a late store could replace a final root by an older parent.
__global__ void find_roots_kernel(GridView grid, const std::uint32_t* parents,
                                  std::uint32_t max_edges, std::uint32_t* roots,
                                  std::uint32_t* root_counts, std::uint32_t* root_first,
                                  const ClusterStats* stats) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= grid.size || stats->pairs > max_edges) {
        return;
    }
    const std::uint32_t index = grid.order[s];
    if (grid.keys[s] == kRejectedKey) {
        roots[index] = kNoCluster;
        return;
    }
    std::uint32_t root = s;
    while (parents[root] != root) {
        root = parents[root];
    }
    roots[index] = root;
    atomicAdd(&root_counts[root], 1U);
    atomicMin(&root_first[root], index);
}

// 1 at the smallest input index of each cluster that is large enough.
struct ClusterHead {
    const std::uint32_t* roots;
    const std::uint32_t* root_counts;
    const std::uint32_t* root_first;
    const ClusterStats* stats;
    std::uint32_t min_points;
    std::uint32_t max_edges;
    __device__ std::uint32_t operator()(std::uint32_t i) const {
        if (stats->pairs > max_edges) {
            return 0;
        }
        const std::uint32_t root = roots[i];
        return root != kNoCluster && root_first[root] == i && root_counts[root] >= min_points ? 1
                                                                                              : 0;
    }
};

__global__ void label_kernel(std::uint32_t n, ClusterHead head, const std::uint32_t* numbers,
                             std::uint32_t* labels, std::uint32_t* cluster_counts,
                             ClusterStats* stats) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || stats->pairs > head.max_edges) {
        return;
    }
    if (i == n - 1) {
        stats->clusters = numbers[i];
    }
    const std::uint32_t root = head.roots[i];
    if (root == kNoCluster || head.root_counts[root] < head.min_points) {
        labels[i] = kNoCluster;
        return;
    }
    const std::uint32_t first = head.root_first[root];
    labels[i] = numbers[first] - 1;
    if (first == i) {
        cluster_counts[labels[i]] = head.root_counts[root];
    }
}

}  // namespace
}  // namespace detail

ClusterFinder::ClusterFinder(const ClusterLimits& limits)
    : limits_(limits),
      grid_(limits.max_points),
      degrees_(limits.max_points),
      first_edges_(limits.max_points),
      edges_(limits.max_pairs),
      parents_(limits.max_points),
      roots_(limits.max_points),
      root_counts_(limits.max_points),
      root_first_(limits.max_points),
      numbers_(limits.max_points),
      labels_(limits.max_points),
      cluster_counts_(limits.max_points),
      device_stats_(1),
      host_stats_(1),
      scan_workspace_(limits.max_points) {}

Status ClusterFinder::run(DeviceSpan<const Point4> points, const ClusterConfig& config,
                          cudaStream_t stream, ClusterStats& stats) noexcept {
    points_ = 0;
    clusters_ = 0;
    stats = {};
    if (!is_valid(config) || (points.data == nullptr && points.size != 0)) {
        return Status::invalid_argument();
    }
    if (points.size > limits_.max_points) {
        return Status::capacity(points.size);
    }
    const std::uint32_t n = points.size;
    if (n == 0) {
        return Status::success();
    }
    Status status = grid_.build(points, detail::grid_cells(config), stream);
    if (!status.ok()) {
        return status;
    }
    const std::size_t bytes = std::size_t{n} * sizeof(std::uint32_t);
    cudaMemsetAsync(device_stats_.data(), 0, sizeof(ClusterStats), stream);
    cudaMemsetAsync(root_counts_.data(), 0, bytes, stream);
    cudaMemsetAsync(root_first_.data(), 0xff, bytes, stream);
    const GridView& grid = grid_.view();
    const float squared_radius = config.radius * config.radius;
    const detail::Graph graph{degrees_.data(), first_edges_.data(), edges_.data(),
                              limits_.max_pairs};
    ClusterStats* const device_stats = device_stats_.data();
    const std::uint32_t blocks = detail::blocks_for(n, detail::kThreads);
    detail::count_edges_kernel<<<blocks, detail::kThreads, 0, stream>>>(
        grid, squared_radius, graph, grid_.device_rejected(), device_stats);
    status = detail::launch_scan<false>(detail::Degree{degrees_.data()}, first_edges_.data(), n,
                                        scan_workspace_, stream);
    if (!status.ok()) {
        return status;
    }
    detail::fill_edges_kernel<<<blocks, detail::kThreads, 0, stream>>>(
        grid, squared_radius, graph, parents_.data(), device_stats);
    detail::join_edges_kernel<<<blocks, detail::kThreads, 0, stream>>>(n, graph, parents_.data(),
                                                                       device_stats);
    detail::find_roots_kernel<<<blocks, detail::kThreads, 0, stream>>>(
        grid, parents_.data(), limits_.max_pairs, roots_.data(), root_counts_.data(),
        root_first_.data(), device_stats);
    const detail::ClusterHead head{roots_.data(), root_counts_.data(), root_first_.data(),
                                   device_stats,  config.min_points,   limits_.max_pairs};
    status = detail::launch_scan<true>(head, numbers_.data(), n, scan_workspace_, stream);
    if (!status.ok()) {
        return status;
    }
    detail::label_kernel<<<blocks, detail::kThreads, 0, stream>>>(
        n, head, numbers_.data(), labels_.data(), cluster_counts_.data(), device_stats);
    status = detail::launch_status();
    if (!status.ok()) {
        return status;
    }
    cudaError_t error = cudaMemcpyAsync(host_stats_.data(), device_stats, sizeof(ClusterStats),
                                        cudaMemcpyDeviceToHost, stream);
    if (error == cudaSuccess) {
        error = cudaStreamSynchronize(stream);
    }
    if (error != cudaSuccess) {
        return Status::device(error);
    }
    stats = host_stats_[0];
    if (stats.pairs > limits_.max_pairs) {
        return Status::capacity(
            static_cast<std::uint32_t>(std::min<std::uint64_t>(stats.pairs, UINT32_MAX)));
    }
    points_ = n;
    clusters_ = stats.clusters;
    return Status::success();
}

}  // namespace voxelrake
