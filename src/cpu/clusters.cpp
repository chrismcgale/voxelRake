#include <algorithm>
#include <numeric>

#include "../common/cluster_math.hpp"
#include "voxelrake/cpu_clusters.hpp"

namespace voxelrake {

bool is_valid(const ClusterConfig& config) {
    // The squared radius must be a normal number.
    return config.radius >= 1e-6F && config.radius <= 1e6F && config.min_points >= 1 &&
           config.axis_bits >= 1 && config.axis_bits <= kMaxGridAxisBits;
}

namespace cpu {
namespace {

std::uint32_t find_root(std::vector<std::uint32_t>& parents, std::uint32_t i) {
    while (parents[i] != i) {
        parents[i] = parents[parents[i]];
        i = parents[i];
    }
    return i;
}

}  // namespace

Status ClusterFinder::run(std::span<const Point4> points, const ClusterConfig& config,
                          Clusters& out) {
    out = {};
    if (!is_valid(config)) {
        return Status::invalid_argument();
    }
    if (points.size() >= kNoCluster) {
        return Status::capacity(kNoCluster);
    }
    const auto n = static_cast<std::uint32_t>(points.size());
    const VoxelConfig cells = detail::grid_cells(config.radius, config.axis_bits);
    entries_.resize(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        entries_[i] = {make_key(points[i], cells).key, i};
        out.stats.rejected += entries_[i].key == kRejectedKey;
    }
    radix_sort(entries_, spare_, sort_bits(cells));
    const std::uint32_t valid = n - out.stats.rejected;

    sorted_.resize(valid);
    cell_starts_.clear();
    for (std::uint32_t s = 0; s < valid; ++s) {
        sorted_[s] = points[entries_[s].value];
        if (s == 0 || entries_[s].key != entries_[s - 1].key) {
            cell_starts_.push_back(s);
        }
    }
    cell_starts_.push_back(valid);

    parents_.resize(valid);
    std::iota(parents_.begin(), parents_.end(), 0U);
    const float squared_radius = config.radius * config.radius;
    const auto join = [&](std::uint32_t a, std::uint32_t b) {
        if (!detail::within(sorted_[a], sorted_[b], squared_radius)) {
            return;
        }
        ++out.stats.pairs;
        const std::uint32_t ra = find_root(parents_, a);
        const std::uint32_t rb = find_root(parents_, b);
        parents_[std::max(ra, rb)] = std::min(ra, rb);
    };
    // The cells come in key order, so the search for each of the 13 neighbours only goes forward.
    std::uint32_t cursors[13] = {};
    const auto cell_count = static_cast<std::uint32_t>(cell_starts_.size()) - 1;
    for (std::uint32_t c = 0; c < cell_count; ++c) {
        const std::uint32_t begin = cell_starts_[c];
        const std::uint32_t end = cell_starts_[c + 1];
        for (std::uint32_t a = begin; a < end; ++a) {
            for (std::uint32_t b = begin; b < a; ++b) {
                join(a, b);
            }
        }
        const Cell cell = cell_of_key(entries_[begin].key, config.axis_bits);
        for (int k = 0; k < 13; ++k) {
            const std::uint64_t key =
                detail::neighbour_key(cell, detail::earlier_cell(k), config.axis_bits);
            if (key == kRejectedKey) {
                continue;
            }
            std::uint32_t& other = cursors[k];
            while (entries_[cell_starts_[other]].key < key) {
                ++other;  // stops at or before cell c, because key is smaller than its key
            }
            if (entries_[cell_starts_[other]].key != key) {
                continue;
            }
            for (std::uint32_t a = begin; a < end; ++a) {
                for (std::uint32_t b = cell_starts_[other]; b < cell_starts_[other + 1]; ++b) {
                    join(a, b);
                }
            }
        }
    }

    root_counts_.assign(valid, 0);
    root_labels_.assign(valid, kNoCluster);
    out.labels.assign(n, kNoCluster);
    for (std::uint32_t s = 0; s < valid; ++s) {
        const std::uint32_t root = find_root(parents_, s);
        ++root_counts_[root];
        out.labels[entries_[s].value] = root;
    }
    for (std::uint32_t& label : out.labels) {
        const std::uint32_t root = label;
        if (root == kNoCluster || root_counts_[root] < config.min_points) {
            label = kNoCluster;
            continue;
        }
        if (root_labels_[root] == kNoCluster) {
            root_labels_[root] = out.stats.clusters++;
            out.counts.push_back(root_counts_[root]);
        }
        label = root_labels_[root];
    }
    return Status::success();
}

}  // namespace cpu
}  // namespace voxelrake
