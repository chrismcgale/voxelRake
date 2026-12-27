#include <algorithm>

#include "voxelrake/cpu_voxel_filter.hpp"

namespace voxelrake::cpu {

Status VoxelFilter::run(std::span<const Point4> points, const VoxelConfig& config,
                        VoxelCloud& out) {
    if (!is_valid(config)) {
        return Status::invalid_argument();
    }
    if (points.size() > UINT32_MAX) {
        return Status::capacity(points.size());
    }
    out.keys.clear();
    out.centroids.clear();
    out.counts.clear();
    out.non_finite = 0;
    out.out_of_range = 0;
    entries_.clear();
    for (std::uint32_t i = 0; i < points.size(); ++i) {
        const KeyedPoint keyed = make_key(points[i], config);
        out.non_finite += keyed.point_class == PointClass::kNonFinite;
        out.out_of_range += keyed.point_class == PointClass::kOutOfRange;
        if (keyed.point_class == PointClass::kValid) {
            entries_.push_back({keyed.key, i});
        }
    }
    // The order inside a voxel has no effect on an integer sum, so the sort need not be stable.
    std::sort(entries_.begin(), entries_.end(),
              [](const Entry& a, const Entry& b) { return a.key < b.key; });

    for (std::size_t first = 0; first < entries_.size();) {
        const std::uint64_t key = entries_[first].key;
        const Cell cell = cell_of_key(key, config.axis_bits);
        std::int64_t sum_x = 0;
        std::int64_t sum_y = 0;
        std::int64_t sum_z = 0;
        std::size_t last = first;
        for (; last < entries_.size() && entries_[last].key == key; ++last) {
            const Point4& p = points[entries_[last].index];
            sum_x += fixed_offset(p.x, config.leaf, cell.x);
            sum_y += fixed_offset(p.y, config.leaf, cell.y);
            sum_z += fixed_offset(p.z, config.leaf, cell.z);
        }
        const auto count = static_cast<std::uint32_t>(last - first);
        out.keys.push_back(key);
        out.counts.push_back(count);
        out.centroids.push_back({centroid_coordinate(sum_x, count, cell.x, config.leaf),
                                 centroid_coordinate(sum_y, count, cell.y, config.leaf),
                                 centroid_coordinate(sum_z, count, cell.z, config.leaf), 1.0F});
        first = last;
    }
    return Status::success();
}

}  // namespace voxelrake::cpu
