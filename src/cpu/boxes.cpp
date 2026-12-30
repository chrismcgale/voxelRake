#include <algorithm>

#include "../common/box_math.hpp"
#include "voxelrake/cpu_boxes.hpp"

namespace voxelrake {

bool is_valid(const BoxConfig& config) { return config.edge >= 0 && config.edge <= 1000; }

namespace detail {

Directions make_directions() {
    Directions out{};
    for (std::uint32_t k = 0; k < kBoxDirections; ++k) {
        const double angle = 1.5707963267948966 * k / kBoxDirections;
        out.cosine[k] = static_cast<std::int32_t>(std::lrint(std::cos(angle) * (1 << kAngleBits)));
        out.sine[k] = static_cast<std::int32_t>(std::lrint(std::sin(angle) * (1 << kAngleBits)));
    }
    return out;
}

}  // namespace detail

namespace cpu {

Status fit_boxes(std::span<const Point4> points, std::span<const std::uint32_t> labels,
                 std::uint32_t clusters, const BoxConfig& config, std::vector<ObjectBox>& boxes) {
    boxes.clear();
    if (!is_valid(config) || points.size() != labels.size()) {
        return Status::invalid_argument();
    }
    const detail::Directions directions = detail::make_directions();
    const auto edge = static_cast<std::int32_t>(std::lrintf(config.edge * detail::kBoxSteps));
    std::vector<detail::Extent> extents(std::size_t{clusters} * kBoxDirections,
                                        detail::kEmptyExtent);
    std::vector<std::uint32_t> edge_counts(std::size_t{clusters} * kBoxDirections);
    std::vector<detail::ClusterHeight> heights(clusters, detail::kEmptyHeight);
    const auto for_each_point = [&](auto visit) {
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (labels[i] < clusters && detail::usable(points[i])) {
                visit(labels[i], detail::to_steps(points[i]));
            }
        }
    };
    for_each_point([&](std::uint32_t label, const detail::StepPoint& p) {
        detail::ClusterHeight& h = heights[label];
        h = {std::min(h.min_z, p.z), std::max(h.max_z, p.z), h.points + 1};
        for (std::uint32_t k = 0; k < kBoxDirections; ++k) {
            const auto [u, v] = detail::rotate(p, directions.cosine[k], directions.sine[k]);
            detail::Extent& e = extents[std::size_t{label} * kBoxDirections + k];
            e = {std::min(e.min_u, u), std::max(e.max_u, u), std::min(e.min_v, v),
                 std::max(e.max_v, v)};
        }
    });
    for_each_point([&](std::uint32_t label, const detail::StepPoint& p) {
        for (std::uint32_t k = 0; k < kBoxDirections; ++k) {
            const std::size_t slot = std::size_t{label} * kBoxDirections + k;
            edge_counts[slot] += detail::near_edge(
                detail::rotate(p, directions.cosine[k], directions.sine[k]), extents[slot], edge);
        }
    });
    for (std::uint32_t c = 0; c < clusters; ++c) {
        const std::size_t first = std::size_t{c} * kBoxDirections;
        const std::uint32_t k = detail::best_direction(&extents[first], &edge_counts[first]);
        boxes.push_back(detail::make_box(extents[first + k], heights[c], k, directions.cosine[k],
                                         directions.sine[k]));
    }
    return Status::success();
}

}  // namespace cpu
}  // namespace voxelrake
