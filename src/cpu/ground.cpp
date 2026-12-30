#include "voxelrake/cpu_ground.hpp"

#include <algorithm>

#include "../common/ground_math.hpp"

namespace voxelrake {

bool is_valid(const GroundConfig& config) {
    return config.tolerance > 0 && config.tolerance <= FLT_MAX && config.max_range > 0 &&
           config.max_range <= kMaxGroundRange && config.min_normal_z > 0 &&
           config.min_normal_z <= 1 && config.hypotheses >= 1 &&
           config.hypotheses <= kMaxHypotheses && config.score_points >= 1 &&
           config.score_points <= (1U << 24) && config.refinements <= 16;
}

namespace detail {

GroundPlane best_candidate(const Candidate* candidates, std::uint32_t count) {
    const Candidate* best = nullptr;
    for (std::uint32_t h = 0; h < count; ++h) {
        if (candidates[h].valid != 0 && (best == nullptr || candidates[h].score > best->score)) {
            best = &candidates[h];
        }
    }
    if (best == nullptr) {
        return {};
    }
    return {best->nx, best->ny, best->nz, best->d, 1};
}

bool solve_plane(const Moments& m, const GroundConfig& config, GroundPlane& plane) {
    if (m.n < 3) {
        return false;
    }
    const auto n = static_cast<double>(m.n);
    const double x = static_cast<double>(m.x) / n;
    const double y = static_cast<double>(m.y) / n;
    const double z = static_cast<double>(m.z) / n;
    const double xx = static_cast<double>(m.xx) / n - x * x;
    const double xy = static_cast<double>(m.xy) / n - x * y;
    const double yy = static_cast<double>(m.yy) / n - y * y;
    const double xz = static_cast<double>(m.xz) / n - x * z;
    const double yz = static_cast<double>(m.yz) / n - y * z;
    const double determinant = xx * yy - xy * xy;
    // Relative test: the points are on one line, or in one place.
    if (!(determinant > 1e-6 * xx * yy) || !(xx > 0) || !(yy > 0)) {
        return false;
    }
    const double a = (xz * yy - yz * xy) / determinant;
    const double b = (yz * xx - xz * xy) / determinant;
    const double c = z - a * x - b * y;
    const double nz = 1.0 / std::sqrt(a * a + b * b + 1.0);
    if (!(nz >= static_cast<double>(config.min_normal_z))) {
        return false;
    }
    plane.nx = static_cast<float>(-a * nz);
    plane.ny = static_cast<float>(-b * nz);
    plane.nz = static_cast<float>(nz);
    plane.d = static_cast<float>(-c * nz / static_cast<double>(kStepsPerMetre));
    return true;
}

}  // namespace detail

namespace cpu {

Status fit_ground(std::span<const Point4> points, const GroundConfig& config, GroundPlane& plane) {
    plane = {};
    if (!is_valid(config)) {
        return Status::invalid_argument();
    }
    if (points.size() > (1U << 25)) {
        return Status::capacity(static_cast<std::uint32_t>(points.size()));
    }
    const auto n = static_cast<std::uint32_t>(points.size());
    if (n == 0) {
        return Status::success();
    }
    const std::uint32_t score_count = std::min(n, config.score_points);
    std::vector<detail::Candidate> candidates(config.hypotheses);
    for (std::uint32_t h = 0; h < config.hypotheses; ++h) {
        candidates[h] = detail::make_candidate(points.data(), n, config, h);
        if (candidates[h].valid == 0) {
            continue;
        }
        for (std::uint32_t j = 0; j < score_count; ++j) {
            candidates[h].score += detail::score_point(
                points[detail::score_index(j, score_count, n)], candidates[h], config);
        }
    }
    GroundPlane best = detail::best_candidate(candidates.data(), config.hypotheses);
    if (best.inliers == 0) {
        return Status::success();
    }
    // The last pass only counts the inliers of the final plane.
    for (std::uint32_t pass = 0;; ++pass) {
        detail::Moments sum{};
        for (const Point4& p : points) {
            const detail::Moments m = detail::point_moments(p, best, config);
            sum.n += m.n;
            sum.x += m.x;
            sum.y += m.y;
            sum.z += m.z;
            sum.xx += m.xx;
            sum.xy += m.xy;
            sum.yy += m.yy;
            sum.xz += m.xz;
            sum.yz += m.yz;
        }
        best.inliers = static_cast<std::uint32_t>(sum.n);
        if (pass == config.refinements || !detail::solve_plane(sum, config, best)) {
            break;
        }
    }
    plane = best;
    return Status::success();
}

void select_heights(std::span<const Point4> points, const GroundPlane& plane, float min_height,
                    float max_height, std::vector<Point4>& out) {
    out.clear();
    std::copy_if(points.begin(), points.end(), std::back_inserter(out), [&](const Point4& p) {
        return detail::keep_height(p, plane, min_height, max_height);
    });
}

}  // namespace cpu
}  // namespace voxelrake
