#include <algorithm>
#include <stdexcept>

#include "../common/cluster_math.hpp"
#include "../common/registration_math.hpp"
#include "voxelrake/cpu_registration.hpp"

namespace voxelrake {

bool is_valid(const NormalConfig& c) {
    return c.radius >= 1e-3F && c.radius <= kMaxNormalRadius && c.min_neighbours >= 3 &&
           c.min_spread >= 0.0F && c.min_spread <= 1.0F && c.axis_bits >= 1 &&
           c.axis_bits <= kMaxGridAxisBits;
}

bool is_valid(const MapConfig& c) {
    return c.leaf >= 1e-3F && c.leaf <= 1e3F && c.axis_bits >= 1 && c.axis_bits <= kMaxAxisBits;
}

bool is_valid(const RegistrationConfig& c) {
    return c.max_iterations >= 1 && c.kernel > 0 && c.kernel <= 1e12 && c.rotation_tolerance > 0 &&
           c.translation_tolerance > 0;
}

namespace detail {

Transform to_transform(const Pose& pose) {
    Transform out;
    std::ranges::transform(pose.rotation, out.r, [](double v) { return static_cast<float>(v); });
    std::ranges::copy(pose.translation, out.t);
    return out;
}

bool gauss_newton_step(const NormalEquations& equations, Pose& pose, Twist& step) {
    double h[6][6];
    double b[6];
    int term = 0;
    for (int i = 0; i < 6; ++i) {
        for (int j = i; j < 6; ++j) {
            h[i][j] = h[j][i] = static_cast<double>(equations.terms[term++]);
        }
    }
    for (double& value : b) {
        value = static_cast<double>(equations.terms[term++]);
    }
    // Radians and metres have different sizes. A diagonal of 1 makes the pivots comparable.
    double scale[6];
    for (int i = 0; i < 6; ++i) {
        if (!(h[i][i] > 0)) {
            return false;
        }
        scale[i] = 1.0 / std::sqrt(h[i][i]);
    }
    // Cholesky factors of the scaled matrix.
    double l[6][6] = {};
    double y[6];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = h[i][j] * scale[i] * scale[j];
            for (int k = 0; k < j; ++k) {
                sum -= l[i][k] * l[j][k];
            }
            if (i != j) {
                l[i][j] = sum / l[j][j];
            } else if (sum > 1e-6) {
                l[i][i] = std::sqrt(sum);
            } else {
                return false;  // one motion has almost no effect on the error
            }
        }
        double sum = -b[i] * scale[i];
        for (int k = 0; k < i; ++k) {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    double x[6];
    for (int i = 5; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < 6; ++k) {
            sum -= l[k][i] * x[k];
        }
        x[i] = sum / l[i][i];
    }
    step.rotation = {x[0] * scale[0], x[1] * scale[1], x[2] * scale[2]};
    step.translation = {x[3] * scale[3], x[4] * scale[4], x[5] * scale[5]};
    // The turn is around the sensor, so it does not move the translation.
    const Vector3 t = pose.translation;
    const Pose turned = Pose{exp_rotation(step.rotation), {}} * Pose{pose.rotation, {}};
    pose = normalized(
        {turned.rotation,
         {t[0] + step.translation[0], t[1] + step.translation[1], t[2] + step.translation[2]}});
    return true;
}

bool is_small(const Twist& step, const RegistrationConfig& config) {
    const auto length = [](const Vector3& v) { return std::hypot(v[0], v[1], v[2]); };
    return length(step.rotation) <= config.rotation_tolerance &&
           length(step.translation) <= config.translation_tolerance;
}

bool next_iteration(const NormalEquations& equations, std::uint32_t points,
                    const RegistrationConfig& config, RegistrationResult& result) {
    ++result.iterations;
    result.matches = static_cast<std::uint32_t>(equations.terms[kEquationTerms - 1]);
    if (points != 0) {
        const double cost = static_cast<double>(equations.terms[kEquationTerms - 2]) /
                            static_cast<double>(kEquationSteps) / config.kernel;
        result.misfit = (cost + (points - result.matches)) / points;
    }
    Twist step;
    if (result.matches < config.min_matches ||
        !gauss_newton_step(equations, result.map_from_sensor, step)) {
        return false;
    }
    result.converged = is_small(step, config);
    return !result.converged;
}

}  // namespace detail

namespace cpu {

Status find_normals(std::span<const Point4> points, const NormalConfig& config,
                    std::vector<Point4>& normals) {
    normals.assign(points.size(), Point4{0, 0, 0, 0});
    if (!is_valid(config)) {
        return Status::invalid_argument();
    }
    const VoxelConfig cells = detail::grid_cells(config.radius, config.axis_bits);
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> grid;
    for (std::uint32_t i = 0; i < points.size(); ++i) {
        const std::uint64_t key = make_key(points[i], cells).key;
        if (key != kRejectedKey) {
            grid[key].push_back(i);
        }
    }
    const float squared_radius = config.radius * config.radius;
    for (const auto& [key, members] : grid) {
        const Cell cell = cell_of_key(key, cells.axis_bits);
        std::vector<const std::vector<std::uint32_t>*> near;
        for (int k = 0; k < 27; ++k) {
            const auto found =
                grid.find(detail::neighbour_key(cell, detail::near_cell(k), cells.axis_bits));
            if (found != grid.end()) {
                near.push_back(&found->second);
            }
        }
        for (const std::uint32_t i : members) {
            detail::Spread spread{};
            for (const auto* others : near) {
                for (const std::uint32_t j : *others) {
                    if (detail::within(points[i], points[j], squared_radius)) {
                        detail::add_neighbour(spread, points[i], points[j]);
                    }
                }
            }
            normals[i] = detail::normal_of(spread, config);
        }
    }
    return Status::success();
}

GaussianMap::GaussianMap(const MapConfig& config) : config_(config) {
    if (!is_valid(config)) {
        throw std::invalid_argument("the map configuration is not valid");
    }
}

Status GaussianMap::insert(std::span<const Point4> points, std::span<const Point4> normals,
                           const Pose& map_from_sensor) {
    if (points.size() != normals.size()) {
        return Status::invalid_argument();
    }
    const detail::Transform pose = detail::to_transform(map_from_sensor);
    for (std::size_t i = 0; i < points.size(); ++i) {
        if (!detail::in_registration_range(points[i])) {
            continue;
        }
        const detail::MapPoint where =
            detail::locate(detail::rotate(pose, points[i]), pose.t, config_);
        if (where.key != kRejectedKey) {
            detail::add(voxels_[where.key],
                        detail::point_gaussian(
                            where, detail::flat_covariance(detail::rotate(pose, normals[i]))));
        }
    }
    return Status::success();
}

void GaussianMap::remove_far(const Vector3& position, double range) {
    std::erase_if(voxels_, [&](const auto& voxel) {
        return !detail::is_near(voxel.first, position.data(), range * range, config_);
    });
}

Status GaussianMap::align(std::span<const Point4> points, std::span<const Point4> normals,
                          const Pose& initial_guess, const RegistrationConfig& config,
                          RegistrationResult& result) const {
    result = {initial_guess};
    if (!is_valid(config) || points.size() != normals.size()) {
        return Status::invalid_argument();
    }
    while (result.iterations < config.max_iterations) {
        const detail::Transform pose = detail::to_transform(result.map_from_sensor);
        detail::NormalEquations sum{};
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!detail::in_registration_range(points[i])) {
                continue;
            }
            const Point4 q = detail::rotate(pose, points[i]);
            const detail::MapPoint where = detail::locate(q, pose.t, config_);
            auto voxel = voxels_.find(where.key);
            for (int rank = 0; config.use_adjacent && voxel == voxels_.end() && rank < 3; ++rank) {
                voxel = voxels_.find(detail::adjacent_key(where, rank, config_));
            }
            if (voxel == voxels_.end()) {
                continue;
            }
            const auto& [key, sums] = *voxel;
            const detail::NormalEquations one = detail::point_equations(
                q, detail::relative_mean(sums, key, pose.t, config_), detail::mean_covariance(sums),
                detail::flat_covariance(detail::rotate(pose, normals[i])),
                static_cast<float>(config.kernel));
            for (std::uint32_t t = 0; t < detail::kEquationTerms; ++t) {
                sum.terms[t] += one.terms[t];
            }
        }
        if (!detail::next_iteration(sum, static_cast<std::uint32_t>(points.size()), config,
                                    result)) {
            break;
        }
    }
    return Status::success();
}

}  // namespace cpu
}  // namespace voxelrake
