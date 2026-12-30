#include "voxelrake/mapper.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "voxelrake/cpu_registration.hpp"

namespace voxelrake {
namespace {

double length(const Vector3& v) { return std::hypot(v[0], v[1], v[2]); }

}  // namespace

namespace cpu {

Status align_clouds(std::span<const CloudView> target, const CloudView& cloud,
                    const MapConfig& map_config, const RegistrationConfig& config,
                    RegistrationResult& result) {
    GaussianMap map(map_config);
    for (const CloudView& part : target) {
        const Status status = map.insert(part.points, part.normals, part.map_from_sensor);
        if (!status.ok()) {
            return status;
        }
    }
    return map.align(cloud.points, cloud.normals, cloud.map_from_sensor, config, result);
}

}  // namespace cpu

Mapper::Mapper(const MapperConfig& config, Aligner aligner)
    : config_(config),
      aligner_(aligner ? std::move(aligner) : Aligner(cpu::align_clouds)),
      places_(config.place) {
    const auto positive = [](double v) { return v > 0 && std::isfinite(v); };
    if (!positive(config.keyframe_distance) || !(config.min_path >= 0) ||
        !(config.max_place_distance >= 0) || !is_valid(config.map) ||
        !is_valid(MapConfig{config.coarse_leaf, config.map.axis_bits}) ||
        !is_valid(config.registration) || !(config.max_misfit >= 0) || !(config.max_misfit <= 1) ||
        !positive(config.agree_path) || !positive(config.agree_translation) ||
        !positive(config.agree_rotation) || !positive(config.step_rotation) ||
        !positive(config.step_translation) || !positive(config.loop_rotation) ||
        !positive(config.loop_translation)) {
        throw std::invalid_argument("the mapper configuration is not valid");
    }
}

Status Mapper::add(std::span<const Point4> points, std::span<const Point4> normals,
                   const Pose& pose, bool new_part) {
    if (points.size() != normals.size()) {
        return Status::invalid_argument();
    }
    new_part = new_part || scans_.empty();
    path_ = new_part ? 0 : path_ + length((inverse(last_) * pose).translation);
    last_ = pose;
    if (!new_part) {
        const auto keyframe = static_cast<std::uint32_t>(keyframes_.size() - 1);
        const Pose step = inverse(odometry_[keyframe]) * pose;
        if (length(step.translation) < config_.keyframe_distance) {
            scans_.push_back({keyframe, step});
            return Status::success();
        }
        graph_.add_node(graph_.poses()[keyframe] * step);
        graph_.add_edge(
            {keyframe, keyframe + 1, step, config_.step_rotation, config_.step_translation});
        drives_.push_back(drives_.back());
    } else {
        const std::uint32_t node = graph_.add_node({});
        graph_.set_fixed(node, true);
        drives_.push_back(drives_.empty() ? 0 : drives_.back() + 1);
    }
    const auto keyframe = static_cast<std::uint32_t>(keyframes_.size());
    keyframes_.push_back({static_cast<std::uint32_t>(scans_.size()),
                          new_part ? keyframe : keyframes_.back().part,
                          path_,
                          {points.begin(), points.end()},
                          {normals.begin(), normals.end()}});
    odometry_.push_back(pose);
    scans_.push_back({keyframe, {}});
    places_.add(points);
    return search(keyframe);
}

Status Mapper::search(std::uint32_t keyframe) {
    // Each drive has its own search. Scans with the same weather look more similar, so the scans of
    // the present drive can hide the correct place in an earlier drive.
    for (std::uint32_t drive = 0; drive <= drives_[keyframe]; ++drive) {
        std::vector<bool> allowed(keyframes_.size());
        for (std::uint32_t i = 0; i < keyframe; ++i) {
            allowed[i] = drives_[i] == drive &&
                         (drive != drives_[keyframe] ||
                          keyframes_[keyframe].path - keyframes_[i].path >= config_.min_path);
        }
        for (const PlaceCandidate& c : places_.find(keyframe, allowed, config_.max_candidates)) {
            if (c.distance > config_.max_place_distance) {
                break;
            }
            const Status status = check(c, keyframe);
            if (!status.ok()) {
                return status;
            }
        }
    }
    return Status::success();
}

Status Mapper::check(const PlaceCandidate& candidate, std::uint32_t keyframe) {
    const std::uint32_t from = candidate.place;
    std::vector<CloudView> target;
    const std::uint32_t first = from - std::min(from, config_.local_keyframes);
    for (std::uint32_t i = first; i < keyframe && i <= from + config_.local_keyframes; ++i) {
        if (drives_[i] == drives_[from]) {
            target.push_back({keyframes_[i].points, keyframes_[i].normals,
                              inverse(odometry_[from]) * odometry_[i]});
        }
    }
    const Keyframe& scan = keyframes_[keyframe];
    CloudView cloud{scan.points, scan.normals, {exp_rotation({0, 0, candidate.turn}), {}}};
    RegistrationResult result;
    Status status = aligner_(target, cloud, {config_.coarse_leaf, config_.map.axis_bits},
                             config_.registration, result);
    if (status.ok() && result.converged) {
        cloud.map_from_sensor = result.map_from_sensor;
        status = aligner_(target, cloud, config_.map, config_.registration, result);
    }
    if (!status.ok()) {
        return status;
    }
    Loop loop{from,
              keyframe,
              result.map_from_sensor,
              candidate.distance,
              result.misfit,
              result.converged && result.misfit <= config_.max_misfit,
              false};
    std::vector<std::size_t> friends;
    for (std::size_t i = 0; i < loops_.size() && loop.aligned; ++i) {
        if (loops_[i].aligned && agree(loops_[i], loop)) {
            friends.push_back(i);
        }
    }
    if (!friends.empty()) {
        use(loop);
        for (const std::size_t i : friends) {
            if (!loops_[i].used) {
                use(loops_[i]);
            }
        }
        graph_.optimize();
    }
    loops_.push_back(loop);
    return Status::success();
}

bool Mapper::agree(const Loop& a, const Loop& b) const {
    const auto near = [&](std::uint32_t i, std::uint32_t j) {
        return drives_[i] == drives_[j] &&
               std::abs(keyframes_[i].path - keyframes_[j].path) <= config_.agree_path;
    };
    if (a.to == b.to || !near(a.from, b.from) || !near(a.to, b.to)) {
        return false;
    }
    const Pose by_path = inverse(odometry_[a.from]) * odometry_[b.from] * b.from_to *
                         inverse(odometry_[b.to]) * odometry_[a.to];
    const Pose difference = inverse(a.from_to) * by_path;
    return length(difference.translation) <= config_.agree_translation &&
           length(log_rotation(difference.rotation)) <= config_.agree_rotation;
}

GraphEdge Mapper::edge(const Loop& loop) const {
    return {loop.from, loop.to, loop.from_to, config_.loop_rotation, config_.loop_translation,
            true};
}

double Mapper::weight(const Loop& loop) const { return loop.used ? graph_.weight(edge(loop)) : 0; }

void Mapper::use(Loop& loop) {
    loop.used = true;
    const std::uint32_t a = keyframes_[loop.from].part, b = keyframes_[loop.to].part;
    if (a != b) {
        // Move the part with the larger number to its place. The number is its first keyframe.
        const std::uint32_t moved = std::max(a, b);
        const Pose at_loop = graph_.poses()[loop.from] * loop.from_to;
        const Pose shift = b > a ? at_loop * inverse(graph_.poses()[loop.to])
                                 : graph_.poses()[loop.to] * inverse(at_loop);
        graph_.set_fixed(moved, false);
        for (std::uint32_t i = 0; i < keyframes_.size(); ++i) {
            if (keyframes_[i].part == moved) {
                keyframes_[i].part = std::min(a, b);
                graph_.set_pose(i, normalized(shift * graph_.poses()[i]));
            }
        }
    }
    graph_.add_edge(edge(loop));
}

Mapper::ScanPose Mapper::pose_of(const Scan& scan) const {
    return {keyframes_[scan.keyframe].part,
            graph_.poses()[scan.keyframe] * scan.keyframe_from_scan};
}

std::vector<Mapper::ScanPose> Mapper::scan_poses() const {
    std::vector<ScanPose> out;
    for (const Scan& scan : scans_) {
        out.push_back(pose_of(scan));
    }
    return out;
}

Mapper::ScanPose Mapper::last_scan_pose() const { return pose_of(scans_.back()); }

std::vector<Point4> Mapper::map_points(float leaf, std::uint32_t part,
                                       std::uint32_t min_keyframes) const {
    if (!(leaf > 0) || !std::isfinite(leaf)) {
        throw std::invalid_argument("the voxel size of the map is not valid");
    }
    struct Cell {
        double x = 0, y = 0, z = 0;
        std::uint32_t points = 0, keyframes = 0, last = 0xFFFFFFFF;
    };
    std::map<std::array<std::int64_t, 3>, Cell> cells;
    for (std::uint32_t i = 0; i < keyframes_.size(); ++i) {
        if (keyframes_[i].part != part) {
            continue;
        }
        for (const Point4& p : keyframes_[i].points) {
            const Vector3 q = transform(graph_.poses()[i], {p.x, p.y, p.z});
            Cell& cell = cells[{static_cast<std::int64_t>(std::floor(q[0] / leaf)),
                                static_cast<std::int64_t>(std::floor(q[1] / leaf)),
                                static_cast<std::int64_t>(std::floor(q[2] / leaf))}];
            cell.x += q[0];
            cell.y += q[1];
            cell.z += q[2];
            ++cell.points;
            cell.keyframes += cell.last != i ? 1 : 0;
            cell.last = i;
        }
    }
    std::vector<Point4> out;
    for (const auto& [key, cell] : cells) {
        if (cell.keyframes >= min_keyframes) {
            out.push_back(
                {static_cast<float>(cell.x / cell.points), static_cast<float>(cell.y / cell.points),
                 static_cast<float>(cell.z / cell.points), static_cast<float>(cell.keyframes)});
        }
    }
    return out;
}

}  // namespace voxelrake
