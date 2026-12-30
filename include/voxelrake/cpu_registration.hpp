#pragma once
// Reference registration on one CPU thread. It gives the same bits as the device.
#include <span>
#include <unordered_map>
#include <vector>

#include "voxelrake/registration.hpp"

namespace voxelrake::cpu {

// One normal for each point: x, y, z and w = 1, or zeros if there is no clear normal.
Status find_normals(std::span<const Point4> points, const NormalConfig& config,
                    std::vector<Point4>& normals);

class GaussianMap {
public:
    explicit GaussianMap(const MapConfig& config);  // throws std::invalid_argument

    Status insert(std::span<const Point4> points, std::span<const Point4> normals,
                  const Pose& map_from_sensor);
    // Removes the voxels with their centre farther than `range` metres from `position`.
    void remove_far(const Vector3& position, double range);
    std::size_t size() const { return voxels_.size(); }

    Status align(std::span<const Point4> points, std::span<const Point4> normals,
                 const Pose& initial_guess, const RegistrationConfig& config,
                 RegistrationResult& result) const;

private:
    MapConfig config_;
    std::unordered_map<std::uint64_t, GaussianSums> voxels_;
};

}  // namespace voxelrake::cpu
