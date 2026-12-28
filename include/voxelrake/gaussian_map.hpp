#pragma once
// Normals, a map of Gaussian voxels, and the alignment of a scan to the map, on the device.
// See registration.hpp for the method.
#include "voxelrake/buffer.hpp"
#include "voxelrake/neighbour_grid.hpp"
#include "voxelrake/registration.hpp"

namespace voxelrake {

class NormalFinder {
public:
    explicit NormalFinder(std::uint32_t max_points);

    // Puts the work on the stream and returns before it ends.
    Status run(DeviceSpan<const Point4> points, const NormalConfig& config,
               cudaStream_t stream) noexcept;
    // One for each input point: x, y, z and w = 1, or zeros if there is no clear normal.
    DeviceSpan<const Point4> normals() const { return normals_.first(points_); }

private:
    std::uint32_t max_points_;
    std::uint32_t points_ = 0;
    NeighbourGrid grid_;
    DeviceBuffer<Point4> normals_;
};

struct GaussianMapLimits {
    std::uint32_t max_voxels;  // 350 to 700 bytes of device memory for each voxel
};

namespace detail {
struct MapView {
    std::uint64_t* keys;  // of each slot; kRejectedKey: empty
    GaussianSums* sums;
    std::uint32_t slot_mask;
    MapConfig config;
};
}  // namespace detail

// Hash table with open addressing, at most half full. No function allocates in the frame loop.
class GaussianMap {
public:
    GaussianMap(const MapConfig& config, const GaussianMapLimits& limits);

    // kCapacity: the map does not change. `required` is then only a lower bound.
    Status insert(DeviceSpan<const Point4> points, DeviceSpan<const Point4> normals,
                  const Pose& map_from_sensor, cudaStream_t stream) noexcept;
    // Removes the voxels with their centre farther than `range` metres from `position`.
    Status remove_far(const Vector3& position, double range, cudaStream_t stream) noexcept;
    Status clear(cudaStream_t stream) noexcept;
    std::uint32_t size() const { return voxels_; }

    // Finds the pose that aligns the points with the map, and waits for the result.
    Status align(DeviceSpan<const Point4> points, DeviceSpan<const Point4> normals,
                 const Pose& initial_guess, const RegistrationConfig& config, cudaStream_t stream,
                 RegistrationResult& result) noexcept;

private:
    detail::MapView view() const;
    Status copy_near(const Vector3& position, double range, cudaStream_t stream) noexcept;

    MapConfig config_;
    GaussianMapLimits limits_;
    std::uint32_t slot_count_;
    std::uint32_t voxels_ = 0;
    bool ready_ = false;  // the table is initialized
    DeviceBuffer<std::uint64_t> keys_, spare_keys_;
    DeviceBuffer<GaussianSums> sums_, spare_sums_;
    DeviceBuffer<std::uint32_t> device_count_;
    DeviceBuffer<std::int64_t> equations_;
    PinnedBuffer<std::uint32_t> host_count_;
    PinnedBuffer<std::int64_t> host_equations_;
};

}  // namespace voxelrake
