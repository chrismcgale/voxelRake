#include "voxelrake/device_aligner.hpp"

#include <map>

#include "voxelrake/gaussian_map.hpp"

namespace voxelrake {
namespace {

class State {
public:
    explicit State(const DeviceAlignerLimits& limits)
        : limits_(limits), points_(limits.max_points), normals_(limits.max_points) {}

    Status align(std::span<const CloudView> target, const CloudView& cloud,
                 const MapConfig& map_config, const RegistrationConfig& config,
                 RegistrationResult& result) {
        const auto key = std::pair(map_config.leaf, map_config.axis_bits);
        auto found = maps_.find(key);
        if (found == maps_.end()) {
            found =
                maps_.try_emplace(key, map_config, GaussianMapLimits{limits_.max_map_voxels}).first;
        }
        GaussianMap& map = found->second;
        Status status = map.clear(stream_.get());
        for (const CloudView& part : target) {
            status = status.ok() ? upload(part) : status;
            if (status.ok()) {
                status =
                    map.insert(points(part), normals(part), part.map_from_sensor, stream_.get());
            }
        }
        status = status.ok() ? upload(cloud) : status;
        return status.ok() ? map.align(points(cloud), normals(cloud), cloud.map_from_sensor, config,
                                       stream_.get(), result)
                           : status;
    }

private:
    DeviceSpan<const Point4> points(const CloudView& c) const {
        return points_.first(static_cast<std::uint32_t>(c.points.size()));
    }
    DeviceSpan<const Point4> normals(const CloudView& c) const {
        return normals_.first(static_cast<std::uint32_t>(c.normals.size()));
    }
    Status upload(const CloudView& c) {
        if (c.points.size() > limits_.max_points || c.points.size() != c.normals.size()) {
            return c.points.size() != c.normals.size()
                       ? Status::invalid_argument()
                       : Status::capacity(static_cast<std::uint32_t>(c.points.size()));
        }
        const std::size_t bytes = c.points.size() * sizeof(Point4);
        cudaError_t error = cudaSuccess;
        if (bytes != 0) {  // from pageable memory: the copy reads it before the call returns
            error = cudaMemcpyAsync(points_.data(), c.points.data(), bytes, cudaMemcpyHostToDevice,
                                    stream_.get());
            if (error == cudaSuccess) {
                error = cudaMemcpyAsync(normals_.data(), c.normals.data(), bytes,
                                        cudaMemcpyHostToDevice, stream_.get());
            }
        }
        return error == cudaSuccess ? Status::success() : Status::device(error);
    }

    DeviceAlignerLimits limits_;
    Stream stream_;
    DeviceBuffer<Point4> points_, normals_;
    std::map<std::pair<float, std::uint32_t>, GaussianMap> maps_;
};

}  // namespace

Aligner make_device_aligner(const DeviceAlignerLimits& limits) {
    return [state = std::make_shared<State>(limits)](
               std::span<const CloudView> target, const CloudView& cloud, const MapConfig& map,
               const RegistrationConfig& config, RegistrationResult& result) {
        return state->align(target, cloud, map, config, result);
    };
}

}  // namespace voxelrake
