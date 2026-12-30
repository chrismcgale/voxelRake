#pragma once
// The library behind one interface, on the CPU or on the GPU.
#include <memory>
#include <span>
#include <vector>

#include "voxelrake/detection.hpp"
#include "voxelrake/mapper.hpp"
#include "voxelrake/odometry_config.hpp"

namespace voxelrake_ros {

class Engine {
public:
    virtual ~Engine() = default;
    virtual voxelrake::Status track(std::span<const voxelrake::Point4> scan,
                                    std::span<const float> times, double time,
                                    voxelrake::OdometryResult& result) = 0;
    // The filtered scan of the last call of track, at the time of the scan.
    virtual std::vector<voxelrake::Point4> points() = 0;
    virtual std::vector<voxelrake::Point4> normals() = 0;
    virtual voxelrake::Status detect(std::span<const voxelrake::Point4> scan,
                                     const voxelrake::DetectorConfig& config,
                                     std::vector<voxelrake::ObjectBox>& boxes) = 0;
    virtual voxelrake::Aligner aligner() = 0;
};

std::unique_ptr<Engine> make_cpu_engine(const voxelrake::OdometryConfig& config);
// Without CUDA in this build, it throws std::runtime_error.
std::unique_ptr<Engine> make_gpu_engine(const voxelrake::OdometryConfig& config,
                                        std::uint32_t max_points);

}  // namespace voxelrake_ros
