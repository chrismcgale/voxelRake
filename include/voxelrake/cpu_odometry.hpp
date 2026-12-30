#pragma once
// Reference odometry on one CPU thread. It gives the same bits as the device.
#include <memory>
#include <span>

#include "voxelrake/odometry_config.hpp"

namespace voxelrake::cpu {

class Odometry {
public:
    explicit Odometry(const OdometryConfig& config);  // throws std::invalid_argument
    ~Odometry();
    Odometry(Odometry&&) noexcept;
    Odometry& operator=(Odometry&&) noexcept;

    // times: seconds from the time of the scan, one for each point, or empty.
    // time: of the scan, seconds, from any fixed origin.
    Status run(std::span<const Point4> scan, std::span<const float> times, double time,
               OdometryResult& result);

    std::span<const Point4> points() const;  // at the reference time
    std::span<const Point4> normals() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace voxelrake::cpu
