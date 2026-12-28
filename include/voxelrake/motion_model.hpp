#pragma once
// Constant velocity between scans, on the host. Both odometry backends use this class.
#include "voxelrake/pose.hpp"

namespace voxelrake::detail {

// The motion during a scan as a table, because sin and cos on the device do not have the same bits
// as on the host. Between two entries the interpolation is linear: for a turn of 0.2 rad from the
// centre to the end, the error is below 1e-6 rad.
inline constexpr int kMotionSteps = 256;
struct MotionTable {
    struct Entry {
        float r[9], t[3];
    } entries[kMotionSteps + 1];  // from -span to +span seconds
};

class MotionModel {
public:
    bool started() const { return started_; }
    bool has_motion() const { return has_motion_; }  // from two scans that were aligned
    // Prediction for the time of a scan, in seconds. Until there are two scans, the sensor stands.
    Pose predict(double time) const {
        return normalized(pose_ * interpolate(motion_, elapsed(time) / motion_seconds_));
    }
    MotionTable table(double span) const;
    void update(const Pose& pose, double time, bool tracked);

private:
    double elapsed(double time) const { return started_ ? time - time_ : 0.0; }

    Pose pose_, motion_;
    double motion_seconds_ = 1.0;  // the time that motion_ takes
    double time_ = 0.0;
    bool started_ = false;
    bool has_motion_ = false;
};

}  // namespace voxelrake::detail
