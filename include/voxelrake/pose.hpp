#pragma once
// Rigid motion on the host, in double precision.
#include <array>
#include <cmath>

namespace voxelrake {

using Vector3 = std::array<double, 3>;

// Maps a point p of frame b to frame a: rotation * p + translation. The name of a variable
// says the frames, for example map_from_sensor.
struct Pose {
    std::array<double, 9> rotation{1, 0, 0, 0, 1, 0, 0, 0, 1};  // rows
    Vector3 translation{0, 0, 0};                               // metres
};

// Rotation vector (radians) and translation (metres).
struct Twist {
    Vector3 rotation{0, 0, 0};
    Vector3 translation{0, 0, 0};
};

Vector3 rotate(const Pose& pose, const Vector3& p);
Vector3 transform(const Pose& pose, const Vector3& p);
Pose operator*(const Pose& a, const Pose& b);
Pose inverse(const Pose& pose);

// Rodrigues formula and its inverse. The rotation angle of log_rotation is 0 to pi.
std::array<double, 9> exp_rotation(const Vector3& w);
Vector3 log_rotation(const std::array<double, 9>& r);

// The part `s` of a motion with constant velocity: s = 0 gives the identity, s = 1 gives `pose`.
// Rotation and translation are scaled separately, as for a sensor that turns and moves at constant
// rates in the fixed frame.
Pose interpolate(const Pose& pose, double s);

// Removes the rounding errors that many products add: the rows are orthogonal and of length 1.
Pose normalized(const Pose& pose);

}  // namespace voxelrake
