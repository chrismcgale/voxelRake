#include "voxelrake/pose.hpp"

#include <algorithm>

namespace voxelrake {
namespace {

using Matrix = std::array<double, 9>;

Matrix multiply(const Matrix& a, const Matrix& b) {
    Matrix out{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                out[3 * i + j] += a[3 * i + k] * b[3 * k + j];
            }
        }
    }
    return out;
}

Vector3 multiply(const Matrix& m, const Vector3& v) {
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}

double length(const Vector3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

}  // namespace

Vector3 rotate(const Pose& pose, const Vector3& p) { return multiply(pose.rotation, p); }

Vector3 transform(const Pose& pose, const Vector3& p) {
    const Vector3 r = rotate(pose, p);
    const Vector3& t = pose.translation;
    return {r[0] + t[0], r[1] + t[1], r[2] + t[2]};
}

Pose operator*(const Pose& a, const Pose& b) {
    return {multiply(a.rotation, b.rotation), transform(a, b.translation)};
}

Pose inverse(const Pose& pose) {
    const Matrix& r = pose.rotation;
    const Matrix transposed{r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]};
    const Vector3 t = multiply(transposed, pose.translation);
    return {transposed, {-t[0], -t[1], -t[2]}};
}

Matrix exp_rotation(const Vector3& w) {
    const double angle = length(w);
    // The series avoids 0 / 0. At this limit, its error is below the rounding of double.
    const bool small = angle < 1e-4;
    const double a = small ? 1.0 - angle * angle / 6.0 : std::sin(angle) / angle;
    const double b = small ? 0.5 - angle * angle / 24.0 : (1.0 - std::cos(angle)) / (angle * angle);
    const auto [x, y, z] = w;
    return {1 - b * (y * y + z * z), b * x * y - a * z,       b * x * z + a * y,
            b * x * y + a * z,       1 - b * (x * x + z * z), b * y * z - a * x,
            b * x * z - a * y,       b * y * z + a * x,       1 - b * (x * x + y * y)};
}

Vector3 log_rotation(const Matrix& r) {
    const Vector3 axis{r[7] - r[5], r[2] - r[6], r[3] - r[1]};  // 2 sin(angle) * axis
    const double sine = 0.5 * length(axis);
    const double cosine = 0.5 * (r[0] + r[4] + r[8] - 1.0);
    const double angle = std::atan2(sine, cosine);
    if (sine > 1e-8) {
        const double scale = angle / (2.0 * sine);
        return {scale * axis[0], scale * axis[1], scale * axis[2]};
    }
    if (cosine > 0) {
        return {0.5 * axis[0], 0.5 * axis[1], 0.5 * axis[2]};
    }
    // Half a turn: r = 2 a a^T - 1. Take the column with the largest diagonal value.
    const int k = r[0] >= r[4] && r[0] >= r[8] ? 0 : r[4] >= r[8] ? 1 : 2;
    Vector3 a{};
    a[k] = std::sqrt(std::max(0.0, 0.5 * (r[4 * k] + 1.0)));
    for (int i = 0; i < 3; ++i) {
        a[i] = i == k ? a[k] : 0.5 * r[3 * i + k] / a[k];
    }
    return {angle * a[0], angle * a[1], angle * a[2]};
}

Pose interpolate(const Pose& pose, double s) {
    Vector3 w = log_rotation(pose.rotation);
    for (double& value : w) {
        value *= s;
    }
    const Vector3& t = pose.translation;
    return {exp_rotation(w), {s * t[0], s * t[1], s * t[2]}};
}

Pose normalized(const Pose& pose) {
    const Matrix& r = pose.rotation;
    Vector3 x{r[0], r[1], r[2]};
    Vector3 y{r[3], r[4], r[5]};
    const double nx = length(x);
    x = {x[0] / nx, x[1] / nx, x[2] / nx};
    const double dot = x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    y = {y[0] - dot * x[0], y[1] - dot * x[1], y[2] - dot * x[2]};
    const double ny = length(y);
    y = {y[0] / ny, y[1] / ny, y[2] / ny};
    return {{x[0], x[1], x[2], y[0], y[1], y[2], x[1] * y[2] - x[2] * y[1],
             x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]},
            pose.translation};
}

}  // namespace voxelrake
