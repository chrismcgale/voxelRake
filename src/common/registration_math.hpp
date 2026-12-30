#pragma once
// Arithmetic of the registration for the host and the device, compiled without fused multiply-add.
// It uses only operations that IEEE 754 rounds exactly (+ - * / sqrt), because sin, cos and acos
// have different results in the host library and in CUDA.
#include <cmath>
#include <cstdint>
#include <utility>

#include "voxelrake/registration.hpp"

#if defined(__CUDACC__)
#define HOST_DEVICE_INLINE __host__ __device__ inline
#else
#define HOST_DEVICE_INLINE inline
#endif

namespace voxelrake::detail {

// --- Normals

inline constexpr float kNormalSteps = 4096.0F;  // for each metre

struct Spread {  // sums over the neighbours, relative to the point, in steps of 1/4096 m
    std::int64_t n, x, y, z, xx, xy, xz, yy, yz, zz;
};

HOST_DEVICE_INLINE void add_neighbour(Spread& s, const Point4& p, const Point4& neighbour) {
    const std::int64_t x = llrintf((neighbour.x - p.x) * kNormalSteps);
    const std::int64_t y = llrintf((neighbour.y - p.y) * kNormalSteps);
    const std::int64_t z = llrintf((neighbour.z - p.z) * kNormalSteps);
    ++s.n;
    s.x += x;
    s.y += y;
    s.z += z;
    s.xx += x * x;
    s.xy += x * y;
    s.xz += x * z;
    s.yy += y * y;
    s.yz += y * z;
    s.zz += z * z;
}

// One Jacobi rotation that makes a[p][q] zero.
HOST_DEVICE_INLINE void jacobi_rotation(float a[3][3], float v[3][3], int p, int q) {
    if (a[p][q] == 0.0F) {
        return;
    }
    const float theta = (a[q][q] - a[p][p]) / (2.0F * a[p][q]);
    const float t = (theta < 0 ? -1.0F : 1.0F) / (fabsf(theta) + sqrtf(theta * theta + 1.0F));
    const float c = 1.0F / sqrtf(t * t + 1.0F);
    const float s = t * c;
    for (int k = 0; k < 3; ++k) {
        const float kp = a[k][p];
        const float kq = a[k][q];
        a[k][p] = c * kp - s * kq;
        a[k][q] = s * kp + c * kq;
    }
    for (int k = 0; k < 3; ++k) {
        const float pk = a[p][k];
        const float qk = a[q][k];
        a[p][k] = c * pk - s * qk;
        a[q][k] = s * pk + c * qk;
    }
    for (int k = 0; k < 3; ++k) {
        const float kp = v[k][p];
        const float kq = v[k][q];
        v[k][p] = c * kp - s * kq;
        v[k][q] = s * kp + c * kq;
    }
    a[p][q] = a[q][p] = 0.0F;
}

// Unit normal with w = 1, or zeros if the neighbours have no clear normal. The sign has no meaning.
HOST_DEVICE_INLINE Point4 normal_of(const Spread& s, const NormalConfig& config) {
    if (s.n < static_cast<std::int64_t>(config.min_neighbours)) {
        return {0, 0, 0, 0};
    }
    const auto n = static_cast<double>(s.n);
    const double scale =
        1.0 / (static_cast<double>(kNormalSteps) * static_cast<double>(kNormalSteps));
    const auto covariance = [&](std::int64_t ab, std::int64_t a, std::int64_t b) {
        const double mean_product = static_cast<double>(a) / n * (static_cast<double>(b) / n);
        return static_cast<float>((static_cast<double>(ab) / n - mean_product) * scale);
    };
    float a[3][3];
    a[0][0] = covariance(s.xx, s.x, s.x);
    a[1][1] = covariance(s.yy, s.y, s.y);
    a[2][2] = covariance(s.zz, s.z, s.z);
    a[0][1] = a[1][0] = covariance(s.xy, s.x, s.y);
    a[0][2] = a[2][0] = covariance(s.xz, s.x, s.z);
    a[1][2] = a[2][1] = covariance(s.yz, s.y, s.z);
    float v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int sweep = 0; sweep < 5; ++sweep) {  // the convergence is quadratic; 5 is sufficient
        jacobi_rotation(a, v, 0, 1);
        jacobi_rotation(a, v, 0, 2);
        jacobi_rotation(a, v, 1, 2);
    }
    int low = 0;
    int high = 0;
    for (int k = 1; k < 3; ++k) {
        low = a[k][k] < a[low][low] ? k : low;
        high = a[k][k] >= a[high][high] ? k : high;
    }
    const int middle = 3 - low - high;
    if (low == high || !(a[middle][middle] > config.min_spread * a[high][high])) {
        return {0, 0, 0, 0};
    }
    return {v[0][low], v[1][low], v[2][low], 1.0F};
}

// --- Gaussian voxels

struct Symmetric3 {
    float xx, xy, xz, yy, yz, zz;
};

// 1 - (1 - kFlat) n n^T, or the identity without a normal.
HOST_DEVICE_INLINE Symmetric3 flat_covariance(const Point4& normal) {
    const float s = normal.w != 0.0F ? 1.0F - kFlat : 0.0F;
    return {1.0F - s * normal.x * normal.x, -s * normal.x * normal.y,
            -s * normal.x * normal.z,       1.0F - s * normal.y * normal.y,
            -s * normal.y * normal.z,       1.0F - s * normal.z * normal.z};
}

inline constexpr double kOffsetSteps = 1048576.0;         // 2^20 for each leaf
inline constexpr float kCovarianceSteps = 1073741824.0F;  // 2^30

struct Transform {  // Pose for the device
    float r[9];
    double t[3];
};
HOST_DEVICE_INLINE Point4 rotate(const Transform& pose, const Point4& p) {
    const float* r = pose.r;
    return {r[0] * p.x + r[1] * p.y + r[2] * p.z, r[3] * p.x + r[4] * p.y + r[5] * p.z,
            r[6] * p.x + r[7] * p.y + r[8] * p.z, p.w};
}

HOST_DEVICE_INLINE bool in_registration_range(const Point4& p) {
    return p.x * p.x + p.y * p.y + p.z * p.z <= kMaxRegistrationRange * kMaxRegistrationRange;
}

struct MapPoint {
    std::uint64_t key;  // kRejectedKey: out of the map range
    double offset[3];   // 0 to 1, position in the voxel
};
// `rotated` is relative to the sensor. The sum with the translation is in double, so a map can be
// far from its origin without a loss of accuracy.
HOST_DEVICE_INLINE MapPoint locate(const Point4& rotated, const double t[3],
                                   const MapConfig& config) {
    MapPoint out{kRejectedKey, {0, 0, 0}};
    const float p[3] = {rotated.x, rotated.y, rotated.z};
    const std::int64_t half = std::int64_t{1} << (config.axis_bits - 1);
    std::uint64_t key = 0;
    for (int k = 2; k >= 0; --k) {
        const double position =
            (static_cast<double>(p[k]) + t[k]) / static_cast<double>(config.leaf);
        const double cell = floor(position);
        if (!(cell >= static_cast<double>(-half) && cell < static_cast<double>(half))) {
            return out;
        }
        out.offset[k] = position - cell;
        key = key << config.axis_bits |
              static_cast<std::uint64_t>(static_cast<std::int64_t>(cell) + half);
    }
    out.key = key;
    return out;
}

// The voxel on the other side of the border number `rank`: 0 is the nearest border of the voxel
// that contains the point, 2 is the third nearest. Of two equal distances, x comes before y before
// z.
HOST_DEVICE_INLINE std::uint64_t adjacent_key(const MapPoint& where, int rank,
                                              const MapConfig& config) {
    if (where.key == kRejectedKey) {
        return kRejectedKey;
    }
    double distance[3];
    for (int k = 0; k < 3; ++k) {
        distance[k] = where.offset[k] < 0.5 ? where.offset[k] : 1.0 - where.offset[k];
    }
    int axis = 0;
    for (int k = 0; k < 3; ++k) {
        int before = 0;
        for (int j = 0; j < 3; ++j) {
            before += distance[j] < distance[k] || (distance[j] == distance[k] && j < k) ? 1 : 0;
        }
        axis = before == rank ? k : axis;
    }
    const std::uint32_t shift = static_cast<std::uint32_t>(axis) * config.axis_bits;
    const std::uint64_t last = (std::uint64_t{1} << config.axis_bits) - 1;
    const std::uint64_t cell = where.key >> shift & last;
    const bool down = where.offset[axis] < 0.5;
    if (cell == (down ? 0 : last)) {
        return kRejectedKey;  // out of the map range
    }
    const std::uint64_t step = std::uint64_t{1} << shift;
    return down ? where.key - step : where.key + step;
}

HOST_DEVICE_INLINE GaussianSums point_gaussian(const MapPoint& where, const Symmetric3& c) {
    const auto fixed = [](float value) { return llrintf(value * kCovarianceSteps); };
    return {1,
            llrint(where.offset[0] * kOffsetSteps),
            llrint(where.offset[1] * kOffsetSteps),
            llrint(where.offset[2] * kOffsetSteps),
            fixed(c.xx),
            fixed(c.xy),
            fixed(c.xz),
            fixed(c.yy),
            fixed(c.yz),
            fixed(c.zz)};
}

HOST_DEVICE_INLINE void add(GaussianSums& sum, const GaussianSums& g) {
    sum.n += g.n;
    sum.x += g.x;
    sum.y += g.y;
    sum.z += g.z;
    sum.xx += g.xx;
    sum.xy += g.xy;
    sum.xz += g.xz;
    sum.yy += g.yy;
    sum.yz += g.yz;
    sum.zz += g.zz;
}

HOST_DEVICE_INLINE bool is_near(std::uint64_t key, const double position[3], double squared_range,
                                const MapConfig& config) {
    const Cell cell = cell_of_key(key, config.axis_bits);
    const auto leaf = static_cast<double>(config.leaf);
    const double dx = (static_cast<double>(cell.x) + 0.5) * leaf - position[0];
    const double dy = (static_cast<double>(cell.y) + 0.5) * leaf - position[1];
    const double dz = (static_cast<double>(cell.z) + 0.5) * leaf - position[2];
    return dx * dx + dy * dy + dz * dz <= squared_range;
}

// Mean position of a voxel relative to the sensor.
HOST_DEVICE_INLINE Point4 relative_mean(const GaussianSums& g, std::uint64_t key, const double t[3],
                                        const MapConfig& config) {
    const Cell cell = cell_of_key(key, config.axis_bits);
    const double scale = 1.0 / (static_cast<double>(g.n) * kOffsetSteps);
    const auto coordinate = [&](std::int32_t c, std::int64_t sum, double origin) {
        const double position = static_cast<double>(c) + static_cast<double>(sum) * scale;
        return static_cast<float>(position * static_cast<double>(config.leaf) - origin);
    };
    return {coordinate(cell.x, g.x, t[0]), coordinate(cell.y, g.y, t[1]),
            coordinate(cell.z, g.z, t[2]), 1.0F};
}

HOST_DEVICE_INLINE Symmetric3 mean_covariance(const GaussianSums& g) {
    const double scale = 1.0 / (static_cast<double>(g.n) * static_cast<double>(kCovarianceSteps));
    const auto value = [&](std::int64_t sum) {
        return static_cast<float>(static_cast<double>(sum) * scale);
    };
    return {value(g.xx), value(g.xy), value(g.xz), value(g.yy), value(g.yz), value(g.zz)};
}

// --- Normal equations

inline constexpr std::uint32_t kEquationTerms = 29;  // 21 of H, 6 of b, the cost, the matches
inline constexpr float kEquationSteps = 65536.0F;    // 2^16

// The largest term is range^2 / (2 kFlat) = 2^25. With 2^16 steps and 2^21 points, a sum stays
// below 2^62.
struct NormalEquations {
    std::int64_t terms[kEquationTerms];
};

// Error d = mean - q, and its derivatives for a small turn w around the sensor and a small shift v:
// dd = [q]x w - v. The matrix [q]x is the cross product with q.
HOST_DEVICE_INLINE NormalEquations point_equations(const Point4& q, const Point4& mean,
                                                   const Symmetric3& map, const Symmetric3& own,
                                                   float kernel) {
    const float xx = map.xx + own.xx, xy = map.xy + own.xy, xz = map.xz + own.xz;
    const float yy = map.yy + own.yy, yz = map.yz + own.yz, zz = map.zz + own.zz;
    // Inverse of the symmetric matrix by its cofactors.
    const float cxx = yy * zz - yz * yz, cxy = xz * yz - xy * zz, cxz = xy * yz - xz * yy;
    const float determinant = xx * cxx + xy * cxy + xz * cxz;
    const float inverse = 1.0F / determinant;
    const float m[3][3] = {
        {cxx * inverse, cxy * inverse, cxz * inverse},
        {cxy * inverse, (xx * zz - xz * xz) * inverse, (xy * xz - xx * yz) * inverse},
        {cxz * inverse, (xy * xz - xx * yz) * inverse, (xx * yy - xy * xy) * inverse}};
    const float d[3] = {mean.x - q.x, mean.y - q.y, mean.z - q.z};
    float md[3];
    for (int i = 0; i < 3; ++i) {
        md[i] = m[i][0] * d[0] + m[i][1] * d[1] + m[i][2] * d[2];
    }
    const float error = d[0] * md[0] + d[1] * md[1] + d[2] * md[2];
    const float root = kernel / (kernel + error);
    const float weight = root * root;
    // Columns of the derivative: [q]x for w, and -1 for v.
    const float j[3][6] = {
        {0, -q.z, q.y, -1, 0, 0}, {q.z, 0, -q.x, 0, -1, 0}, {-q.y, q.x, 0, 0, 0, -1}};
    float wmj[3][6];
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 6; ++k) {
            wmj[i][k] = weight * (m[i][0] * j[0][k] + m[i][1] * j[1][k] + m[i][2] * j[2][k]);
        }
    }
    NormalEquations out;
    int term = 0;
    const auto put = [&](float value) { out.terms[term++] = llrintf(value * kEquationSteps); };
    for (int a = 0; a < 6; ++a) {
        for (int b = a; b < 6; ++b) {
            put(j[0][a] * wmj[0][b] + j[1][a] * wmj[1][b] + j[2][a] * wmj[2][b]);
        }
    }
    for (int a = 0; a < 6; ++a) {
        put(wmj[0][a] * d[0] + wmj[1][a] * d[1] + wmj[2][a] * d[2]);
    }
    put(error * root);  // Geman-McClure cost: 0 for no error, at most `kernel`
    out.terms[term] = 1;
    return out;
}

// Host only: both backends call the same compiled functions.
Transform to_transform(const Pose& pose);
// Solves the equations and moves the pose. False: the equations have no unique solution.
bool gauss_newton_step(const NormalEquations& equations, Pose& pose, Twist& step);
bool is_small(const Twist& step, const RegistrationConfig& config);
// Uses the sums of one iteration. False: stop.
bool next_iteration(const NormalEquations& equations, std::uint32_t points,
                    const RegistrationConfig& config, RegistrationResult& result);

}  // namespace voxelrake::detail

#undef HOST_DEVICE_INLINE
