#pragma once
// Arithmetic of the ground fit for the host and the device.
//
// The files that include this header are compiled without fused multiply-add (-ffp-contract=off,
// --fmad=false). Each float operation then rounds in the same way on the host and on the device.
#include <cmath>
#include <cstdint>

#include "voxelrake/ground.hpp"

#if defined(__CUDACC__)
#define HOST_DEVICE_INLINE __host__ __device__ inline
#else
#define HOST_DEVICE_INLINE inline
#endif

namespace voxelrake::detail {

inline constexpr std::uint32_t kDrawAttempts = 8;
inline constexpr float kStepsPerMetre = 1024.0F;  // a power of two: the product is exact

struct Candidate {
    float nx, ny, nz, d;
    std::int32_t score;
    std::uint32_t valid;
};

// Sums over the ground points, in steps of 1/1024 m. |x| <= 2^19 steps, so a product is below 2^38
// and 2^25 points cannot overflow a sum.
struct Moments {
    std::int64_t n, x, y, z, xx, xy, yy, xz, yz;
};

// Finalizer of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014). The random number depends only on
// its index, so the threads need no shared state.
HOST_DEVICE_INLINE std::uint64_t random_bits(std::uint64_t index) {
    std::uint64_t z = (index + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

HOST_DEVICE_INLINE bool in_fit_range(const Point4& p, float max_range) {
    // The comparison is false for NaN and infinity.
    return p.x * p.x + p.y * p.y <= max_range * max_range && fabsf(p.z) <= max_range;
}

HOST_DEVICE_INLINE float height_above(const GroundPlane& plane, const Point4& p) {
    return plane.nx * p.x + plane.ny * p.y + plane.nz * p.z + plane.d;
}

// The point number `corner` (0 to 2) of a hypothesis, or false if no draw is in the fit range.
HOST_DEVICE_INLINE bool draw_point(const Point4* points, std::uint32_t n,
                                   const GroundConfig& config, std::uint32_t hypothesis,
                                   std::uint32_t corner, Point4& out) {
    for (std::uint32_t attempt = 0; attempt < kDrawAttempts; ++attempt) {
        const std::uint64_t index = std::uint64_t{config.seed} << 32 |
                                    std::uint64_t{hypothesis} << 8 | corner << 4 | attempt;
        out = points[(random_bits(index) >> 32) * n >> 32];
        if (in_fit_range(out, config.max_range)) {
            return true;
        }
    }
    return false;
}

HOST_DEVICE_INLINE Candidate make_candidate(const Point4* points, std::uint32_t n,
                                            const GroundConfig& config, std::uint32_t hypothesis) {
    Candidate out{0, 0, 0, 0, 0, 0};
    Point4 a, b, c;
    if (!draw_point(points, n, config, hypothesis, 0, a) ||
        !draw_point(points, n, config, hypothesis, 1, b) ||
        !draw_point(points, n, config, hypothesis, 2, c)) {
        return out;
    }
    const float ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
    const float vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
    const float cx = uy * vz - uz * vy;
    const float cy = uz * vx - ux * vz;
    const float cz = ux * vy - uy * vx;
    const float length = sqrtf(cx * cx + cy * cy + cz * cz);
    // A small triangle gives a bad direction; its area is length / 2.
    if (!(length > 0.01F) || !(fabsf(cz) >= config.min_normal_z * length)) {
        return out;
    }
    const float scale = (cz < 0 ? -1.0F : 1.0F) / length;
    out.nx = cx * scale;
    out.ny = cy * scale;
    out.nz = cz * scale;
    out.d = -(out.nx * a.x + out.ny * a.y + out.nz * a.z);
    out.valid = 1;
    return out;
}

// +1 in the ground layer, -1 below it.
HOST_DEVICE_INLINE std::int32_t score_point(const Point4& p, const Candidate& c,
                                            const GroundConfig& config) {
    if (!in_fit_range(p, config.max_range)) {
        return 0;
    }
    const float height = c.nx * p.x + c.ny * p.y + c.nz * p.z + c.d;
    return height < -config.tolerance ? -1 : height <= config.tolerance ? 1 : 0;
}

HOST_DEVICE_INLINE std::uint32_t score_index(std::uint32_t j, std::uint32_t count,
                                             std::uint32_t n) {
    return static_cast<std::uint32_t>(std::uint64_t{j} * n / count);
}

HOST_DEVICE_INLINE Moments point_moments(const Point4& p, const GroundPlane& plane,
                                         const GroundConfig& config) {
    if (!in_fit_range(p, config.max_range) ||
        !(fabsf(height_above(plane, p)) <= config.tolerance)) {
        return {};
    }
    const std::int64_t x = llrintf(p.x * kStepsPerMetre);
    const std::int64_t y = llrintf(p.y * kStepsPerMetre);
    const std::int64_t z = llrintf(p.z * kStepsPerMetre);
    return {1, x, y, z, x * x, x * y, y * y, x * z, y * z};
}

HOST_DEVICE_INLINE bool keep_height(const Point4& p, const GroundPlane& plane, float min_height,
                                    float max_height) {
    const float height = height_above(plane, p);
    return height > min_height && height < max_height;
}

// Host only: both backends call the same compiled functions.
// The best score, then the smallest index. No valid candidate: inliers = 0.
GroundPlane best_candidate(const Candidate* candidates, std::uint32_t count);
// Least squares for z = a x + b y + c. It returns false if the points do not define a plane, or if
// the plane has too much tilt. `plane` then keeps its value.
bool solve_plane(const Moments& moments, const GroundConfig& config, GroundPlane& plane);

}  // namespace voxelrake::detail

#undef HOST_DEVICE_INLINE
