#pragma once
// Arithmetic of the boxes for the host and the device, compiled without fused multiply-add.
#include <cmath>
#include <cstdint>

#include "voxelrake/boxes.hpp"

#if defined(__CUDACC__)
#define HOST_DEVICE_INLINE __host__ __device__ inline
#else
#define HOST_DEVICE_INLINE inline
#endif

namespace voxelrake::detail {

inline constexpr float kBoxSteps = 1024.0F;  // for each metre
inline constexpr std::uint32_t kAngleBits = 14;

// Cosine and sine of each direction, times 2^14. The host makes the table for both backends.
struct Directions {
    std::int32_t cosine[kBoxDirections];
    std::int32_t sine[kBoxDirections];
};
Directions make_directions();

struct Extent {
    std::int32_t min_u, max_u, min_v, max_v;
};
struct ClusterHeight {
    std::int32_t min_z, max_z, points;
};
inline constexpr Extent kEmptyExtent{INT32_MAX, INT32_MIN, INT32_MAX, INT32_MIN};
inline constexpr ClusterHeight kEmptyHeight{INT32_MAX, INT32_MIN, 0};

struct StepPoint {
    std::int32_t x, y, z;
};
struct PlanePoint {
    std::int32_t u, v;
};

HOST_DEVICE_INLINE bool usable(const Point4& p) {
    return fabsf(p.x) <= kMaxBoxPosition && fabsf(p.y) <= kMaxBoxPosition &&
           fabsf(p.z) <= kMaxBoxPosition;
}
HOST_DEVICE_INLINE StepPoint to_steps(const Point4& p) {
    return {static_cast<std::int32_t>(lrintf(p.x * kBoxSteps)),
            static_cast<std::int32_t>(lrintf(p.y * kBoxSteps)),
            static_cast<std::int32_t>(lrintf(p.z * kBoxSteps))};
}
HOST_DEVICE_INLINE PlanePoint rotate(const StepPoint& p, std::int32_t cosine, std::int32_t sine) {
    return {static_cast<std::int32_t>((std::int64_t{p.x} * cosine + std::int64_t{p.y} * sine) >>
                                      kAngleBits),
            static_cast<std::int32_t>((std::int64_t{p.y} * cosine - std::int64_t{p.x} * sine) >>
                                      kAngleBits)};
}
HOST_DEVICE_INLINE bool near_edge(const PlanePoint& p, const Extent& e, std::int32_t edge) {
    return e.max_u - p.u <= edge || p.u - e.min_u <= edge || e.max_v - p.v <= edge ||
           p.v - e.min_v <= edge;
}
// 0 for a cluster without points: the product of its limits does not fit in 64 bits.
HOST_DEVICE_INLINE std::int64_t area(const Extent& e) {
    if (e.max_u < e.min_u) {
        return 0;
    }
    return (std::int64_t{e.max_u} - e.min_u) * (std::int64_t{e.max_v} - e.min_v);
}

HOST_DEVICE_INLINE std::uint32_t best_direction(const Extent* extents,
                                                const std::uint32_t* edge_counts) {
    std::uint32_t best = 0;
    for (std::uint32_t k = 1; k < kBoxDirections; ++k) {
        if (edge_counts[k] > edge_counts[best] ||
            (edge_counts[k] == edge_counts[best] && area(extents[k]) < area(extents[best]))) {
            best = k;
        }
    }
    return best;
}

HOST_DEVICE_INLINE ObjectBox make_box(const Extent& e, const ClusterHeight& h, std::uint32_t k,
                                      std::int32_t cosine, std::int32_t sine) {
    if (h.points == 0) {
        return {};
    }
    constexpr double kMetres = 1.0 / 1024.0;
    constexpr double kUnit = 1.0 / 16384.0;
    constexpr double kQuarterTurn = 1.5707963267948966;
    const double u = (static_cast<double>(e.min_u) + e.max_u) * 0.5 * kMetres;
    const double v = (static_cast<double>(e.min_v) + e.max_v) * 0.5 * kMetres;
    const double c = cosine * kUnit;
    const double s = sine * kUnit;
    const auto size_u = static_cast<float>((static_cast<double>(e.max_u) - e.min_u) * kMetres);
    const auto size_v = static_cast<float>((static_cast<double>(e.max_v) - e.min_v) * kMetres);
    const double angle = kQuarterTurn * k / kBoxDirections;
    const bool long_u = size_u >= size_v;
    return {static_cast<float>(u * c - v * s),
            static_cast<float>(u * s + v * c),
            static_cast<float>((static_cast<double>(h.min_z) + h.max_z) * 0.5 * kMetres),
            long_u ? size_u : size_v,
            long_u ? size_v : size_u,
            static_cast<float>((static_cast<double>(h.max_z) - h.min_z) * kMetres),
            static_cast<float>(long_u ? angle : angle + kQuarterTurn),
            static_cast<std::uint32_t>(h.points)};
}

}  // namespace voxelrake::detail

#undef HOST_DEVICE_INLINE
