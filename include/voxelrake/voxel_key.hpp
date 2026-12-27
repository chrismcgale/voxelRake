#pragma once
// Voxel arithmetic. The host and the device compile the same functions, and get the same bits.
//
// Units and frames: positions are metres in the sensor frame (right-handed). The library does not
// transform points. The grid has its origin at the sensor origin: cell (0, 0, 0) covers [0, leaf)
// on each axis.
//
// Key layout, with b = axis_bits and biased cell c' = c + 2^(b-1):
//     key = z' << 2b | y' << b | x'
// A valid cell satisfies -2^(b-1) <= c < 2^(b-1), so the range is +-2^(b-1) * leaf on each axis.
// Points out of this range and points with NaN or infinity are rejected and counted. They never
// wrap into another voxel.
//
// Bit-exact sums: each point adds its offset in the cell as a 64-bit fixed-point number. Integer
// addition is associative, so the thread order and the input order do not change the centroid.
#include <cfloat>
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define HOST_DEVICE_INLINE __host__ __device__ inline
#else
#define HOST_DEVICE_INLINE inline
#endif

namespace voxelrake {

struct alignas(16) Point4 {
    float x, y, z;
    float w;  // the filter does not read this field; the Boreas reader puts the intensity here
};

inline constexpr std::uint32_t kMaxAxisBits = 21;
inline constexpr std::uint64_t kRejectedKey = ~std::uint64_t{0};
inline constexpr double kFixedPointScale = 16777216.0;  // 2^24 steps for each leaf

struct VoxelConfig {
    float leaf = 0.1F;                       // edge of one voxel, metres
    std::uint32_t axis_bits = kMaxAxisBits;  // fewer bits: smaller range, fewer sort passes
};

struct Cell {
    std::int32_t x, y, z;
};

enum class PointClass : std::uint8_t { kValid, kNonFinite, kOutOfRange };

struct KeyedPoint {
    std::uint64_t key;
    PointClass point_class;
};

HOST_DEVICE_INLINE bool is_valid(const VoxelConfig& config) {
    return config.leaf >= FLT_MIN && config.leaf <= FLT_MAX && config.axis_bits >= 1 &&
           config.axis_bits <= kMaxAxisBits;
}

// One bit more than the cell needs: rejected points must sort after each valid key.
HOST_DEVICE_INLINE std::uint32_t sort_bits(const VoxelConfig& config) {
    return 3 * config.axis_bits + 1;
}

HOST_DEVICE_INLINE bool is_finite(float value) { return fabsf(value) <= FLT_MAX; }

// The quotient is rounded to float before floor(), so 0.3F / 0.1F gives cell 3. A point nearer to a
// border than half a float step of the quotient can thus go to the cell above.
HOST_DEVICE_INLINE float cell_coordinate(float position, float leaf) {
    return floorf(position / leaf);
}

HOST_DEVICE_INLINE KeyedPoint make_key(const Point4& p, const VoxelConfig& config) {
    if (!is_finite(p.x) || !is_finite(p.y) || !is_finite(p.z)) {
        return {kRejectedKey, PointClass::kNonFinite};
    }
    const std::int32_t half = std::int32_t{1} << (config.axis_bits - 1);
    const float limit = static_cast<float>(half);  // exact, a power of two
    const float cx = cell_coordinate(p.x, config.leaf);
    const float cy = cell_coordinate(p.y, config.leaf);
    const float cz = cell_coordinate(p.z, config.leaf);
    // Compare as float: the conversion of a large float to an integer is undefined.
    if (!(cx >= -limit && cx < limit && cy >= -limit && cy < limit && cz >= -limit && cz < limit)) {
        return {kRejectedKey, PointClass::kOutOfRange};
    }
    const auto ux = static_cast<std::uint64_t>(static_cast<std::int32_t>(cx) + half);
    const auto uy = static_cast<std::uint64_t>(static_cast<std::int32_t>(cy) + half);
    const auto uz = static_cast<std::uint64_t>(static_cast<std::int32_t>(cz) + half);
    return {uz << (2 * config.axis_bits) | uy << config.axis_bits | ux, PointClass::kValid};
}

HOST_DEVICE_INLINE Cell cell_of_key(std::uint64_t key, std::uint32_t axis_bits) {
    const std::uint64_t mask = (std::uint64_t{1} << axis_bits) - 1;
    const std::int32_t half = std::int32_t{1} << (axis_bits - 1);
    return {static_cast<std::int32_t>(key & mask) - half,
            static_cast<std::int32_t>((key >> axis_bits) & mask) - half,
            static_cast<std::int32_t>((key >> (2 * axis_bits)) & mask) - half};
}

// round((p / leaf - cell) * 2^24). No step has the form a * b + c, so a compiler cannot fuse two
// roundings into one and make the host and the device different.
HOST_DEVICE_INLINE std::int64_t fixed_offset(float position, float leaf, std::int32_t cell) {
    const double quotient = static_cast<double>(position) / static_cast<double>(leaf);
    const double offset = quotient - static_cast<double>(cell);
    return llrint(offset * kFixedPointScale);
}

HOST_DEVICE_INLINE float centroid_coordinate(std::int64_t offset_sum, std::uint32_t count,
                                             std::int32_t cell, float leaf) {
    const double mean =
        static_cast<double>(offset_sum) / (static_cast<double>(count) * kFixedPointScale);
    return static_cast<float>((static_cast<double>(cell) + mean) * static_cast<double>(leaf));
}

}  // namespace voxelrake

#undef HOST_DEVICE_INLINE
