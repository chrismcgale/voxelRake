#pragma once
// Reads the points and the times from the bytes of a sensor_msgs/PointCloud2. This header does not
// use ROS, so the tests of the library can include it.
//
// Field for the time of each point, the first that is present:
//   t, offset_time   uint32: nanoseconds from the time of the message (Ouster)
//   time             float32: seconds from the time of the message (Velodyne)
//   timestamp        float64: seconds or nanoseconds, absolute or from the time of the message
//                    (Hesai, RoboSense, Livox). Above 1e14 it is in nanoseconds, and above 1e8 it
//                    is absolute.
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "voxelrake/voxel_key.hpp"

namespace voxelrake_ros {

// The numbers of sensor_msgs/PointField.
enum class FieldType : std::uint8_t { kUint32 = 6, kFloat32 = 7, kFloat64 = 8 };

struct CloudField {
    std::string_view name;
    std::uint32_t offset;
    std::uint8_t type;
};

struct CloudBytes {
    std::vector<CloudField> fields;
    std::uint32_t width = 0, height = 0, point_step = 0, row_step = 0;
    bool big_endian = false;
    std::span<const std::uint8_t> data;
    double stamp = 0;  // of the message, seconds
};

struct Cloud {
    std::vector<voxelrake::Point4> points;
    std::vector<float> times;  // seconds from the stamp, or empty if there is no such field
};

// Returns an error text, or an empty string. The message is untrusted: the function checks all
// offsets before it reads.
inline std::string read_cloud(const CloudBytes& in, Cloud& out) {
    out.points.clear();
    out.times.clear();
    if (in.big_endian != (std::endian::native == std::endian::big)) {
        return "the byte order of the cloud is not the byte order of this computer";
    }
    const auto find = [&](std::string_view name, FieldType type) -> std::optional<std::uint32_t> {
        for (const CloudField& f : in.fields) {
            if (f.name == name && f.type == static_cast<std::uint8_t>(type)) {
                return f.offset;
            }
        }
        return std::nullopt;
    };
    const auto x = find("x", FieldType::kFloat32), y = find("y", FieldType::kFloat32),
               z = find("z", FieldType::kFloat32);
    if (!x || !y || !z) {
        return "the cloud has no float32 fields x, y and z";
    }
    const auto intensity = find("intensity", FieldType::kFloat32);
    auto nanoseconds = find("t", FieldType::kUint32);
    nanoseconds = nanoseconds ? nanoseconds : find("offset_time", FieldType::kUint32);
    const auto seconds = find("time", FieldType::kFloat32);
    const auto timestamp = find("timestamp", FieldType::kFloat64);

    const std::uint64_t step = in.point_step;
    const auto fits = [&](const std::optional<std::uint32_t>& offset, std::uint64_t size) {
        return !offset || *offset + size <= step;
    };
    if (!fits(x, 4) || !fits(y, 4) || !fits(z, 4) || !fits(intensity, 4) || !fits(nanoseconds, 4) ||
        !fits(seconds, 4) || !fits(timestamp, 8)) {
        return "a field of the cloud is outside of its point";
    }
    const std::uint64_t used = in.width * step;  // below 2^64
    if (in.width != 0 && in.height != 0 &&
        (in.row_step < used || in.data.size() < used ||
         (in.height - 1) > (in.data.size() - used) / in.row_step)) {
        return "the cloud has fewer bytes than its size needs";
    }

    const std::size_t count = static_cast<std::size_t>(in.width) * in.height;
    const bool has_times = nanoseconds || seconds || timestamp;
    out.points.reserve(count);
    out.times.reserve(has_times ? count : 0);
    for (std::uint64_t row = 0; row < in.height; ++row) {
        for (std::uint64_t column = 0; column < in.width; ++column) {
            const std::uint8_t* point = in.data.data() + row * in.row_step + column * step;
            const auto get = [&]<class T>(T value, std::uint32_t offset) {
                std::memcpy(&value, point + offset, sizeof(T));
                return value;
            };
            out.points.push_back({get(0.0F, *x), get(0.0F, *y), get(0.0F, *z),
                                  intensity ? get(0.0F, *intensity) : 0.0F});
            if (nanoseconds) {
                out.times.push_back(static_cast<float>(get(std::uint32_t{}, *nanoseconds) * 1e-9));
            } else if (seconds) {
                out.times.push_back(get(0.0F, *seconds));
            } else if (timestamp) {
                double t = get(0.0, *timestamp);
                t = std::abs(t) > 1e14 ? t * 1e-9 : t;
                out.times.push_back(static_cast<float>(std::abs(t) > 1e8 ? t - in.stamp : t));
            }
        }
    }
    return {};
}

}  // namespace voxelrake_ros
