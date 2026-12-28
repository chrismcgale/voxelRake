#include "boreas.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace voxelrake::io {

static_assert(std::endian::native == std::endian::little, "the reader copies the file bytes");

BoreasScan read_boreas_scan(const std::filesystem::path& path, std::uint32_t max_points) {
    using Record = std::array<float, 6>;
    static_assert(sizeof(Record) == 24);

    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        throw std::runtime_error("the scan is not a regular file: " + path.string());
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file ? std::streamoff{file.tellg()} : -1;
    if (bytes < 0) {
        throw std::runtime_error("cannot open the scan: " + path.string());
    }
    if (bytes % static_cast<std::streamoff>(sizeof(Record)) != 0) {
        throw std::runtime_error("the scan size is not a multiple of 24 bytes: " + path.string());
    }
    const auto count = static_cast<std::uint64_t>(bytes) / sizeof(Record);
    if (count > max_points) {
        throw std::runtime_error("the scan has more points than the limit: " + path.string());
    }

    std::vector<Record> records(count);
    file.seekg(0);
    file.read(reinterpret_cast<char*>(records.data()), bytes);
    if (file.gcount() != bytes) {
        throw std::runtime_error("the scan is shorter than its size: " + path.string());
    }

    BoreasScan scan;
    scan.points.reserve(count);
    scan.times.reserve(count);
    for (const Record& r : records) {
        const float range = std::hypot(r[0], r[1], r[2]);
        scan.suspicious += !(range <= kMaxPlausibleRange);  // true for NaN also
        scan.points.push_back({r[0], r[1], r[2], r[3]});
        scan.times.push_back(r[5]);
    }
    return scan;
}

}  // namespace voxelrake::io
