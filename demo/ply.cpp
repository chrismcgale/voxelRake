#include "ply.hpp"

#include <bit>
#include <fstream>
#include <stdexcept>
#include <string>

using namespace voxelrake;

namespace {

static_assert(std::endian::native == std::endian::little);

std::ofstream open_ply(const std::filesystem::path& path, std::size_t vertices,
                       const std::string& properties) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("cannot write " + path.string());
    }
    file << "ply\nformat binary_little_endian 1.0\nelement vertex " << vertices << '\n'
         << "property float x\nproperty float y\nproperty float z\n"
         << properties << "end_header\n";
    return file;
}

template <class T>
void put(std::ofstream& file, const T& value) {
    file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void put_position(std::ofstream& file, const Point4& p) {
    put(file, p.x);
    put(file, p.y);
    put(file, p.z);
}

}  // namespace

void write_points_ply(const std::filesystem::path& path, std::span<const Point4> points) {
    std::ofstream file = open_ply(path, points.size(), "property float intensity\n");
    for (const Point4& p : points) {
        put_position(file, p);
        put(file, p.w);
    }
}

void write_voxels_ply(const std::filesystem::path& path, std::span<const Point4> centroids,
                      std::span<const std::uint32_t> counts, std::span<const std::uint64_t> keys,
                      std::uint32_t axis_bits) {
    std::ofstream file = open_ply(path, centroids.size(),
                                  "property uint count\nproperty int cx\nproperty int cy\n"
                                  "property int cz\n");
    for (std::size_t i = 0; i < centroids.size(); ++i) {
        put_position(file, centroids[i]);
        put(file, counts[i]);
        put(file, cell_of_key(keys[i], axis_bits));
    }
}

void write_labels_ply(const std::filesystem::path& path, std::span<const Point4> points,
                      std::span<const std::uint32_t> labels) {
    std::ofstream file = open_ply(path, points.size(), "property uint label\n");
    for (std::size_t i = 0; i < points.size(); ++i) {
        put_position(file, points[i]);
        put(file, labels[i]);
    }
}
