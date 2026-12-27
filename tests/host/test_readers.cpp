#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "boreas.hpp"
#include "synthetic.hpp"

using namespace voxelrake;

namespace {

class TemporaryFile {
public:
    explicit TemporaryFile(const std::vector<float>& values, std::size_t extra_bytes = 0) {
        std::ofstream file(path_, std::ios::binary);
        file.write(reinterpret_cast<const char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(float)));
        for (std::size_t i = 0; i < extra_bytes; ++i) {
            file.put('x');
        }
    }
    ~TemporaryFile() { std::filesystem::remove(path_); }
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_ =
        std::filesystem::temp_directory_path() /
        ("scan_test_" + std::to_string(reinterpret_cast<std::uintptr_t>(this)) + ".bin");
};

}  // namespace

TEST_CASE("the Boreas reader keeps the position and the intensity") {
    const TemporaryFile file({1, 2, 3, 40, 5, 0.5F, -6, -7, -8, 90, 10, 0.6F});
    const io::BoreasScan scan = io::read_boreas_scan(file.path(), 10);
    REQUIRE(scan.points.size() == 2);
    CHECK(scan.points[1].x == -6);
    CHECK(scan.points[1].y == -7);
    CHECK(scan.points[1].z == -8);
    CHECK(scan.points[1].w == 90);
    CHECK(scan.suspicious == 0);
}

TEST_CASE("the Boreas reader refuses files with a bad size") {
    CHECK_THROWS_AS(io::read_boreas_scan(TemporaryFile({1, 2, 3}).path(), 10), std::runtime_error);
    CHECK_THROWS_AS(io::read_boreas_scan(TemporaryFile({1, 2, 3, 4, 5, 6}, 1).path(), 10),
                    std::runtime_error);
    const TemporaryFile three(std::vector<float>(18));
    CHECK_THROWS_AS(io::read_boreas_scan(three.path(), 2), std::runtime_error);
    CHECK(io::read_boreas_scan(three.path(), 3).points.size() == 3);
    CHECK(io::read_boreas_scan(TemporaryFile({}).path(), 3).points.empty());
}

TEST_CASE("the Boreas reader refuses a path that is not a file") {
    CHECK_THROWS_AS(io::read_boreas_scan("/does/not/exist.bin", 10), std::runtime_error);
    CHECK_THROWS_AS(io::read_boreas_scan(std::filesystem::temp_directory_path(), 10),
                    std::runtime_error);
}

TEST_CASE("the Boreas reader counts suspicious points") {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const TemporaryFile file({nan, 0, 0, 0, 0, 0, 5000, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0});
    const io::BoreasScan scan = io::read_boreas_scan(file.path(), 10);
    CHECK(scan.points.size() == 3);
    CHECK(scan.suspicious == 2);
}

TEST_CASE("the synthetic scan repeats and stays in its range") {
    const io::SyntheticScanConfig config{.azimuth_steps = 100};
    const auto a = io::make_synthetic_scan(config);
    const auto b = io::make_synthetic_scan(config);
    REQUIRE(a.size() > 5000);
    REQUIRE(a.size() == b.size());
    CHECK(std::memcmp(a.data(), b.data(), a.size() * sizeof(Point4)) == 0);
    CHECK(std::all_of(a.begin(), a.end(), [&](const Point4& p) {
        return std::hypot(p.x, p.y, p.z) < config.max_range + 1.0F && p.z > -2.5F;
    }));
}
