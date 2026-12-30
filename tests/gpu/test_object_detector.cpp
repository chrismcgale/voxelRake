#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstring>

#include "device_util.hpp"
#include "synthetic.hpp"
#include "voxelrake/cpu_object_detector.hpp"
#include "voxelrake/object_detector.hpp"

using namespace voxelrake;

namespace {

template <class T>
bool same_bits(std::span<const T> a, std::span<const T> b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}

void check_detector(ObjectDetector& detector, const std::vector<Point4>& scan,
                    const DetectorConfig& config) {
    const Stream stream;
    const auto points = to_device(scan);
    DetectionStats stats;
    REQUIRE(detector.run(points.span(), config, stream.get(), stats).ok());
    cpu::ObjectDetector reference;
    DetectionStats expected;
    REQUIRE(reference.run(scan, config, expected).ok());
    CHECK(std::memcmp(&stats.voxels, &expected.voxels, sizeof(VoxelStats)) == 0);
    CHECK(std::memcmp(&stats.ground, &expected.ground, sizeof(GroundPlane)) == 0);
    CHECK(std::memcmp(&stats.patches, &expected.patches, sizeof(GroundPatches)) == 0);
    CHECK(stats.object_points == expected.object_points);
    CHECK(stats.clusters.pairs == expected.clusters.pairs);
    CHECK(stats.clusters.clusters == expected.clusters.clusters);
    CHECK(same_bits(detector.boxes(), reference.boxes()));
    const auto labels = to_host(detector.labels());
    CHECK(same_bits(std::span<const std::uint32_t>(labels), reference.labels()));
    const auto object_points = to_host(detector.object_points());
    CHECK(same_bits(std::span<const Point4>(object_points), reference.object_points()));
}

}  // namespace

TEST_CASE("the detector gives the same bits as the CPU reference") {
    auto scan = io::make_synthetic_scan({});
    const auto n = static_cast<std::uint32_t>(scan.size());
    ObjectDetector detector({n, n, 10'000'000, 10000});
    check_detector(detector, scan, {});
    check_detector(detector, scan, {.min_height = 0.2F, .max_height = 3.0F});
    check_detector(detector, scan, {.ground_patches = false});
    check_detector(detector, {}, {});
    // Only a vertical wall: no ground, no objects, and nothing stays from the last frame.
    scan.clear();
    for (int i = 0; i < 20000; ++i) {
        scan.push_back(
            {5, static_cast<float>(i % 200) * 0.1F, static_cast<float>(i / 200) * 0.1F, 0});
    }
    check_detector(detector, scan, {});
    CHECK(detector.boxes().empty());
}

TEST_CASE("the detector reports the capacity of each stage and does not allocate in a frame") {
    const Stream stream;
    const auto scan = io::make_synthetic_scan({});
    const auto n = static_cast<std::uint32_t>(scan.size());
    const auto points = to_device(scan);
    ObjectDetector detector({n, n, 10'000'000, 10000});
    DetectionStats need;
    REQUIRE(detector.run(points.span(), {}, stream.get(), need).ok());
    const std::uint64_t allocations = detail::allocation_count();
    for (int i = 0; i < 20; ++i) {
        DetectionStats stats;
        REQUIRE(detector.run(points.span(), {}, stream.get(), stats).ok());
    }
    CHECK(detail::allocation_count() == allocations);

    const auto pairs = static_cast<std::uint32_t>(need.clusters.pairs);
    const DetectorLimits exact{n, need.voxels.voxels, pairs, need.clusters.clusters};
    DetectionStats stats;
    CHECK(ObjectDetector(exact).run(points.span(), {}, stream.get(), stats).ok());
    const auto check_limit = [&](std::uint32_t DetectorLimits::* limit) {
        DetectorLimits small = exact;
        --(small.*limit);
        ObjectDetector tight(small);
        const Status status = tight.run(points.span(), {}, stream.get(), stats);
        CHECK(status.code == StatusCode::kCapacity);
        CHECK(status.required == exact.*limit);
        CHECK(tight.boxes().empty());
    };
    check_limit(&DetectorLimits::max_points);
    check_limit(&DetectorLimits::max_voxels);
    check_limit(&DetectorLimits::max_pairs);
    check_limit(&DetectorLimits::max_clusters);
}
