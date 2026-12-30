#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstring>
#include <random>

#include "device_util.hpp"
#include "synthetic.hpp"
#include "voxel_oracle.hpp"
#include "voxelrake/cpu_voxel_filter.hpp"
#include "voxelrake/voxel_filter.hpp"
#ifdef HAVE_CUB_REFERENCE
#include "cub_reference.hpp"
#endif

using namespace voxelrake;

namespace {

struct HostCloud {
    std::vector<std::uint64_t> keys;
    std::vector<Point4> centroids;
    std::vector<std::uint32_t> counts;
};

template <class Filter>
HostCloud download(const Filter& filter) {
    return {to_host(filter.keys()), to_host(filter.centroids()), to_host(filter.counts())};
}

template <class A, class B>
bool same_bits(const A& a, const B& b) {
    return a.keys == b.keys && a.counts == b.counts && a.centroids.size() == b.centroids.size() &&
           (a.centroids.empty() || std::memcmp(a.centroids.data(), b.centroids.data(),
                                               a.centroids.size() * sizeof(Point4)) == 0);
}

// Compares with the map oracle (independent arithmetic) and with the CPU filter (same bits).
void check_filter(VoxelFilter& filter, const std::vector<Point4>& points,
                  const VoxelConfig& config) {
    const Stream stream;
    const auto device_points = to_device(points);
    VoxelStats stats{};
    REQUIRE(filter.run(device_points.span(), config, stream.get(), stats).ok());
    const HostCloud cloud = download(filter);

    const OracleResult oracle = voxel_oracle(points, config.leaf, config.axis_bits);
    CHECK(stats.non_finite == oracle.non_finite);
    CHECK(stats.out_of_range == oracle.out_of_range);
    CHECK(stats.voxels == oracle.voxels.size());
    REQUIRE(cloud.keys.size() == oracle.voxels.size());
    std::size_t i = 0;
    std::size_t wrong = 0;
    for (const auto& [cell, voxel] : oracle.voxels) {
        const Cell c = cell_of_key(cloud.keys[i], config.axis_bits);
        const Point4& p = cloud.centroids[i];
        const auto far = [&](float value, long double mean) {
            const auto m = static_cast<double>(mean);
            return !(std::fabs(value - m) <= centroid_bound(m, config.leaf));
        };
        wrong += c.z != cell[0] || c.y != cell[1] || c.x != cell[2] ||
                 cloud.counts[i] != voxel.count || far(p.x, voxel.x) || far(p.y, voxel.y) ||
                 far(p.z, voxel.z);
        ++i;
    }
    CHECK(wrong == 0);

    cpu::VoxelFilter cpu_filter;
    cpu::VoxelCloud cpu_cloud;
    REQUIRE(cpu_filter.run(points, config, cpu_cloud).ok());
    CHECK(same_bits(cloud, cpu_cloud));
}

std::vector<Point4> uniform_points(std::uint32_t n, float half_width, std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<float> position(-half_width, half_width);
    std::vector<Point4> points(n);
    for (Point4& p : points) {
        p = {position(random), position(random), position(random), 0};
    }
    return points;
}

}  // namespace

TEST_CASE("the voxel filter agrees with both oracles for each size") {
    VoxelFilter filter({1U << 20, 1U << 20});
    for (const std::uint32_t n : {0U, 1U, 2U, 255U, 256U, 257U, 3071U, 3072U, 3073U, 4095U, 4096U,
                                  4097U, 50000U, 1U << 20}) {
        CAPTURE(n);
        const auto points = uniform_points(n, 50.0F, n);
        check_filter(filter, points, {0.5F, 21});
        check_filter(filter, points, {5.0F, 10});
        check_filter(filter, points, {0.5F, 6});  // most points are out of range
    }
}

TEST_CASE("the voxel filter agrees with both oracles on a synthetic scan") {
    const auto scan = io::make_synthetic_scan({});
    VoxelFilter filter(
        {static_cast<std::uint32_t>(scan.size()), static_cast<std::uint32_t>(scan.size())});
    for (const VoxelConfig config : {VoxelConfig{0.05F, 14}, {0.1F, 13}, {0.1F, 21}, {0.5F, 11}}) {
        check_filter(filter, scan, config);
    }
}

TEST_CASE("the voxel filter handles special point sets") {
    VoxelFilter filter({200000, 200000});
    SECTION("all points in one voxel") {
        check_filter(filter, std::vector<Point4>(200000, {1.23F, -4.56F, 7.89F, 0}), {0.1F, 21});
    }
    SECTION("each point in its own voxel") {
        std::vector<Point4> points;
        for (int i = 0; i < 200000; ++i) {
            points.push_back({static_cast<float>(i % 100) + 0.5F,
                              static_cast<float>(i / 100 % 100) - 50.0F,
                              static_cast<float>(i / 10000) + 0.25F, 0});
        }
        check_filter(filter, points, {1.0F, 9});
    }
    SECTION("points on voxel borders and one float step from them") {
        std::vector<Point4> points;
        for (int i = -2000; i <= 2000; ++i) {
            const float border = static_cast<float>(i) * 0.1F;
            points.push_back(
                {border, std::nextafter(border, 1e9F), std::nextafter(border, -1e9F), 0});
            points.push_back({static_cast<float>(i) / 10.0F, -border, 0.0F, 0});
        }
        check_filter(filter, points, {0.1F, 21});
    }
    SECTION("NaN, infinity and points out of range") {
        auto points = uniform_points(100000, 300.0F, 5);
        const float bad[] = {NAN, INFINITY, -INFINITY, 3e38F, -3e38F, 1e6F};
        for (std::size_t i = 0; i < points.size(); i += 7) {
            const float value = bad[i / 7 % 6];
            (i % 3 == 0 ? points[i].x : i % 3 == 1 ? points[i].y : points[i].z) = value;
        }
        check_filter(filter, points, {0.25F, 12});
    }
    SECTION("only rejected points") {
        check_filter(filter, std::vector<Point4>(5000, {NAN, 0, 0, 0}), {0.1F, 21});
    }
}

TEST_CASE("the voxel filter gives the same bits for each run and each input order", "[repeat]") {
    const Stream stream;
    auto scan = io::make_synthetic_scan({});
    const auto n = static_cast<std::uint32_t>(scan.size());
    VoxelFilter filter({n, n});
    VoxelStats stats{};
    auto device_points = to_device(scan);
    REQUIRE(filter.run(device_points.span(), {0.1F, 13}, stream.get(), stats).ok());
    const HostCloud first = download(filter);
    int different = 0;
    for (int repeat = 0; repeat < 500; ++repeat) {
        REQUIRE(filter.run(device_points.span(), {0.1F, 13}, stream.get(), stats).ok());
        different += !same_bits(first, download(filter));
    }
    CHECK(different == 0);
    std::mt19937 random(9);
    for (int repeat = 0; repeat < 20; ++repeat) {
        std::shuffle(scan.begin(), scan.end(), random);
        device_points = to_device(scan);
        REQUIRE(filter.run(device_points.span(), {0.1F, 13}, stream.get(), stats).ok());
        different += !same_bits(first, download(filter));
    }
    CHECK(different == 0);
}

TEST_CASE("the voxel filter reports capacity and argument errors") {
    const Stream stream;
    const auto points = uniform_points(10000, 50.0F, 6);
    const auto device_points = to_device(points);
    const VoxelConfig config{0.5F, 21};
    const auto needed = voxel_oracle(points, config.leaf, config.axis_bits).voxels.size();
    VoxelStats stats{};

    VoxelFilter few_voxels({10000, 100});
    const Status status = few_voxels.run(device_points.span(), config, stream.get(), stats);
    CHECK(status.code == StatusCode::kCapacity);
    CHECK(status.required == needed);
    CHECK(stats.voxels == needed);
    CHECK(few_voxels.centroids().size == 0);

    VoxelFilter exact({10000, static_cast<std::uint32_t>(needed)});
    CHECK(exact.run(device_points.span(), config, stream.get(), stats).ok());

    VoxelFilter few_points({9999, 10000});
    const Status too_many = few_points.run(device_points.span(), config, stream.get(), stats);
    CHECK(too_many.code == StatusCode::kCapacity);
    CHECK(too_many.required == 10000);

    CHECK(exact.run(device_points.span(), {0.0F, 21}, stream.get(), stats).code ==
          StatusCode::kInvalidArgument);
    CHECK(exact.run(device_points.span(), {0.1F, 22}, stream.get(), stats).code ==
          StatusCode::kInvalidArgument);
    CHECK(exact.run({nullptr, 5}, config, stream.get(), stats).code ==
          StatusCode::kInvalidArgument);
    // The filter still works after an error.
    CHECK(exact.run(device_points.span(), config, stream.get(), stats).ok());
}

TEST_CASE("a frame does not allocate") {
    const Stream stream;
    const auto points = uniform_points(100000, 50.0F, 7);
    const auto device_points = to_device(points);
    VoxelFilter filter({100000, 100000});
    VoxelStats stats{};
    REQUIRE(filter.run(device_points.span(), {0.2F, 21}, stream.get(), stats).ok());
    const std::uint64_t allocations = detail::allocation_count();
    std::size_t free_before = 0;
    std::size_t free_after = 0;
    std::size_t total = 0;
    REQUIRE(cudaMemGetInfo(&free_before, &total) == cudaSuccess);
    for (int i = 0; i < 100; ++i) {
        REQUIRE(filter.run(device_points.span(), {0.2F, 21}, stream.get(), stats).ok());
    }
    REQUIRE(cudaMemGetInfo(&free_after, &total) == cudaSuccess);
    CHECK(detail::allocation_count() == allocations);
    CHECK(free_after == free_before);  // the driver view; other processes can change it
}

#ifdef HAVE_CUB_REFERENCE
TEST_CASE("the voxel filter with CUB primitives gives the same bits") {
    const Stream stream;
    const auto scan = io::make_synthetic_scan({});
    const auto n = static_cast<std::uint32_t>(scan.size());
    const auto device_points = to_device(scan);
    VoxelFilter native({n, n});
    cub_reference::VoxelFilter with_cub({n, n});
    VoxelStats stats{};
    REQUIRE(native.run(device_points.span(), {0.1F, 13}, stream.get(), stats).ok());
    REQUIRE(with_cub.run(device_points.span(), {0.1F, 13}, stream.get(), stats).ok());
    CHECK(same_bits(download(native), download(with_cub)));
}
#endif
