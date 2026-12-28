#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <numeric>
#include <random>

#include "cluster_oracle.hpp"
#include "cluster_scenes.hpp"
#include "device_util.hpp"
#include "synthetic.hpp"
#include "voxelrake/cluster_finder.hpp"
#include "voxelrake/cpu_clusters.hpp"
#include "voxelrake/cpu_voxel_filter.hpp"

using namespace voxelrake;

namespace {

void check_against_cpu(ClusterFinder& finder, const std::vector<Point4>& points,
                       const ClusterConfig& config) {
    const Stream stream;
    const auto device_points = to_device(points);
    ClusterStats stats{};
    REQUIRE(finder.run(device_points.span(), config, stream.get(), stats).ok());
    cpu::ClusterFinder cpu_finder;
    cpu::Clusters expected;
    REQUIRE(cpu_finder.run(points, config, expected).ok());
    CHECK(stats.clusters == expected.stats.clusters);
    CHECK(stats.rejected == expected.stats.rejected);
    CHECK(stats.pairs == expected.stats.pairs);
    CHECK((to_host(finder.labels()) == expected.labels));
    CHECK((to_host(finder.counts()) == expected.counts));
}

// The synthetic scan without the ground, after a voxel filter: a graph like in a real frame.
std::vector<Point4> filtered_scan() {
    const auto scan = io::make_synthetic_scan({});
    cpu::VoxelFilter filter;
    cpu::VoxelCloud cloud;
    REQUIRE(filter.run(scan, {0.1F, 13}, cloud).ok());
    std::erase_if(cloud.centroids, [](const Point4& p) { return p.z < -1.9F; });
    return cloud.centroids;
}

}  // namespace

TEST_CASE("the device clusters agree with all pairs") {
    const Stream stream;
    ClusterFinder finder({4096, 9'000'000});
    for (const std::uint32_t n : {0U, 1U, 2U, 255U, 256U, 257U, 4096U}) {
        for (const float radius : {0.2F, 0.5F, 30.0F}) {
            CAPTURE(n, radius);
            const auto points = random_cube(n, 5.0F, n);
            const auto device_points = to_device(points);
            ClusterStats stats{};
            REQUIRE(finder.run(device_points.span(), {radius, 2, 10}, stream.get(), stats).ok());
            const OracleClusters oracle = cluster_oracle(points, radius, 2);
            CHECK(stats.pairs == oracle.pairs);
            CHECK((to_host(finder.labels()) == oracle.labels));
            CHECK((to_host(finder.counts()) == oracle.counts));
        }
    }
}

TEST_CASE("the device clusters agree with the CPU on large and special scenes") {
    ClusterFinder finder({1U << 20, 30'000'000});
    SECTION("synthetic scan") {
        for (const float radius : {0.3F, 0.5F, 0.8F}) {
            check_against_cpu(finder, filtered_scan(), {radius, 10, 10});
        }
    }
    SECTION("random points near the percolation limit give long paths") {
        // Approximately 2.7 neighbours for each point: one very large cluster starts to appear.
        check_against_cpu(finder, random_cube(1U << 20, 50.0F, 8), {0.85F, 1, 10});
        check_against_cpu(finder, random_cube(1U << 20, 50.0F, 9), {0.80F, 1, 8});
    }
    SECTION("one long chain, in a random order") {
        for (const float radius : {0.1F, 0.5F}) {
            auto chain = chain_at_radius(radius, 8000);
            check_against_cpu(finder, chain, {radius, 1, 13});
            std::mt19937 random(2);
            std::shuffle(chain.begin(), chain.end(), random);
            check_against_cpu(finder, chain, {radius, 1, 13});
        }
    }
    SECTION("pairs across a complete cell") {
        for (const float radius : {0.1F, 0.3F, 0.5F, 1.0F}) {
            check_against_cpu(finder, pairs_across_a_cell(radius), {radius, 1, 13});
        }
    }
    SECTION("all points in one place") {
        check_against_cpu(finder, std::vector<Point4>(5000, {1, 2, 3, 0}), {0.5F, 1, 10});
    }
    SECTION("NaN, infinity and points out of range") {
        auto points = random_cube(20000, 20.0F, 3);
        for (std::size_t i = 0; i < points.size(); i += 5) {
            points[i].x = i % 3 == 0 ? NAN : i % 3 == 1 ? INFINITY : 1e4F;
        }
        check_against_cpu(finder, points, {1.0F, 3, 10});
        check_against_cpu(finder, std::vector<Point4>(1000, {NAN, 0, 0, 0}), {1.0F, 1, 10});
    }
    SECTION("cells at the border of the grid") {
        check_against_cpu(finder, random_cube(20000, 5.0F, 4), {1.0F, 2, 3});
        check_against_cpu(finder, random_cube(2000, 1.5F, 4), {1.0F, 2, 1});
    }
}

// A path compression in the last pass once made the labels wrong in a part of the runs.
TEST_CASE("the device clusters are the same on each run", "[repeat]") {
    const Stream stream;
    ClusterFinder finder({200000, 10'000'000});
    const auto check_repeats = [&](const std::vector<Point4>& points, const ClusterConfig& config) {
        cpu::ClusterFinder cpu_finder;
        cpu::Clusters expected;
        REQUIRE(cpu_finder.run(points, config, expected).ok());
        const auto device_points = to_device(points);
        int different = 0;
        for (int repeat = 0; repeat < 1000; ++repeat) {
            ClusterStats stats{};
            REQUIRE(finder.run(device_points.span(), config, stream.get(), stats).ok());
            different += to_host(finder.labels()) != expected.labels;
        }
        CHECK(different == 0);
    };
    check_repeats(filtered_scan(), {0.5F, 1, 10});
    check_repeats(random_cube(200000, 29.0F, 5), {0.85F, 1, 10});
}

TEST_CASE("the order of the points changes only the numbers of the clusters") {
    const Stream stream;
    const auto points = filtered_scan();
    const auto n = static_cast<std::uint32_t>(points.size());
    ClusterFinder finder({n, 10'000'000});
    const auto run = [&](const std::vector<Point4>& in) {
        const auto device_points = to_device(in);
        ClusterStats stats{};
        REQUIRE(finder.run(device_points.span(), {}, stream.get(), stats).ok());
        return to_host(finder.labels());
    };
    const auto labels = run(points);
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::shuffle(order.begin(), order.end(), std::mt19937(4));
    std::vector<Point4> shuffled(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        shuffled[i] = points[order[i]];
    }
    const auto shuffled_labels = run(shuffled);
    // There must be a one-to-one map between the two label sets.
    std::vector<std::uint32_t> forward(n, kNoCluster);
    std::vector<std::uint32_t> backward(n, kNoCluster);
    std::size_t wrong = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t a = labels[order[i]];
        const std::uint32_t b = shuffled_labels[i];
        if (a == kNoCluster || b == kNoCluster) {
            wrong += a != b;
            continue;
        }
        forward[a] = forward[a] == kNoCluster ? b : forward[a];
        backward[b] = backward[b] == kNoCluster ? a : backward[b];
        wrong += forward[a] != b || backward[b] != a;
    }
    CHECK(wrong == 0);
}

TEST_CASE("the cluster finder reports capacity and argument errors") {
    const Stream stream;
    const auto points = random_cube(3000, 5.0F, 6);
    const auto device_points = to_device(points);
    const auto pairs = static_cast<std::uint32_t>(cluster_oracle(points, 1.0F, 1).pairs);
    ClusterStats stats{};
    ClusterFinder few_pairs({3000, pairs - 1});
    const Status status = few_pairs.run(device_points.span(), {1.0F, 1, 10}, stream.get(), stats);
    CHECK(status.code == StatusCode::kCapacity);
    CHECK(status.required == pairs);
    CHECK(few_pairs.labels().size == 0);
    ClusterFinder exact({3000, pairs});
    CHECK(exact.run(device_points.span(), {1.0F, 1, 10}, stream.get(), stats).ok());

    // 100,000 equal points have 5 * 10^9 pairs: more than 32 bits.
    const auto dense = to_device(std::vector<Point4>(100000, {1, 2, 3, 0}));
    ClusterFinder large({100000, 1000});
    const Status too_dense = large.run(dense.span(), {1.0F, 1, 10}, stream.get(), stats);
    CHECK(too_dense.code == StatusCode::kCapacity);
    CHECK(too_dense.required == UINT32_MAX);
    CHECK(stats.pairs == 100000ULL * 99999 / 2);

    CHECK(exact.run(dense.span(), {}, stream.get(), stats).code == StatusCode::kCapacity);
    CHECK(exact.run(device_points.span(), {0, 1, 10}, stream.get(), stats).code ==
          StatusCode::kInvalidArgument);
    CHECK(exact.run({nullptr, 5}, {}, stream.get(), stats).code == StatusCode::kInvalidArgument);
}
