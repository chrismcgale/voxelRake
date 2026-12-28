#include <catch2/catch_test_macros.hpp>
#include <numeric>

#include "cluster_oracle.hpp"
#include "cluster_scenes.hpp"
#include "voxelrake/cpu_clusters.hpp"

using namespace voxelrake;

namespace {

void check(const std::vector<Point4>& points, const ClusterConfig& config) {
    cpu::ClusterFinder finder;
    cpu::Clusters found;
    REQUIRE(finder.run(points, config, found).ok());
    const OracleClusters oracle = cluster_oracle(points, config.radius, config.min_points);
    CHECK(found.stats.pairs == oracle.pairs);
    CHECK(found.stats.clusters == oracle.counts.size());
    CHECK(found.counts == oracle.counts);
    CHECK(found.labels == oracle.labels);
}

}  // namespace

TEST_CASE("the CPU clusters agree with all pairs") {
    for (const std::uint32_t n : {0U, 1U, 2U, 300U, 2000U}) {
        for (const float radius : {0.2F, 0.5F, 1.0F, 30.0F}) {
            for (const std::uint32_t min_points : {1U, 5U}) {
                CAPTURE(n, radius, min_points);
                check(random_cube(n, 5.0F, n), {radius, min_points, 10});
                check(random_cube(n, 5.0F, n), {radius, min_points, 13});
            }
        }
    }
}

TEST_CASE("the CPU clusters keep pairs that are one radius apart") {
    for (const float radius : {0.1F, 0.3F, 0.5F, 0.7F, 1.0F}) {
        for (const std::uint32_t bits : {10U, 13U}) {
            check(chain_at_radius(radius, 1000), {radius, 1, bits});
            check(pairs_across_a_cell(radius), {radius, 1, bits});
            CHECK(cluster_oracle(pairs_across_a_cell(radius), radius, 1).pairs == 3);
        }
    }
}

TEST_CASE("the CPU clusters reject points without a cell") {
    auto points = random_cube(500, 2.0F, 1);
    points[3].x = NAN;
    points[4].y = INFINITY;
    points[5].z = 1e30F;
    points[6].x = 1e5F;
    cpu::ClusterFinder finder;
    cpu::Clusters found;
    REQUIRE(finder.run(points, {.radius = 1, .min_points = 1}, found).ok());
    CHECK(found.stats.rejected == 4);
    for (const int i : {3, 4, 5, 6}) {
        CHECK(found.labels[i] == kNoCluster);
    }
    CHECK(std::accumulate(found.counts.begin(), found.counts.end(), 0U) == 496);
}

TEST_CASE("the CPU clusters reject bad configurations") {
    cpu::ClusterFinder finder;
    cpu::Clusters found;
    for (const ClusterConfig bad :
         {ClusterConfig{0, 1, 10}, {NAN, 1, 10}, {-1, 1, 10}, {1, 0, 10}, {1, 1, 0}, {1, 1, 14}}) {
        CHECK(finder.run({}, bad, found).code == StatusCode::kInvalidArgument);
    }
}
