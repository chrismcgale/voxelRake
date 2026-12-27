#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <limits>
#include <random>

#include "synthetic.hpp"
#include "voxel_oracle.hpp"
#include "voxelrake/cpu_voxel_filter.hpp"

using namespace voxelrake;

namespace {

void check_against_oracle(std::span<const Point4> points, const VoxelConfig& config) {
    cpu::VoxelFilter filter;
    cpu::VoxelCloud cloud;
    REQUIRE(filter.run(points, config, cloud).ok());
    const OracleResult oracle = voxel_oracle(points, config.leaf, config.axis_bits);
    CHECK(cloud.non_finite == oracle.non_finite);
    CHECK(cloud.out_of_range == oracle.out_of_range);
    REQUIRE(cloud.keys.size() == oracle.voxels.size());
    std::size_t i = 0;
    std::size_t wrong = 0;
    for (const auto& [cell, voxel] : oracle.voxels) {
        const Cell c = cell_of_key(cloud.keys[i], config.axis_bits);
        const Point4& p = cloud.centroids[i];
        const auto far = [&](float value, long double mean) {
            const auto m = static_cast<double>(mean);
            return std::fabs(value - m) > centroid_bound(m, config.leaf);
        };
        wrong += c.z != cell[0] || c.y != cell[1] || c.x != cell[2] ||
                 cloud.counts[i] != voxel.count || far(p.x, voxel.x) || far(p.y, voxel.y) ||
                 far(p.z, voxel.z);
        ++i;
    }
    CHECK(wrong == 0);
}

}  // namespace

TEST_CASE("the CPU filter agrees with the map oracle") {
    const auto scan = io::make_synthetic_scan({.azimuth_steps = 300});
    REQUIRE(scan.size() > 10000);
    for (const float leaf : {0.05F, 0.1F, 0.25F, 1.0F}) {
        check_against_oracle(scan, {leaf, 21});
        check_against_oracle(scan, {leaf, 8});  // many points are out of range
    }
    check_against_oracle({}, {0.1F, 21});
    check_against_oracle(std::span(scan).first(1), {0.1F, 21});
}

TEST_CASE("the CPU filter gives the same bits for each input order") {
    auto scan = io::make_synthetic_scan({.azimuth_steps = 200});
    cpu::VoxelFilter filter;
    cpu::VoxelCloud first;
    REQUIRE(filter.run(scan, {0.2F, 21}, first).ok());
    std::mt19937 random(3);
    for (int repeat = 0; repeat < 5; ++repeat) {
        std::shuffle(scan.begin(), scan.end(), random);
        cpu::VoxelCloud other;
        REQUIRE(filter.run(scan, {0.2F, 21}, other).ok());
        REQUIRE(other.keys == first.keys);
        REQUIRE(other.counts == first.counts);
        REQUIRE(std::memcmp(other.centroids.data(), first.centroids.data(),
                            first.centroids.size() * sizeof(Point4)) == 0);
    }
}

TEST_CASE("the CPU radix sort agrees with std::stable_sort") {
    std::mt19937_64 random(4);
    for (const std::uint32_t n : {0U, 1U, 2U, 257U, 20000U}) {
        for (const std::uint32_t bits : {1U, 8U, 13U, 40U, 64U}) {
            std::vector<cpu::KeyValue<std::uint64_t>> data(n);
            for (std::uint32_t i = 0; i < n; ++i) {
                data[i] = {random(), i};
            }
            auto expected = data;
            const std::uint64_t mask = ~std::uint64_t{0} >> (64 - bits);
            std::stable_sort(expected.begin(), expected.end(), [&](const auto& a, const auto& b) {
                return (a.key & mask) < (b.key & mask);
            });
            std::vector<cpu::KeyValue<std::uint64_t>> spare;
            cpu::radix_sort(data, spare, bits);
            CHECK(std::equal(data.begin(), data.end(), expected.begin(), expected.end(),
                             [](const auto& a, const auto& b) {
                                 return a.key == b.key && a.value == b.value;
                             }));
        }
    }
}

TEST_CASE("the CPU filter rejects a bad configuration") {
    cpu::VoxelFilter filter;
    cpu::VoxelCloud cloud;
    CHECK(filter.run({}, {0.0F, 21}, cloud).code == StatusCode::kInvalidArgument);
}
