#include <catch2/catch_test_macros.hpp>
#include <cstring>

#include "device_util.hpp"
#include "planes.hpp"
#include "synthetic.hpp"
#include "voxelrake/cpu_ground.hpp"
#include "voxelrake/ground_finder.hpp"

using namespace voxelrake;

namespace {

bool same_plane(const GroundPlane& a, const GroundPlane& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

bool same_points(const std::vector<Point4>& a, const std::vector<Point4>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Point4)) == 0);
}

}  // namespace

TEST_CASE("the ground fit gives the same bits on the CPU and on the GPU") {
    const Stream stream;
    GroundFinder finder(400000);
    std::vector<std::vector<Point4>> scenes{io::make_synthetic_scan({}), {}};
    for (const std::uint32_t n : {1U, 3U, 255U, 256U, 257U, 16383U, 16385U, 100000U}) {
        scenes.push_back(plane_scene(known_plane(0.05, 1, 2), n, n / 2, 0.03, n));
    }
    scenes.back()[5] = {NAN, 0, 0, 0};
    scenes.back()[6] = {0, INFINITY, 0, 0};
    for (const auto& scene : scenes) {
        const auto points = to_device(scene);
        for (const std::uint32_t seed : {1U, 2U, 3U}) {
            for (const GroundConfig config :
                 {GroundConfig{.seed = seed},
                  {.hypotheses = 33, .refinements = 0, .seed = seed},
                  {.max_range = 80, .score_points = 1000000, .seed = seed}}) {
                CAPTURE(scene.size(), seed, config.hypotheses);
                GroundPlane cpu_plane;
                GroundPlane gpu_plane;
                REQUIRE(cpu::fit_ground(scene, config, cpu_plane).ok());
                REQUIRE(finder.fit(points.span(), config, stream.get(), gpu_plane).ok());
                CHECK(same_plane(cpu_plane, gpu_plane));
                GroundPatches cpu_patches;
                GroundPatches gpu_patches;
                REQUIRE(cpu::fit_patches(scene, cpu_plane, config, cpu_patches).ok());
                REQUIRE(
                    finder.fit_patches(points.span(), gpu_plane, config, stream.get(), gpu_patches)
                        .ok());
                CHECK(std::memcmp(&cpu_patches, &gpu_patches, sizeof(cpu_patches)) == 0);
                std::vector<Point4> expected;
                cpu::select_heights(scene, cpu_plane, cpu_patches, 0.2F, 3.0F, expected);
                REQUIRE(
                    finder.select(points.span(), gpu_plane, gpu_patches, 0.2F, 3.0F, stream.get())
                        .ok());
                CHECK(same_points(expected, to_host(finder.selected())));
            }
        }
    }
}

TEST_CASE("the ground fit gives the same bits on each run", "[repeat]") {
    const Stream stream;
    const auto scene = io::make_synthetic_scan({});
    const auto points = to_device(scene);
    GroundFinder finder(static_cast<std::uint32_t>(scene.size()));
    GroundPlane first;
    REQUIRE(finder.fit(points.span(), {}, stream.get(), first).ok());
    CHECK(first.inliers > 0);
    GroundPatches first_patches;
    REQUIRE(finder.fit_patches(points.span(), first, {}, stream.get(), first_patches).ok());
    int different = 0;
    for (int repeat = 0; repeat < 1000; ++repeat) {
        GroundPlane plane;
        REQUIRE(finder.fit(points.span(), {}, stream.get(), plane).ok());
        GroundPatches patches;
        REQUIRE(finder.fit_patches(points.span(), plane, {}, stream.get(), patches).ok());
        different += !same_plane(first, plane) ||
                     std::memcmp(&patches, &first_patches, sizeof(patches)) != 0;
    }
    CHECK(different == 0);
}

TEST_CASE("the ground finder reports capacity and argument errors") {
    const Stream stream;
    const auto points = to_device(std::vector<Point4>(11, {1, 2, 3, 0}));
    GroundFinder finder(10);
    GroundPlane plane;
    const Status status = finder.fit(points.span(), {}, stream.get(), plane);
    CHECK(status.code == StatusCode::kCapacity);
    CHECK(status.required == 11);
    CHECK(finder.select(points.span(), plane, {}, 0, 1, stream.get()).code ==
          StatusCode::kCapacity);
    GroundPatches patches;
    CHECK(finder.fit_patches(points.span(), plane, {}, stream.get(), patches).code ==
          StatusCode::kCapacity);
    CHECK(finder.fit_patches({nullptr, 5}, plane, {}, stream.get(), patches).code ==
          StatusCode::kInvalidArgument);
    CHECK(finder.fit(points.first(5), {.hypotheses = 0}, stream.get(), plane).code ==
          StatusCode::kInvalidArgument);
    CHECK(finder.fit({nullptr, 5}, {}, stream.get(), plane).code == StatusCode::kInvalidArgument);
}
