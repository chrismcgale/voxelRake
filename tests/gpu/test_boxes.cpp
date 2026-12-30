#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <random>

#include "cluster_scenes.hpp"
#include "device_util.hpp"
#include "synthetic.hpp"
#include "voxelrake/box_finder.hpp"
#include "voxelrake/cpu_boxes.hpp"
#include "voxelrake/cpu_clusters.hpp"

using namespace voxelrake;

namespace {

bool same_boxes(std::span<const ObjectBox> a, const std::vector<ObjectBox>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}

struct Scene {
    std::vector<Point4> points;
    std::vector<std::uint32_t> labels;
    std::uint32_t clusters;
};

Scene scan_scene() {
    auto scan = io::make_synthetic_scan({});
    std::erase_if(scan, [](const Point4& p) { return p.z < -1.9F; });
    cpu::ClusterFinder finder;
    cpu::Clusters found;
    REQUIRE(finder.run(scan, {}, found).ok());
    return {scan, found.labels, found.stats.clusters};
}

Scene random_scene(std::uint32_t n, std::uint32_t clusters) {
    Scene scene{random_cube(n, 60.0F, n), {}, clusters};
    std::mt19937 random(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t label = random() % (clusters + 5);
        scene.labels.push_back(label < clusters ? label : 0xffffffffU);
    }
    return scene;
}

}  // namespace

TEST_CASE("the boxes have the same bits on the CPU and on the GPU, on each run", "[repeat]") {
    const Stream stream;
    BoxFinder finder({300000, 5000});
    std::vector<Scene> scenes{
        scan_scene(),           random_scene(100000, 3000), random_scene(100000, 1),
        random_scene(257, 300), random_scene(0, 3),         random_scene(10, 0)};
    scenes[1].points[7] = {NAN, 0, 0, 0};
    scenes[1].points[8] = {0, 1e7F, 0, 0};
    for (const Scene& scene : scenes) {
        CAPTURE(scene.points.size(), scene.clusters);
        std::vector<ObjectBox> expected;
        REQUIRE(cpu::fit_boxes(scene.points, scene.labels, scene.clusters, {}, expected).ok());
        const auto points = to_device(scene.points);
        const auto labels = to_device(scene.labels);
        int different = 0;
        for (int repeat = 0; repeat < 200; ++repeat) {
            REQUIRE(
                finder.run(points.span(), labels.span(), scene.clusters, {}, stream.get()).ok());
            different += !same_boxes(finder.boxes(), expected);
        }
        CHECK(different == 0);
    }
}

TEST_CASE("the box finder reports capacity and argument errors") {
    const Stream stream;
    const Scene scene = random_scene(100, 10);
    const auto points = to_device(scene.points);
    const auto labels = to_device(scene.labels);
    BoxFinder finder({100, 9});
    const Status status = finder.run(points.span(), labels.span(), 10, {}, stream.get());
    CHECK(status.code == StatusCode::kCapacity);
    CHECK(status.required == 10);
    BoxFinder small({99, 10});
    CHECK(small.run(points.span(), labels.span(), 10, {}, stream.get()).code ==
          StatusCode::kCapacity);
    CHECK(finder.run(points.span(), labels.first(50), 5, {}, stream.get()).code ==
          StatusCode::kInvalidArgument);
    CHECK(finder.run(points.span(), labels.span(), 5, {.edge = -1}, stream.get()).code ==
          StatusCode::kInvalidArgument);
}
