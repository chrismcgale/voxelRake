#include <catch2/catch_test_macros.hpp>
#include <cstring>

#include "device_util.hpp"
#include "street.hpp"
#include "synthetic.hpp"
#include "voxelrake/cpu_registration.hpp"
#include "voxelrake/gaussian_map.hpp"

using namespace voxelrake;

namespace {

bool same_points(const std::vector<Point4>& a, const std::vector<Point4>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Point4)) == 0);
}

bool same_result(const RegistrationResult& a, const RegistrationResult& b) {
    return a.map_from_sensor.rotation == b.map_from_sensor.rotation &&
           a.map_from_sensor.translation == b.map_from_sensor.translation &&
           a.iterations == b.iterations && a.matches == b.matches && a.misfit == b.misfit &&
           a.converged == b.converged;
}

struct Scan {
    std::vector<Point4> points, normals;
    DeviceBuffer<Point4> device_points, device_normals;
};
Scan make_scan(const Pose& pose, std::uint32_t count, std::uint64_t seed) {
    Scan scan;
    scan.points = street_scan(pose, count, 0.02, seed);
    REQUIRE(cpu::find_normals(scan.points, {}, scan.normals).ok());
    scan.device_points = to_device(scan.points);
    scan.device_normals = to_device(scan.normals);
    return scan;
}

}  // namespace

TEST_CASE("the normals have the same bits on the CPU and on the GPU") {
    const Stream stream;
    NormalFinder finder(400000);
    std::vector<std::vector<Point4>> scenes{io::make_synthetic_scan({}), {}};
    for (const std::uint32_t n : {1U, 255U, 256U, 257U, 50000U}) {
        scenes.push_back(street_scan({}, n, 0.02, n));
    }
    scenes.back()[5] = {NAN, 0, 0, 0};
    scenes.back()[6] = {0, 1e30F, 0, 0};
    for (const auto& scene : scenes) {
        const auto points = to_device(scene);
        for (const NormalConfig config : {NormalConfig{}, {.radius = 0.3F, .min_neighbours = 3}}) {
            CAPTURE(scene.size(), config.radius);
            std::vector<Point4> expected;
            REQUIRE(cpu::find_normals(scene, config, expected).ok());
            REQUIRE(finder.run(points.span(), config, stream.get()).ok());
            stream.wait();
            CHECK(same_points(expected, to_host(finder.normals())));
        }
    }
}

TEST_CASE("the map and the registration have the same bits on the CPU and on the GPU") {
    const Stream stream;
    for (const Vector3 origin : {Vector3{0, 0, 2}, {500000, -700000, 200}}) {
        GaussianMap map({}, {.max_voxels = 20000});
        cpu::GaussianMap reference({});
        Pose pose{.translation = origin};
        for (std::uint64_t k = 0; k < 6; ++k) {
            const Pose local = make_pose({0, 0, 0.02 * static_cast<double>(k)},
                                         {0.4 * static_cast<double>(k), 0, 2});
            const Scan scan = make_scan(local, 30000, k + 1);
            RegistrationResult expected;
            RegistrationResult result;
            REQUIRE(reference.align(scan.points, scan.normals, pose, {}, expected).ok());
            REQUIRE(map.align(scan.device_points.span(), scan.device_normals.span(), pose, {},
                              stream.get(), result)
                        .ok());
            CAPTURE(k, result.iterations, expected.iterations, result.matches);
            CHECK(same_result(expected, result));
            CHECK(result.converged == (k > 0));
            pose = result.map_from_sensor;
            REQUIRE(reference.insert(scan.points, scan.normals, pose).ok());
            REQUIRE(map.insert(scan.device_points.span(), scan.device_normals.span(), pose,
                               stream.get())
                        .ok());
            if (k == 3) {
                reference.remove_far(pose.translation, 25);
                REQUIRE(map.remove_far(pose.translation, 25, stream.get()).ok());
            }
            CHECK(map.size() == reference.size());
        }
    }
}

TEST_CASE("a map that is full does not change") {
    const Stream stream;
    const Scan scan = make_scan({}, 30000, 1);
    GaussianMap map({}, {.max_voxels = 2000});
    REQUIRE(map.insert(scan.device_points.first(1000), scan.device_normals.first(1000), {},
                       stream.get())
                .ok());
    const std::uint32_t before = map.size();
    RegistrationResult first;
    REQUIRE(map.align(scan.device_points.span(), scan.device_normals.span(), {}, {}, stream.get(),
                      first)
                .ok());
    const Status status =
        map.insert(scan.device_points.span(), scan.device_normals.span(), {}, stream.get());
    CHECK(status.code == StatusCode::kCapacity);
    CHECK(status.required > 2000);
    CHECK(map.size() == before);
    RegistrationResult second;
    REQUIRE(map.align(scan.device_points.span(), scan.device_normals.span(), {}, {}, stream.get(),
                      second)
                .ok());
    CHECK(same_result(first, second));
    REQUIRE(map.clear(stream.get()).ok());
    CHECK(map.size() == 0);
}

TEST_CASE("the map and the registration have the same bits on each run", "[repeat]") {
    const Stream stream;
    const Scan first = make_scan({}, 60000, 1);
    const Scan second = make_scan(make_pose({0, 0, 0.02}, {0.4, 0, 0}), 60000, 2);
    GaussianMap map({}, {.max_voxels = 20000});
    NormalFinder finder(60000);
    RegistrationResult expected;
    int different = 0;
    for (int run = 0; run < 300; ++run) {
        REQUIRE(map.clear(stream.get()).ok());
        REQUIRE(finder.run(first.device_points.span(), {}, stream.get()).ok());
        REQUIRE(map.insert(first.device_points.span(), finder.normals(), {}, stream.get()).ok());
        RegistrationResult result;
        REQUIRE(map.align(second.device_points.span(), second.device_normals.span(), {}, {},
                          stream.get(), result)
                    .ok());
        if (run == 0) {
            expected = result;
        }
        different += !same_result(expected, result);
    }
    CHECK(different == 0);
    CHECK(expected.converged);
}
