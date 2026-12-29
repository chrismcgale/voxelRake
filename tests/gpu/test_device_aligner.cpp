#include <catch2/catch_test_macros.hpp>

#include "street.hpp"
#include "voxelrake/cpu_registration.hpp"
#include "voxelrake/device_aligner.hpp"

using namespace voxelrake;

TEST_CASE("the device aligner gives the same bits as the CPU") {
    struct Cloud {
        std::vector<Point4> points, normals;
        Pose pose;
        CloudView view(const Pose& p) const { return {points, normals, p}; }
    };
    std::vector<Cloud> clouds;
    for (int i = 0; i < 4; ++i) {
        const Pose pose = make_pose({0, 0, 0.1 * i}, {2.0 * i, 0.3 * i, 1.8});
        clouds.push_back({street_scan(pose, 12000, 0.02, 10 + i), {}, pose});
        REQUIRE(cpu::find_normals(clouds.back().points, {}, clouds.back().normals).ok());
    }
    std::vector<CloudView> target;
    for (int i = 0; i < 3; ++i) {
        target.push_back(clouds[i].view(clouds[i].pose));
    }
    const CloudView scan = clouds[3].view(clouds[3].pose * make_pose({0, 0, 0.05}, {0.4, 0.2, 0}));
    const Aligner aligner = make_device_aligner({12000, 100000});
    for (const float leaf : {4.0F, 1.0F, 4.0F}) {  // the second use of a map starts empty
        RegistrationResult cpu, gpu;
        REQUIRE(cpu::align_clouds(target, scan, {leaf}, {}, cpu).ok());
        REQUIRE(aligner(target, scan, {leaf}, {}, gpu).ok());
        CHECK(cpu.converged);
        CHECK(pose_error(cpu.map_from_sensor, clouds[3].pose).distance <
              (leaf > 1 ? 0.5 : 0.1));  // large voxels only give a first guess
        CHECK(cpu.map_from_sensor.rotation == gpu.map_from_sensor.rotation);
        CHECK(cpu.map_from_sensor.translation == gpu.map_from_sensor.translation);
        CHECK(cpu.misfit == gpu.misfit);
        CHECK(cpu.matches == gpu.matches);
    }
    const Aligner small = make_device_aligner({11999, 100000});
    RegistrationResult result;
    CHECK(small(target, scan, {}, {}, result).code == StatusCode::kCapacity);
}
