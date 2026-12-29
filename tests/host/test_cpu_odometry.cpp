#include <catch2/catch_test_macros.hpp>

#include "drive.hpp"
#include "voxelrake/cpu_odometry.hpp"

using namespace voxelrake;

TEST_CASE("the odometry follows a known path") {
    cpu::Odometry odometry({});
    for (int k = 0; k < 12; ++k) {
        const MovingScan scan = moving_scan(k * 0.1, 40000, k + 1);
        OdometryResult result;
        REQUIRE(odometry.run(scan.points, scan.times, k * 0.1, result).ok());
        const PoseError error =
            pose_error(result.map_from_sensor, inverse(drive_pose(0)) * drive_pose(k * 0.1));
        CAPTURE(k, error.angle, error.distance, result.registration.iterations);
        CHECK(result.tracked);
        // The first two scans have no known motion, so the deskew is wrong there: 10 m/s in the
        // 0.05 s from the centre to an end of the scan is 0.5 m.
        CHECK(error.distance < 0.1);
        CHECK(error.angle < 0.005);
    }
}

TEST_CASE("the deskew removes the motion during a scan") {
    // The error of the path with and without the times of the points.
    double with = 0;
    double without = 0;
    for (const bool use_times : {true, false}) {
        cpu::Odometry odometry({});
        OdometryResult result;
        for (int k = 0; k < 12; ++k) {
            // The points of a real scan are not in a random order: the direction depends on the
            // time.
            const MovingScan scan = moving_scan(k * 0.1, 40000, k + 1);
            const std::span<const float> times =
                use_times ? std::span<const float>(scan.times) : std::span<const float>{};
            REQUIRE(odometry.run(scan.points, times, k * 0.1, result).ok());
        }
        (use_times ? with : without) =
            pose_error(result.map_from_sensor, inverse(drive_pose(0)) * drive_pose(1.1)).distance;
    }
    CAPTURE(with, without);
    CHECK(with < without);
}

TEST_CASE("a scan that does not fit the map keeps the prediction and does not change the map") {
    cpu::Odometry odometry({});
    OdometryResult result;
    for (int k = 0; k < 4; ++k) {
        const MovingScan scan = moving_scan(k * 0.1, 40000, k + 1);
        REQUIRE(odometry.run(scan.points, scan.times, k * 0.1, result).ok());
    }
    const std::uint32_t before = result.map_voxels;
    REQUIRE(odometry.run({}, {}, 0.4, result).ok());  // an empty scan
    CHECK_FALSE(result.tracked);
    CHECK(result.map_voxels == before);
    CHECK(pose_error(result.map_from_sensor, inverse(drive_pose(0)) * drive_pose(0.4)).distance <
          0.2);
    // The next good scan is 0.2 s after the last good scan.
    const MovingScan scan = moving_scan(0.5, 40000, 9);
    REQUIRE(odometry.run(scan.points, scan.times, 0.5, result).ok());
    CHECK(result.tracked);
    CHECK(pose_error(result.map_from_sensor, inverse(drive_pose(0)) * drive_pose(0.5)).distance <
          0.1);
}

TEST_CASE("the search with large voxels finds a fast start") {
    // 2.5 m between the first two scans. Without this search, the registration does not find it.
    // Known limit: from 3 m in this street, the search also finds a wrong pose, with a misfit of
    // 0.2, and the scan counts as tracked.
    for (const bool search : {true, false}) {
        OdometryConfig config;
        if (!search) {
            config.coarse_leaf = config.map.leaf;
        }
        cpu::Odometry odometry(config);
        OdometryResult result;
        bool coarse = false;
        for (int k = 0; k < 4; ++k) {
            const MovingScan scan = moving_scan(k * 0.25, 40000, k + 1);
            REQUIRE(odometry.run(scan.points, scan.times, k * 0.25, result).ok());
            coarse = coarse || result.coarse;
        }
        const double error =
            pose_error(result.map_from_sensor, inverse(drive_pose(0)) * drive_pose(0.75)).distance;
        CAPTURE(search, error);
        CHECK((!search || coarse));
        CHECK((result.tracked && error < 0.15) == search);
    }
}

TEST_CASE("the odometry starts a new map after three lost scans") {
    cpu::Odometry odometry({});
    OdometryResult result;
    int k = 0;
    for (; k < 4; ++k) {
        const MovingScan scan = moving_scan(k * 0.1, 40000, k + 1);
        REQUIRE(odometry.run(scan.points, scan.times, k * 0.1, result).ok());
    }
    // A jump to another place: the sensor is now 40 m farther and looks back.
    const auto far = [](int i) { return make_pose({0, 0, 2.5}, {25 - 1.0 * i, 3, 2}); };
    int restarts = 0;
    for (int i = 0; i < 8; ++i, ++k) {
        const auto scan = street_scan(far(i), 40000, 0.01, 20 + static_cast<std::uint64_t>(i));
        REQUIRE(odometry.run(scan, {}, k * 0.1, result).ok());
        restarts += result.restarted;
        CHECK((!result.restarted || !result.tracked));
        CHECK(result.tracked == (i > 2));
    }
    CHECK(restarts == 1);
}

TEST_CASE("the odometry rejects bad arguments") {
    CHECK_THROWS_AS(cpu::Odometry({.point_time = 0}), std::invalid_argument);
    CHECK_THROWS_AS(cpu::Odometry({.max_range = 1000}), std::invalid_argument);
    CHECK_THROWS_AS(cpu::Odometry({.max_misfit = 2}), std::invalid_argument);
    CHECK_THROWS_AS(cpu::Odometry({.max_lost = 0}), std::invalid_argument);
    cpu::Odometry odometry({});
    const std::vector<Point4> points(5);
    const std::vector<float> times(4);
    OdometryResult result;
    CHECK(odometry.run(points, times, 0, result).code == StatusCode::kInvalidArgument);
    CHECK(odometry.run(points, {}, NAN, result).code == StatusCode::kInvalidArgument);
}
