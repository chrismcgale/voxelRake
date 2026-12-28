#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "planes.hpp"
#include "street.hpp"
#include "voxelrake/cpu_registration.hpp"

using namespace voxelrake;
using Catch::Approx;

TEST_CASE("a pose agrees with rotations that are known") {
    constexpr double kPi = 3.14159265358979323846;
    const Pose quarter = make_pose({0, 0, kPi / 2}, {1, 2, 3});
    const Vector3 p = transform(quarter, {1, 0, 0});
    CHECK(p[0] == Approx(1).margin(1e-12));
    CHECK(p[1] == Approx(3));
    CHECK(p[2] == Approx(3));
    // The logarithm is correct for no turn, for a very small turn, and for half a turn.
    for (const double angle : {0.0, 1e-10, 1e-5, 0.3, 2.0, kPi - 1e-9, kPi}) {
        for (const Vector3 axis : {Vector3{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.6, 0, 0.8}}) {
            CAPTURE(angle, axis);
            const auto r = exp_rotation({angle * axis[0], angle * axis[1], angle * axis[2]});
            const auto again = exp_rotation(log_rotation(r));
            for (int k = 0; k < 9; ++k) {
                CHECK(again[k] == Approx(r[k]).margin(1e-7));
            }
        }
    }
    const Pose a = make_pose({0.1, -0.2, 0.3}, {4, 5, 6});
    CHECK(pose_error(a * inverse(a), {}).distance < 1e-12);
    CHECK(pose_error(interpolate(a, 1), a).distance < 1e-12);
    CHECK(pose_error(interpolate(a, 0), {}).distance < 1e-12);
    const Vector3 half = log_rotation(interpolate(a, 0.5).rotation);
    CHECK(half[2] == Approx(0.15));
}

TEST_CASE("the normals of a plane have the direction of the plane") {
    for (const double tilt : {0.0, 0.4, 1.2}) {
        const KnownPlane plane = known_plane(tilt, 0.7, 2.0);
        // 14 points for each square metre on the map, so 5 or more on the steepest plane.
        const auto points = plane_scene(plane, 200000, 0, 0.01, 5);
        std::vector<Point4> normals;
        REQUIRE(cpu::find_normals(points, {}, normals).ok());
        REQUIRE(normals.size() == points.size());
        std::size_t clear = 0;
        std::size_t wrong = 0;
        for (const Point4& n : normals) {
            if (n.w == 0) {
                continue;
            }
            ++clear;
            const double dot = n.x * plane.nx + n.y * plane.ny + n.z * plane.nz;
            // Noise of 0.01 m on a disc of 1 m: 0.05 rad is 5 or more standard errors.
            wrong += std::fabs(dot) < std::cos(0.05);
        }
        CAPTURE(tilt, clear, wrong);
        CHECK(clear > points.size() * 9 / 10);
        CHECK(wrong < clear / 100);
    }
}

TEST_CASE("a line, a few points and bad points have no normal") {
    std::vector<Point4> points;
    for (int i = 0; i < 100; ++i) {
        points.push_back({0.1F * static_cast<float>(i), 0, 0, 0});
    }
    for (int i = 0; i < 5; ++i) {
        points.push_back({100, 0.1F * static_cast<float>(i), 0.1F * static_cast<float>(i * i), 0});
    }
    points.push_back({NAN, 0, 0, 0});
    points.push_back({1e30F, 0, 0, 0});
    std::vector<Point4> normals;
    REQUIRE(cpu::find_normals(points, {}, normals).ok());
    for (const Point4& n : normals) {
        CHECK((n.x == 0 && n.y == 0 && n.z == 0 && n.w == 0));
    }
}

TEST_CASE("the registration finds a known motion") {
    // Far from the origin, a float position has steps of 0.06 m: the map must not have this error.
    for (const Vector3 origin : {Vector3{0, 0, 0}, {500000, -700000, 200}}) {
        const Pose first = make_pose({0.01, 0.02, 0.3}, {origin[0], origin[1], origin[2] + 2});
        const auto scan = street_scan(make_pose({0.01, 0.02, 0.3}, {0, 0, 2}), 60000, 0.01, 1);
        std::vector<Point4> normals;
        REQUIRE(cpu::find_normals(scan, {}, normals).ok());
        cpu::GaussianMap map({});
        REQUIRE(map.insert(scan, normals, first).ok());
        REQUIRE(map.size() > 1000);
        for (const auto& [turn, shift] : {std::pair<Vector3, Vector3>{{0, 0, 0}, {0.3, 0, 0}},
                                          {{0, 0, 0.03}, {0.4, 0.1, 0.05}},
                                          {{0.02, -0.02, -0.03}, {-0.3, 0.3, -0.1}}}) {
            CAPTURE(origin, turn, shift);
            const Pose motion = make_pose(turn, shift);
            const auto second =
                street_scan(make_pose({0.01, 0.02, 0.3}, {0, 0, 2}) * motion, 60000, 0.01, 2);
            std::vector<Point4> second_normals;
            REQUIRE(cpu::find_normals(second, {}, second_normals).ok());
            RegistrationResult result;
            REQUIRE(map.align(second, second_normals, first, {}, result).ok());
            const PoseError error = pose_error(result.map_from_sensor, first * motion);
            CAPTURE(result.iterations, result.matches, error.angle, error.distance);
            CHECK(result.converged);
            CHECK(error.angle < 0.002);
            CHECK(error.distance < 0.02);
        }
    }
}

TEST_CASE("the registration reports a scene that does not fix the motion") {
    const auto floor = plane_scene(known_plane(0, 0, 2), 50000, 0, 0.0, 9);
    std::vector<Point4> normals;
    REQUIRE(cpu::find_normals(floor, {}, normals).ok());
    cpu::GaussianMap map({});
    RegistrationResult result;
    REQUIRE(map.align(floor, normals, {}, {}, result).ok());
    CHECK_FALSE(result.converged);  // an empty map
    CHECK(result.matches == 0);
    REQUIRE(map.insert(floor, normals, {}).ok());
    REQUIRE(map.align({}, {}, {}, {}, result).ok());
    CHECK_FALSE(result.converged);
    CHECK(map.align(floor, {}, {}, {}, result).code == StatusCode::kInvalidArgument);
    CHECK(map.align(floor, normals, {}, {.max_iterations = 0}, result).code ==
          StatusCode::kInvalidArgument);
    CHECK_THROWS_AS(cpu::GaussianMap({.leaf = 0}), std::invalid_argument);
}

TEST_CASE("the map forgets only the voxels that are far away") {
    std::vector<Point4> points;
    for (int x = -100; x < 100; ++x) {
        points.push_back({static_cast<float>(x) + 0.5F, 0.5F, 0.5F, 0});
    }
    const std::vector<Point4> normals(points.size(), Point4{0, 0, 1, 1});
    cpu::GaussianMap map({});
    REQUIRE(map.insert(points, normals, {}).ok());
    CHECK(map.size() == 200);
    map.remove_far({0.5, 0.5, 0.5}, 10.0);
    CHECK(map.size() == 21);
}
