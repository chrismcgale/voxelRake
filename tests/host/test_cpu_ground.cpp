#include <catch2/catch_test_macros.hpp>

#include "planes.hpp"
#include "voxelrake/cpu_ground.hpp"

using namespace voxelrake;

namespace {

// Largest height difference between two planes in the fit range.
double plane_error(const GroundPlane& found, const KnownPlane& known, double range) {
    double worst = 0;
    for (int k = 0; k < 16; ++k) {
        const double x = range * std::cos(k * 0.3927);
        const double y = range * std::sin(k * 0.3927);
        const KnownPlane f{found.nx, found.ny, found.nz, found.d};
        worst = std::max(worst, std::fabs(plane_z(f, x, y) - plane_z(known, x, y)));
    }
    return worst;
}

}  // namespace

TEST_CASE("the ground fit finds a plane with a known tilt and noise") {
    for (const double tilt : {0.0, 0.03, 0.1, 0.25}) {
        for (const double noise : {0.0, 0.02, 0.05}) {
            CAPTURE(tilt, noise);
            const KnownPlane known = known_plane(tilt, 0.7, 2.1);
            GroundPlane plane;
            REQUIRE(cpu::fit_ground(plane_scene(known, 40000, 40000, noise, 3), {}, plane).ok());
            REQUIRE(plane.inliers > 10000);
            // Least squares on approximately 14,000 points: the standard error of the height at
            // the border of the range is below noise * 0.02. The integer steps add 1 mm at most.
            CHECK(plane_error(plane, known, 40) < 0.002 + 0.1 * noise);
            CHECK(std::fabs(plane.nx * plane.nx + plane.ny * plane.ny + plane.nz * plane.nz - 1) <
                  1e-6);
        }
    }
}

TEST_CASE("the ground fit ignores a larger surface above the ground") {
    // A flat roof with 1.5 times more points than the ground, 3 m above it. The score of the roof
    // is roof - ground, so the method fails when the roof has more than 2 times the ground points.
    const KnownPlane ground = known_plane(0.02, 0, 2.0);
    auto points = plane_scene(ground, 20000, 0, 0.02, 4);
    const auto roof = plane_scene(known_plane(0.02, 0, -1.0), 30000, 0, 0.02, 5);
    points.insert(points.end(), roof.begin(), roof.end());
    GroundPlane plane;
    REQUIRE(cpu::fit_ground(points, {}, plane).ok());
    CHECK(plane_error(plane, ground, 40) < 0.01);
}

TEST_CASE("the ground fit reports that there is no plane") {
    GroundPlane plane;
    REQUIRE(cpu::fit_ground({}, {}, plane).ok());
    CHECK(plane.inliers == 0);
    // A vertical wall only.
    std::vector<Point4> wall;
    for (int i = 0; i < 10000; ++i) {
        wall.push_back(
            {5.0F, static_cast<float>(i % 100) * 0.1F, static_cast<float>(i / 100) * 0.1F, 0});
    }
    REQUIRE(cpu::fit_ground(wall, {}, plane).ok());
    CHECK(plane.inliers == 0);
    // One point many times, NaN, and points out of the fit range.
    for (const Point4 p :
         {Point4{1, 1, -2, 0}, {NAN, 0, 0, 0}, {INFINITY, 0, 0, 0}, {300, 0, -2, 0}}) {
        REQUIRE(cpu::fit_ground(std::vector<Point4>(5000, p), {}, plane).ok());
        CHECK(plane.inliers == 0);
    }
}

TEST_CASE("the ground fit rejects bad configurations") {
    const std::vector<Point4> points(10, {1, 2, 3, 0});
    GroundPlane plane;
    for (const GroundConfig bad : {GroundConfig{.tolerance = 0},
                                   {.tolerance = NAN},
                                   {.max_range = 501},
                                   {.max_range = -1},
                                   {.min_normal_z = 0},
                                   {.min_normal_z = 1.5F},
                                   {.hypotheses = 0},
                                   {.hypotheses = 5000},
                                   {.score_points = 0},
                                   {.refinements = 17}}) {
        CHECK(cpu::fit_ground(points, bad, plane).code == StatusCode::kInvalidArgument);
    }
}

TEST_CASE("the height selection keeps the open interval and the order") {
    const GroundPlane flat{0, 0, 1, 2, 1};
    const std::vector<Point4> points{{0, 0, -2, 0}, {1, 0, -1.5F, 0}, {2, 0, 0, 0},
                                     {3, 0, 1, 0},  {4, 0, NAN, 0},   {5, 0, 0.5F, 0}};
    std::vector<Point4> out;
    cpu::select_heights(points, flat, 0.5F, 3.0F, out);
    REQUIRE(out.size() == 2);
    CHECK(out[0].x == 2);
    CHECK(out[1].x == 5);
}
