#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <numbers>
#include <random>

#include "voxelrake/cpu_boxes.hpp"

using namespace voxelrake;

namespace {

// Two sides and the roof edge of a car, as a LiDAR sees them, with noise.
std::vector<Point4> two_sides(double x, double y, double length, double width, double yaw,
                              double noise, std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<double> unit(-0.5, 0.5);
    std::normal_distribution<double> error(0, 1);
    std::vector<Point4> points;
    for (int i = 0; i < 600; ++i) {
        const bool side = i % 3 != 0;
        const double u = side ? unit(random) * length : length / 2;
        const double v = side ? width / 2 : unit(random) * width;
        const double un = u + noise * error(random);
        const double vn = v + noise * error(random);
        points.push_back({static_cast<float>(x + un * std::cos(yaw) - vn * std::sin(yaw)),
                          static_cast<float>(y + un * std::sin(yaw) + vn * std::cos(yaw)),
                          static_cast<float>(1.5 * unit(random)), 0});
    }
    return points;
}

}  // namespace

TEST_CASE("a box has the position, the size and the direction of a car") {
    constexpr double kPi = std::numbers::pi;
    for (int k = 0; k < 40; ++k) {
        const double yaw = kPi * k / 40;
        CAPTURE(yaw);
        const auto points = two_sides(12, -7, 4.5, 1.9, yaw, 0.01, k);
        std::vector<ObjectBox> boxes;
        REQUIRE(cpu::fit_boxes(points, std::vector<std::uint32_t>(points.size(), 0), 1, {}, boxes)
                    .ok());
        REQUIRE(boxes.size() == 1);
        const ObjectBox& box = boxes[0];
        const double turn = std::remainder(box.yaw - yaw, kPi);
        // Half of a direction step is 1.4 degrees; the noise can move the result one step.
        CHECK(std::fabs(turn) < 4.3 * kPi / 180);
        CHECK(std::fabs(box.x - 12) < 0.2);
        CHECK(std::fabs(box.y + 7) < 0.2);
        CHECK(std::fabs(box.length - 4.5) < 0.25);
        CHECK(std::fabs(box.width - 1.9) < 0.4);
        CHECK(box.points == 600);
        CHECK(box.yaw >= 0);
        CHECK(box.yaw < static_cast<float>(kPi));
    }
}

TEST_CASE("each point is in its box") {
    std::mt19937_64 random(3);
    std::normal_distribution<float> position(0, 5);
    std::vector<Point4> points;
    std::vector<std::uint32_t> labels;
    for (int i = 0; i < 3000; ++i) {
        points.push_back({position(random), position(random), position(random), 0});
        labels.push_back(static_cast<std::uint32_t>(i % 100));
    }
    std::vector<ObjectBox> boxes;
    REQUIRE(cpu::fit_boxes(points, labels, 100, {}, boxes).ok());
    int outside = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const ObjectBox& b = boxes[labels[i]];
        const double dx = points[i].x - b.x;
        const double dy = points[i].y - b.y;
        const double u = dx * std::cos(b.yaw) + dy * std::sin(b.yaw);
        const double v = -dx * std::sin(b.yaw) + dy * std::cos(b.yaw);
        outside += std::fabs(u) > b.length / 2 + 0.005 || std::fabs(v) > b.width / 2 + 0.005 ||
                   std::fabs(points[i].z - b.z) > b.height / 2 + 0.005;
    }
    CHECK(outside == 0);
}

TEST_CASE("the boxes ignore points without a cluster and bad points") {
    const std::vector<Point4> points{
        {1, 1, 1, 0}, {2, 1, 1, 0}, {NAN, 0, 0, 0}, {1e9F, 0, 0, 0}, {50, 50, 50, 0}};
    const std::vector<std::uint32_t> labels{0, 0, 0, 0, 0xffffffffU};
    std::vector<ObjectBox> boxes;
    REQUIRE(cpu::fit_boxes(points, labels, 2, {}, boxes).ok());
    REQUIRE(boxes.size() == 2);
    CHECK(boxes[0].points == 2);
    CHECK(boxes[0].length == 1.0F);
    CHECK(boxes[0].x == 1.5F);
    CHECK(boxes[1].points == 0);
    CHECK(cpu::fit_boxes(points, {}, 2, {}, boxes).code == StatusCode::kInvalidArgument);
    CHECK(cpu::fit_boxes(points, labels, 2, {.edge = NAN}, boxes).code ==
          StatusCode::kInvalidArgument);
}
