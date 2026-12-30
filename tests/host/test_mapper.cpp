#include <algorithm>
#include <catch2/catch_test_macros.hpp>

#include "town.hpp"
#include "voxelrake/cpu_registration.hpp"
#include "voxelrake/mapper.hpp"

using namespace voxelrake;

namespace {

MapperConfig town_config() {
    MapperConfig config;
    config.place.range = 40;
    return config;
}

struct Drive {
    Mapper mapper;
    std::vector<Pose> truth, odometry;

    explicit Drive(const MapperConfig& config = town_config()) : mapper(config) {}

    // Drives from `first` to `last` metres. Each step has a constant error.
    void run(Town& town, double first, double last, const Pose& error, double side_turn = 0) {
        for (double s = first; (last > first) == (s < last); s += last > first ? 2.5 : -2.5) {
            const Pose pose = Town::pose(s) * make_pose({0, 0, side_turn}, {});
            const bool start = s == first;
            odometry.push_back(start ? make_pose({0, 0, 0.7}, {5, 6, 7})
                                     : odometry.back() * inverse(truth.back()) * pose * error);
            truth.push_back(pose);
            const std::vector<Point4> points = town.scan(pose, 8000);
            std::vector<Point4> normals;
            REQUIRE(cpu::find_normals(points, {}, normals).ok());
            REQUIRE(mapper.add(points, normals, odometry.back(), start).ok());
        }
    }
    double worst_error() const {
        const auto poses = mapper.scan_poses();
        double worst = 0;
        for (std::size_t i = 0; i < poses.size(); ++i) {
            const Pose expected = inverse(truth[0]) * truth[i];
            worst = std::max(worst, pose_error(expected, poses[i].map_from_sensor).distance);
        }
        return worst;
    }
    // Loops in the graph that are wrong by more than 0.5 m.
    int wrong_loops() const {
        int wrong = 0;
        for (const Loop& loop : mapper.loops()) {
            const Pose expected = inverse(truth[mapper.keyframes()[loop.from].scan]) *
                                  truth[mapper.keyframes()[loop.to].scan];
            wrong += loop.used && pose_error(expected, loop.from_to).distance > 0.5 ? 1 : 0;
        }
        return wrong;
    }
    int used_loops() const {
        return static_cast<int>(std::ranges::count_if(mapper.loops(), &Loop::used));
    }
};

const Pose kDrift = make_pose({0.0002, 0.0002, 0.001}, {0.01, 0, 0});

}  // namespace

TEST_CASE("the place finder finds the same place with a different heading") {
    Town town(3);
    PlaceConfig config;
    config.range = 40;
    PlaceFinder finder(config);
    for (double s = 0; s < Town::kLap; s += 10) {
        finder.add(town.scan(Town::pose(s), 8000));
    }
    const std::uint32_t places = finder.size();
    for (std::uint32_t i = 0; i < places; i += 3) {
        const double turn = 0.4 * i - 2.8;
        const Pose pose = Town::pose(10.0 * i) * make_pose({0, 0, turn}, {0.5, 0.3, 0});
        const std::uint32_t query = finder.add(town.scan(pose, 8000));
        std::vector<bool> allowed(finder.size());
        std::fill(allowed.begin(), allowed.begin() + places, true);
        const auto found = finder.find(query, allowed, 3);
        REQUIRE(found.size() == 3);
        CAPTURE(i, found[0].distance, found[1].distance);
        CHECK(found[0].place == i);
        const double error = std::remainder(found[0].turn - turn, 6.283185307179586);
        CHECK(std::abs(error) < 0.11);
    }
}

TEST_CASE("the mapper closes the loop of a second lap") {
    Town town(3);
    Drive drive;
    drive.run(town, 0, 1.4 * Town::kLap, kDrift);
    double before = 0;
    for (std::size_t i = 0; i < drive.truth.size(); ++i) {
        const Pose expected = inverse(drive.truth[0]) * drive.truth[i];
        const Pose path = inverse(drive.odometry[0]) * drive.odometry[i];
        before = std::max(before, pose_error(expected, path).distance);
    }
    CAPTURE(before, drive.worst_error(), drive.used_loops(), drive.mapper.loops().size());
    REQUIRE(before > 3);
    CHECK(drive.used_loops() >= 5);
    CHECK(drive.wrong_loops() == 0);
    CHECK(drive.worst_error() < before / 3);
}

TEST_CASE("the mapper closes a loop in the opposite direction") {
    Town town(3);
    Drive drive;
    drive.run(town, 0, 100, {});
    drive.run(town, 95, 0, {}, 3.14159);
    CAPTURE(drive.used_loops(), drive.mapper.loops().size());
    CHECK(drive.used_loops() >= 5);
    CHECK(drive.wrong_loops() == 0);
    CHECK(drive.mapper.scan_poses().back().part == 0);
    CHECK(drive.worst_error() < 0.3);
}

TEST_CASE("the mapper connects two drives with different start positions") {
    Town town(5);
    Drive drive;
    drive.run(town, 0, 150, {});
    drive.run(town, 60, 140, {});
    CHECK(drive.wrong_loops() == 0);
    CHECK(drive.mapper.scan_poses().back().part == 0);
    CHECK(drive.worst_error() < 0.3);
}

TEST_CASE("the mapper does not connect different towns") {
    // The towns have the same roads and other houses. The limit of the place distance does most of
    // this work: without it, the registration can accept some of these pairs, because the road and
    // the two rows of houses fit.
    Drive drive;
    for (std::uint64_t seed = 10; seed < 14; ++seed) {
        Town town(seed);
        drive.run(town, 0, 250, {});
    }
    CHECK(drive.mapper.keyframes().size() > 150);
    CHECK(drive.used_loops() == 0);
    CHECK(drive.mapper.scan_poses().back().part != 0);
}

TEST_CASE("wrong loops with a small misfit do not change the map if they do not agree") {
    // This aligner accepts each candidate and gives it a random pose.
    std::mt19937_64 random(8);
    std::uniform_real_distribution<double> shift(-20, 20), turn(-3, 3);
    const Aligner wrong = [&](std::span<const CloudView>, const CloudView&, const MapConfig&,
                              const RegistrationConfig&, RegistrationResult& result) {
        result = {make_pose({0, 0, turn(random)}, {shift(random), shift(random), 0}), 5, 5000, 0.05,
                  true};
        return Status::success();
    };
    MapperConfig config = town_config();
    config.max_place_distance = 1;
    Mapper mapper(config, wrong);
    Town town(3);
    std::vector<Pose> path;
    for (double s = 0; s < 1.5 * Town::kLap; s += 6) {
        const Pose pose = Town::pose(s);
        path.push_back(pose);
        const std::vector<Point4> points = town.scan(pose, 3000);
        REQUIRE(mapper.add(points, points, pose).ok());
    }
    CHECK(mapper.loops().size() > 150);
    CHECK(std::ranges::all_of(mapper.loops(), &Loop::aligned));
    CHECK(std::ranges::none_of(mapper.loops(), &Loop::used));
    const auto poses = mapper.scan_poses();
    for (std::size_t i = 0; i < poses.size(); ++i) {
        CHECK(pose_error(inverse(path[0]) * path[i], poses[i].map_from_sensor).distance < 1e-9);
    }
}

TEST_CASE("the map has the points of the town at the correct positions") {
    Town town(3);
    Drive drive;
    drive.run(town, 0, 40, {});
    const std::vector<Point4> all = drive.mapper.map_points(0.5F);
    const std::vector<Point4> stable = drive.mapper.map_points(0.5F, 0, 3);
    CHECK(stable.size() < all.size());
    REQUIRE(stable.size() > 1000);
    std::size_t road = 0;
    for (const Point4& p : stable) {
        CHECK(p.w >= 3);
        road += std::abs(p.z + 2) < 0.1 ? 1 : 0;  // the sensor starts 2 m above the road
    }
    CHECK(road > 500);
    CHECK_THROWS_AS(drive.mapper.map_points(0), std::invalid_argument);
}

TEST_CASE("the mapper and the place finder reject bad input") {
    MapperConfig config;
    config.keyframe_distance = 0;
    CHECK_THROWS_AS(Mapper(config), std::invalid_argument);
    PlaceConfig place;
    place.rings = 0;
    CHECK_THROWS_AS(PlaceFinder(place), std::invalid_argument);
    Mapper mapper;
    const std::vector<Point4> one(1);
    CHECK_FALSE(mapper.add(one, {}, {}).ok());
    CHECK(mapper.add({}, {}, {}).ok());  // an empty scan is a valid scan
    CHECK(mapper.scan_poses().size() == 1);
}
