#include <catch2/catch_test_macros.hpp>

#include "street.hpp"
#include "voxelrake/pose_graph.hpp"

using namespace voxelrake;

namespace {

// Two laps of a circle that goes up and down.
Pose on_circle(int i, int lap) {
    const double angle = 6.283185307179586 * i / lap;
    return make_pose({0.02 * std::sin(angle), 0.01, angle},
                     {50 * std::cos(angle), 50 * std::sin(angle), 2 * std::sin(2 * angle)});
}

struct Circle {
    PoseGraph graph;
    std::vector<Pose> truth;
};
// The motions have a constant error, so the path drifts.
Circle drifting_circle(int nodes, int lap, const Pose& error) {
    Circle out;
    for (int i = 0; i < nodes; ++i) {
        out.truth.push_back(inverse(on_circle(0, lap)) * on_circle(i, lap));
    }
    out.graph.add_node({});
    for (int i = 1; i < nodes; ++i) {
        const Pose motion = inverse(out.truth[i - 1]) * out.truth[i] * error;
        out.graph.add_node(out.graph.poses()[i - 1] * motion);
        out.graph.add_edge({static_cast<std::uint32_t>(i - 1), static_cast<std::uint32_t>(i),
                            motion, 0.002, 0.02});
    }
    return out;
}
double worst_error(const Circle& c) {
    double worst = 0;
    for (std::size_t i = 0; i < c.truth.size(); ++i) {
        worst = std::max(worst, pose_error(c.truth[i], c.graph.poses()[i]).distance);
    }
    return worst;
}
GraphEdge loop(const Circle& c, std::uint32_t a, std::uint32_t b) {
    return {a, b, inverse(c.truth[a]) * c.truth[b], 0.005, 0.05, true};
}

}  // namespace

TEST_CASE("exact motions do not change the poses") {
    Circle c = drifting_circle(50, 40, {});
    c.graph.add_edge(loop(c, 0, 40));
    const GraphResult result = c.graph.optimize();
    CHECK(result.converged);
    CHECK(result.last_error < 1e-12);
    CHECK(worst_error(c) < 1e-6);
}

TEST_CASE("the pose graph finds the poses again after a large disturbance") {
    // The measurements are exact, and only the start values are wrong.
    std::mt19937_64 random(1);
    std::normal_distribution<double> turn(0, 0.2), shift(0, 3);
    const Circle exact = drifting_circle(60, 40, {});
    PoseGraph graph;
    for (std::size_t i = 0; i < 60; ++i) {
        const Pose noise = make_pose({turn(random), turn(random), turn(random)},
                                     {shift(random), shift(random), shift(random)});
        graph.add_node(i == 0 ? exact.truth[0] : exact.truth[i] * noise);
    }
    for (const GraphEdge& edge : exact.graph.edges()) {
        graph.add_edge(edge);
    }
    for (std::uint32_t i = 0; i < 20; i += 5) {
        GraphEdge edge = loop(exact, i, i + 40);
        edge.robust = false;
        graph.add_edge(edge);
    }
    const GraphResult result = graph.optimize();
    CHECK(result.converged);
    CHECK(result.last_error < 1e-9);
    for (std::size_t i = 0; i < 60; ++i) {
        CHECK(pose_error(exact.truth[i], graph.poses()[i]).distance < 1e-5);
    }
}

TEST_CASE("correct loops decrease the drift of two laps") {
    // 0.2 % and 0.02 degrees for each step of 1.6 m.
    const Pose drift = make_pose({0.0001, 0, 0.0003}, {0.003, 0, 0.001});
    Circle c = drifting_circle(400, 200, drift);
    const double before = worst_error(c);
    REQUIRE(before > 3);
    for (std::uint32_t i = 0; i < 200; i += 10) {
        c.graph.add_edge(loop(c, i, i + 200));
    }
    const GraphResult result = c.graph.optimize();
    CAPTURE(before, worst_error(c), result.iterations);
    CHECK(result.converged);
    CHECK(worst_error(c) < 0.35 * before);
}

TEST_CASE("a wrong loop loses its weight and does not bend the map") {
    const Pose drift = make_pose({0.0001, 0, 0.0003}, {0.003, 0, 0.001});
    Circle good = drifting_circle(400, 200, drift);
    for (std::uint32_t i = 0; i < 200; i += 10) {
        good.graph.add_edge(loop(good, i, i + 200));
    }
    Circle bad = good;
    // Two places that are 100 m apart look the same.
    const GraphEdge wrong{50, 350, make_pose({0, 0, 0.1}, {1, 0, 0}), 0.005, 0.05, true};
    bad.graph.add_edge(wrong);
    good.graph.optimize();
    bad.graph.optimize();
    CAPTURE(worst_error(good), worst_error(bad), bad.graph.weight(wrong));
    CHECK(bad.graph.weight(wrong) < 0.01);
    CHECK(worst_error(bad) < worst_error(good) + 0.05);
    // Without the robust weight, the same loop destroys the map.
    Circle plain = drifting_circle(400, 200, drift);
    GraphEdge hard = wrong;
    hard.robust = false;
    plain.graph.add_edge(hard);
    plain.graph.optimize();
    CHECK(worst_error(plain) > 20);
}

TEST_CASE("the pose graph rejects bad edges and accepts an empty graph") {
    PoseGraph graph;
    CHECK(graph.optimize().converged);
    graph.add_node({});
    graph.add_node({});
    CHECK_THROWS_AS(graph.add_edge({0, 2, {}}), std::invalid_argument);
    CHECK_THROWS_AS(graph.add_edge({1, 1, {}}), std::invalid_argument);
    CHECK_THROWS_AS(graph.add_edge({0, 1, {}, 0}), std::invalid_argument);
    CHECK_THROWS_AS(graph.add_edge({0, 1, {}, 0.1, NAN}), std::invalid_argument);
}
