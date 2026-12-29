#pragma once
// Pose graph on the host: poses that agree as well as possible with measured motions between them.
//
// Method: Levenberg-Marquardt on the sum of squared errors. The error of an edge is the difference
// between the measured motion and the motion between its two poses, divided by the sigmas. The
// linear equations go to a sparse Cholesky solver for 6 x 6 blocks with a minimum-degree order, so
// a long path with some loops takes a time that is almost proportional to its length.
//
// A wrong loop can bend the full map. An edge with `robust` loses its weight when its error is
// large: dynamic covariance scaling, Agarwal et al., "Robust Map Optimization Using Dynamic
// Covariance Scaling", ICRA 2013. The limit of this weight starts high and decreases, as in Yang et
// al., "Graduated Non-Convexity for Robust Spatial Perception", RA-L 2020.
#include <cstdint>
#include <span>
#include <vector>

#include "voxelrake/pose.hpp"

namespace voxelrake {

struct GraphEdge {
    std::uint32_t a, b;              // node numbers
    Pose a_from_b;                   // the measured motion
    double rotation_sigma = 0.01;    // radians
    double translation_sigma = 0.1;  // metres
    bool robust = false;
};

struct GraphResult {
    std::uint32_t iterations = 0;
    double first_error = 0;  // weighted sum of squares
    double last_error = 0;
    bool converged = false;
};

class PoseGraph {
public:
    std::uint32_t add_node(const Pose& pose);
    // Throws std::invalid_argument if a node is absent, a == b, or a sigma is not positive.
    void add_edge(const GraphEdge& edge);

    // A fixed node stays in its place. At the start, only node 0 is fixed. Each group of connected
    // nodes needs a fixed node.
    void set_fixed(std::uint32_t node, bool fixed) { fixed_.at(node) = fixed; }
    void set_pose(std::uint32_t node, const Pose& pose) { poses_.at(node) = pose; }

    GraphResult optimize(std::uint32_t max_iterations = 200);

    std::span<const Pose> poses() const { return poses_; }
    std::span<const GraphEdge> edges() const { return edges_; }
    // 0 to 1: the weight of a robust edge at the present poses. A low value means that the other
    // edges do not agree with it.
    double weight(const GraphEdge& edge) const;

private:
    std::vector<Pose> poses_;
    std::vector<bool> fixed_;
    std::vector<GraphEdge> edges_;
};

}  // namespace voxelrake
