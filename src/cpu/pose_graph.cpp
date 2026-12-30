#include "voxelrake/pose_graph.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace voxelrake {
namespace {

using Block = std::array<double, 36>;  // rows
using Block6 = std::array<double, 6>;
using Matrix3 = std::array<double, 9>;

Matrix3 cross(const Vector3& v) { return {0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0}; }
Matrix3 transposed(const Matrix3& m) {
    return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]};
}
Matrix3 multiply(const Matrix3& a, const Matrix3& b) {
    return (Pose{a, {}} * Pose{b, {}}).rotation;
}

// How log_rotation changes with a small turn on the right side: the inverse right Jacobian.
Matrix3 log_derivative(const Vector3& w) {
    const double angle = std::hypot(w[0], w[1], w[2]);
    const double c = angle < 1e-3 ? 1.0 / 12.0
                                  : 1.0 / (angle * angle) -
                                        (1.0 + std::cos(angle)) / (2.0 * angle * std::sin(angle));
    const Matrix3 k = cross(w);
    const Matrix3 kk = multiply(k, k);
    Matrix3 out{1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < 9; ++i) {
        out[i] += 0.5 * k[i] + c * kk[i];
    }
    return out;
}

// The six errors, rotation first, in sigmas, and their derivatives. A step of a node turns it
// around its own axes (first 3 values) and moves it along the axes of the map (last 3 values).
struct Linear {
    Block6 error{};
    Block by_a{}, by_b{};
};

void put(Block& block, int row, int column, const Matrix3& m, double scale) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            block[6 * (row + i) + column + j] = scale * m[3 * i + j];
        }
    }
}

Linear linearize(const GraphEdge& edge, const Pose& a, const Pose& b) {
    const Pose measured_inverse = inverse(edge.a_from_b);
    const Pose a_from_b = inverse(a) * b;
    const Pose difference = measured_inverse * a_from_b;
    const Vector3 turn = log_rotation(difference.rotation);
    const double rotation = 1.0 / edge.rotation_sigma;
    const double translation = 1.0 / edge.translation_sigma;
    Linear out;
    for (int k = 0; k < 3; ++k) {
        out.error[k] = rotation * turn[k];
        out.error[k + 3] = translation * difference.translation[k];
    }
    const Matrix3 derivative = log_derivative(turn);
    put(out.by_b, 0, 0, derivative, rotation);
    put(out.by_a, 0, 0, multiply(derivative, transposed(a_from_b.rotation)), -rotation);
    const Matrix3 to_error = multiply(measured_inverse.rotation, transposed(a.rotation));
    put(out.by_b, 3, 3, to_error, translation);
    put(out.by_a, 3, 3, to_error, -translation);
    put(out.by_a, 3, 0, multiply(measured_inverse.rotation, cross(a_from_b.translation)),
        translation);
    return out;
}

double squared(const Block6& v) {
    double sum = 0;
    for (const double x : v) {
        sum += x * x;
    }
    return sum;
}

// A correct edge with 6 errors has a squared error below this limit in 99 % of the cases (chi
// squared, 6 degrees of freedom).
constexpr double kSquaredLimit = 16.81;

// Scale s of dynamic covariance scaling. The edge has the weight s^2.
double robust_scale(double squared_error, double limit) {
    return std::min(1.0, 2.0 * limit / (limit + squared_error));
}
// The cost with s^2 as its derivative.
double edge_cost(const GraphEdge& edge, double squared_error, double limit) {
    if (!edge.robust || squared_error <= limit) {
        return squared_error;
    }
    return 3.0 * limit - 4.0 * limit * limit / (limit + squared_error);
}

double squared_error(const GraphEdge& edge, const std::vector<Pose>& poses) {
    const Pose d = inverse(edge.a_from_b) * inverse(poses[edge.a]) * poses[edge.b];
    const Vector3 w = log_rotation(d.rotation);
    double sum = 0;
    for (int k = 0; k < 3; ++k) {
        sum += std::pow(w[k] / edge.rotation_sigma, 2) +
               std::pow(d.translation[k] / edge.translation_sigma, 2);
    }
    return sum;
}

double graph_cost(const std::vector<GraphEdge>& edges, const std::vector<Pose>& poses,
                  double limit) {
    double sum = 0;
    for (const GraphEdge& edge : edges) {
        sum += edge_cost(edge, squared_error(edge, poses), limit);
    }
    return sum;
}

// --- Sparse Cholesky for a symmetric matrix of 6 x 6 blocks

class Solver {
public:
    explicit Solver(std::uint32_t nodes) : nodes_(nodes), diagonal_(nodes), right_(nodes) {}

    void clear() {
        std::fill(diagonal_.begin(), diagonal_.end(), Block{});
        std::fill(right_.begin(), right_.end(), Block6{});
        lower_.clear();
    }
    // Adds J_a^T J_a and the other products of one edge.
    void add(std::uint32_t a, std::uint32_t b, const Linear& l, double weight) {
        add_product(diagonal_[a], l.by_a, l.by_a, weight);
        add_product(diagonal_[b], l.by_b, l.by_b, weight);
        const bool in_order = a > b;
        Block& block = lower_.try_emplace({std::max(a, b), std::min(a, b)}).first->second;
        add_product(block, in_order ? l.by_a : l.by_b, in_order ? l.by_b : l.by_a, weight);
        for (int i = 0; i < 6; ++i) {
            for (int k = 0; k < 6; ++k) {
                right_[a][i] -= weight * l.by_a[6 * k + i] * l.error[k];
                right_[b][i] -= weight * l.by_b[6 * k + i] * l.error[k];
            }
        }
    }
    // Finds an elimination order that keeps the factor sparse. Only the edges have an effect on it.
    void order(const std::vector<GraphEdge>& edges) {
        std::vector<std::set<std::uint32_t>> near(nodes_);
        for (const GraphEdge& e : edges) {
            near[e.a].insert(e.b);
            near[e.b].insert(e.a);
        }
        std::set<std::pair<std::size_t, std::uint32_t>> queue;
        for (std::uint32_t i = 0; i < nodes_; ++i) {
            queue.insert({near[i].size(), i});
        }
        order_.clear();
        columns_.assign(nodes_, {});
        while (!queue.empty()) {
            const std::uint32_t i = queue.begin()->second;
            queue.erase(queue.begin());
            order_.push_back(i);
            columns_[i].assign(near[i].begin(), near[i].end());
            for (const std::uint32_t j : columns_[i]) {
                queue.erase({near[j].size(), j});
                near[j].erase(i);
                for (const std::uint32_t k : columns_[i]) {
                    if (k != j) {
                        near[j].insert(k);
                    }
                }
                queue.insert({near[j].size(), j});
            }
        }
    }
    // Solves (H + damping * diag(H)) x = right. False: the matrix is not positive.
    bool solve(double damping, std::vector<Block6>& x) const {
        std::vector<Block> pivots = diagonal_;
        for (Block& d : pivots) {
            for (int i = 0; i < 6; ++i) {
                d[7 * i] += damping * d[7 * i] + 1e-9;
            }
        }
        // values[i][k]: the block (columns_[i][k], i) of the rest matrix.
        std::vector<std::vector<Block>> values(nodes_);
        for (std::uint32_t i = 0; i < nodes_; ++i) {
            values[i].resize(columns_[i].size());
        }
        std::vector<std::uint32_t> rank(nodes_);
        for (std::uint32_t k = 0; k < nodes_; ++k) {
            rank[order_[k]] = k;
        }
        const auto block_at = [&](std::uint32_t row, std::uint32_t column) -> Block& {
            const auto& rows = columns_[column];
            const auto found = std::lower_bound(rows.begin(), rows.end(), row);
            return values[column][static_cast<std::size_t>(found - rows.begin())];
        };
        for (const auto& [key, block] : lower_) {
            const auto [row, column] = key;
            if (rank[column] < rank[row]) {
                block_at(row, column) = block;
            } else {
                Block& out = block_at(column, row);
                for (int i = 0; i < 6; ++i) {
                    for (int j = 0; j < 6; ++j) {
                        out[6 * j + i] = block[6 * i + j];
                    }
                }
            }
        }
        x = right_;
        for (const std::uint32_t i : order_) {
            if (!factor(pivots[i])) {
                return false;
            }
            forward(pivots[i], x[i]);
            auto& column = values[i];
            for (Block& block : column) {
                divide(pivots[i], block);
            }
            for (std::size_t p = 0; p < column.size(); ++p) {
                const std::uint32_t row = columns_[i][p];
                subtract_product(x[row], column[p], x[i]);
                subtract_square(pivots[row], column[p], column[p]);
                for (std::size_t q = 0; q < p; ++q) {
                    const std::uint32_t other = columns_[i][q];
                    if (rank[other] < rank[row]) {
                        subtract_square(block_at(row, other), column[p], column[q]);
                    } else {
                        subtract_square(block_at(other, row), column[q], column[p]);
                    }
                }
            }
        }
        for (auto it = order_.rbegin(); it != order_.rend(); ++it) {
            Block6& v = x[*it];
            for (std::size_t p = 0; p < columns_[*it].size(); ++p) {
                const Block6& other = x[columns_[*it][p]];
                for (int i = 0; i < 6; ++i) {
                    for (int k = 0; k < 6; ++k) {
                        v[i] -= values[*it][p][6 * k + i] * other[k];
                    }
                }
            }
            backward(pivots[*it], v);
        }
        return true;
    }
    void fix(std::uint32_t node) {
        for (int i = 0; i < 6; ++i) {
            diagonal_[node][7 * i] += 1e12;
        }
    }

private:
    static void add_product(Block& out, const Block& a, const Block& b, double weight) {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                double sum = 0;
                for (int k = 0; k < 6; ++k) {
                    sum += a[6 * k + i] * b[6 * k + j];
                }
                out[6 * i + j] += weight * sum;
            }
        }
    }
    static bool factor(Block& m) {  // m = L L^T, in the lower half
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j <= i; ++j) {
                double sum = m[6 * i + j];
                for (int k = 0; k < j; ++k) {
                    sum -= m[6 * i + k] * m[6 * j + k];
                }
                if (i != j) {
                    m[6 * i + j] = sum / m[7 * j];
                } else if (sum > 0) {
                    m[7 * i] = std::sqrt(sum);
                } else {
                    return false;
                }
            }
        }
        return true;
    }
    static void forward(const Block& l, Block6& v) {
        for (int i = 0; i < 6; ++i) {
            for (int k = 0; k < i; ++k) {
                v[i] -= l[6 * i + k] * v[k];
            }
            v[i] /= l[7 * i];
        }
    }
    static void backward(const Block& l, Block6& v) {
        for (int i = 5; i >= 0; --i) {
            for (int k = i + 1; k < 6; ++k) {
                v[i] -= l[6 * k + i] * v[k];
            }
            v[i] /= l[7 * i];
        }
    }
    static void divide(const Block& l, Block& m) {  // m = m L^-T
        for (int row = 0; row < 6; ++row) {
            for (int i = 0; i < 6; ++i) {
                for (int k = 0; k < i; ++k) {
                    m[6 * row + i] -= l[6 * i + k] * m[6 * row + k];
                }
                m[6 * row + i] /= l[7 * i];
            }
        }
    }
    static void subtract_square(Block& out, const Block& a, const Block& b) {  // out -= a b^T
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                for (int k = 0; k < 6; ++k) {
                    out[6 * i + j] -= a[6 * i + k] * b[6 * j + k];
                }
            }
        }
    }
    static void subtract_product(Block6& out, const Block& a, const Block6& v) {
        for (int i = 0; i < 6; ++i) {
            for (int k = 0; k < 6; ++k) {
                out[i] -= a[6 * i + k] * v[k];
            }
        }
    }

    std::uint32_t nodes_;
    std::vector<Block> diagonal_;
    std::vector<Block6> right_;
    std::map<std::pair<std::uint32_t, std::uint32_t>, Block> lower_;  // (row, column), row > column
    std::vector<std::uint32_t> order_;
    std::vector<std::vector<std::uint32_t>> columns_;  // sorted rows of each column of the factor
};

}  // namespace

std::uint32_t PoseGraph::add_node(const Pose& pose) {
    fixed_.push_back(poses_.empty());
    poses_.push_back(pose);
    return static_cast<std::uint32_t>(poses_.size() - 1);
}

void PoseGraph::add_edge(const GraphEdge& edge) {
    if (edge.a >= poses_.size() || edge.b >= poses_.size() || edge.a == edge.b ||
        !(edge.rotation_sigma > 0) || !(edge.translation_sigma > 0)) {
        throw std::invalid_argument("the edge of the pose graph is not valid");
    }
    edges_.push_back(edge);
}

double PoseGraph::weight(const GraphEdge& edge) const {
    const double s = robust_scale(squared_error(edge, poses_), kSquaredLimit);
    return s * s;
}

GraphResult PoseGraph::optimize(std::uint32_t max_iterations) {
    GraphResult result;
    if (poses_.size() < 2 || edges_.empty()) {
        result.converged = true;
        return result;
    }
    Solver solver(static_cast<std::uint32_t>(poses_.size()));
    solver.order(edges_);
    result.first_error = graph_cost(edges_, poses_, kSquaredLimit);
    // After a long drift, a correct loop has a very large error too. The first limit thus accepts
    // each loop, and it then decreases to its final value.
    double limit = kSquaredLimit;
    for (const GraphEdge& edge : edges_) {
        limit = edge.robust ? std::max(limit, squared_error(edge, poses_)) : limit;
    }
    double cost = graph_cost(edges_, poses_, limit);
    double damping = 1e-6;
    std::vector<Block6> step;
    while (result.iterations < max_iterations && !result.converged) {
        ++result.iterations;
        solver.clear();
        for (const GraphEdge& edge : edges_) {
            const Linear linear = linearize(edge, poses_[edge.a], poses_[edge.b]);
            const double s = edge.robust ? robust_scale(squared(linear.error), limit) : 1.0;
            solver.add(edge.a, edge.b, linear, s * s);
        }
        for (std::uint32_t i = 0; i < poses_.size(); ++i) {
            if (fixed_[i]) {
                solver.fix(i);
            }
        }
        const bool last_limit = limit == kSquaredLimit;
        const double tolerance = last_limit ? 1e-9 : 1e-3;
        bool better = false, settled = false;
        for (int attempt = 0; attempt < 12 && !better; ++attempt) {
            if (solver.solve(damping, step)) {
                std::vector<Pose> moved = poses_;
                for (std::size_t i = 0; i < moved.size(); ++i) {
                    if (fixed_[i]) {
                        continue;
                    }
                    const Block6& d = step[i];
                    moved[i] =
                        normalized({multiply(moved[i].rotation, exp_rotation({d[0], d[1], d[2]})),
                                    {moved[i].translation[0] + d[3], moved[i].translation[1] + d[4],
                                     moved[i].translation[2] + d[5]}});
                }
                const double next = graph_cost(edges_, moved, limit);
                if (next <= cost) {
                    better = true;
                    settled = cost - next <= tolerance * cost + 1e-12;
                    cost = next;
                    poses_ = std::move(moved);
                    damping = std::max(damping * 0.1, 1e-9);
                    break;
                }
            }
            damping *= 10;
        }
        if (settled || !better) {  // or no step makes the error smaller
            result.converged = last_limit;
            limit = std::max(limit / 2, kSquaredLimit);
            cost = graph_cost(edges_, poses_, limit);
            damping = 1e-6;
        }
    }
    result.last_error = cost;
    return result;
}

}  // namespace voxelrake
