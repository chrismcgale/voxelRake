#pragma once
// Clusters from all pairs of points and a breadth-first search. It uses no grid and no code of the
// library.
#include <cmath>
#include <cstdint>
#include <vector>

#include "voxelrake/voxel_key.hpp"

struct OracleClusters {
    std::vector<std::uint32_t> labels, counts;
    std::uint64_t pairs = 0;
};

inline OracleClusters cluster_oracle(const std::vector<voxelrake::Point4>& points, float radius,
                                     std::uint32_t min_points) {
    constexpr std::uint32_t kNone = 0xffffffffU;
    const auto n = static_cast<std::uint32_t>(points.size());
    std::vector<std::vector<std::uint32_t>> near(n);
    OracleClusters out;
    for (std::uint32_t i = 0; i < n; ++i) {
        for (std::uint32_t j = i + 1; j < n; ++j) {
            // "Within the radius" is defined on rounded float values. The volatile variables stop
            // the compiler from fusing two operations.
            const volatile float dx = points[i].x - points[j].x;
            const volatile float dy = points[i].y - points[j].y;
            const volatile float dz = points[i].z - points[j].z;
            const volatile float xx = dx * dx;
            const volatile float yy = dy * dy;
            const volatile float zz = dz * dz;
            const volatile float xy = xx + yy;
            const volatile float sum = xy + zz;
            const volatile float limit = radius * radius;
            if (sum <= limit) {
                near[i].push_back(j);
                near[j].push_back(i);
                ++out.pairs;
            }
        }
    }
    out.labels.assign(n, kNone);
    std::vector<bool> seen(n, false);
    for (std::uint32_t i = 0; i < n; ++i) {
        if (seen[i]) {
            continue;
        }
        std::vector<std::uint32_t> members{i};
        seen[i] = true;
        for (std::size_t m = 0; m < members.size(); ++m) {
            for (const std::uint32_t j : near[members[m]]) {
                if (!seen[j]) {
                    seen[j] = true;
                    members.push_back(j);
                }
            }
        }
        if (members.size() < min_points) {
            continue;
        }
        for (const std::uint32_t m : members) {
            out.labels[m] = static_cast<std::uint32_t>(out.counts.size());
        }
        out.counts.push_back(static_cast<std::uint32_t>(members.size()));
    }
    return out;
}
