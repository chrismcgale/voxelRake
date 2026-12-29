#include "voxelrake/place_finder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace voxelrake {
namespace {
constexpr double kTurn = 6.283185307179586;
}

PlaceFinder::PlaceFinder(const PlaceConfig& config) : config_(config) {
    if (config.rings == 0 || config.sectors == 0 || config.rings > 1000 || config.sectors > 1000 ||
        !(config.range > 0) || !std::isfinite(config.range) ||
        !std::isfinite(config.height_offset) || config.max_compared == 0) {
        throw std::invalid_argument("the place configuration is not valid");
    }
}

std::uint32_t PlaceFinder::add(std::span<const Point4> points) {
    const std::uint32_t rings = config_.rings, sectors = config_.sectors;
    std::vector<float> grid(static_cast<std::size_t>(rings) * sectors);
    for (const Point4& p : points) {
        const float distance = std::hypot(p.x, p.y);
        if (!(distance < config_.range) || !std::isfinite(p.z)) {
            continue;
        }
        const double angle = std::atan2(p.y, p.x) / kTurn;  // -0.5 to 0.5
        const auto sector = std::min(
            sectors - 1, static_cast<std::uint32_t>((angle < 0 ? angle + 1 : angle) * sectors));
        const auto ring =
            std::min(rings - 1, static_cast<std::uint32_t>(distance / config_.range * rings));
        float& cell = grid[static_cast<std::size_t>(sector) * rings + ring];
        cell = std::max(cell, p.z + config_.height_offset);
    }
    std::vector<float> key(rings);
    for (std::uint32_t s = 0; s < sectors; ++s) {
        float* row = grid.data() + static_cast<std::size_t>(s) * rings;
        float sum = 0;
        for (std::uint32_t r = 0; r < rings; ++r) {
            key[r] += row[r] / static_cast<float>(sectors);
            sum += row[r] * row[r];
        }
        const float scale = sum > 0 ? 1.0F / std::sqrt(sum) : 0.0F;
        for (std::uint32_t r = 0; r < rings; ++r) {
            row[r] *= scale;
        }
    }
    grids_.push_back(std::move(grid));
    ring_keys_.push_back(std::move(key));
    return size() - 1;
}

PlaceCandidate PlaceFinder::compare(std::uint32_t place, std::uint32_t query) const {
    const std::uint32_t rings = config_.rings, sectors = config_.sectors;
    const std::vector<float>&a = grids_[place], &b = grids_[query];
    PlaceCandidate best{place, 0, 2.0};
    for (std::uint32_t shift = 0; shift < sectors; ++shift) {
        // A turn of the sensor to the left by `shift` sectors moves an object that many sectors to
        // the right in the scan.
        double sum = 0;
        std::uint32_t used = 0;
        for (std::uint32_t s = 0; s < sectors; ++s) {
            const float* x = a.data() + static_cast<std::size_t>((s + shift) % sectors) * rings;
            const float* y = b.data() + static_cast<std::size_t>(s) * rings;
            float dot = 0, xx = 0, yy = 0;
            for (std::uint32_t r = 0; r < rings; ++r) {
                dot += x[r] * y[r];
                xx += x[r];
                yy += y[r];
            }
            if (xx > 0 || yy > 0) {
                ++used;
                sum += dot;
            }
        }
        const double distance = used == 0 ? 1.0 : 1.0 - sum / used;
        if (distance < best.distance) {
            best.distance = distance;
            best.turn = kTurn * shift / sectors;
        }
    }
    if (best.turn > kTurn / 2) {
        best.turn -= kTurn;
    }
    return best;
}

std::vector<PlaceCandidate> PlaceFinder::find(std::uint32_t query, const std::vector<bool>& allowed,
                                              std::uint32_t count) const {
    if (query >= size() || allowed.size() != size()) {
        throw std::invalid_argument("the search for a place is not valid");
    }
    std::vector<std::pair<double, std::uint32_t>> nearest;
    for (std::uint32_t i = 0; i < size(); ++i) {
        if (allowed[i] && i != query) {
            double sum = 0;
            for (std::uint32_t r = 0; r < config_.rings; ++r) {
                const double d = ring_keys_[i][r] - ring_keys_[query][r];
                sum += d * d;
            }
            nearest.emplace_back(sum, i);
        }
    }
    const std::size_t compared = std::min<std::size_t>(nearest.size(), config_.max_compared);
    std::partial_sort(nearest.begin(), nearest.begin() + static_cast<std::ptrdiff_t>(compared),
                      nearest.end());
    std::vector<PlaceCandidate> found;
    for (std::size_t i = 0; i < compared; ++i) {
        found.push_back(compare(nearest[i].second, query));
    }
    std::sort(found.begin(), found.end(), [](const PlaceCandidate& a, const PlaceCandidate& b) {
        return a.distance != b.distance ? a.distance < b.distance : a.place < b.place;
    });
    found.resize(std::min<std::size_t>(found.size(), count));
    return found;
}

}  // namespace voxelrake
