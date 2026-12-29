#include <algorithm>
#include <bit>

#include "../common/cluster_math.hpp"
#include "../common/registration_math.hpp"
#include "grid_lookup.cuh"
#include "voxelrake/gaussian_map.hpp"
#include "work.cuh"

namespace voxelrake {
namespace detail {
namespace {

__global__ void normals_kernel(GridView grid, NormalConfig config, Point4* normals) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= grid.size) {
        return;
    }
    Spread spread{};
    if (grid.keys[s] != kRejectedKey) {
        const Point4 p = grid.points[s];
        const float squared_radius = config.radius * config.radius;
        const Cell cell = cell_of_key(grid.keys[s], grid.cells.axis_bits);
        for (int k = 0; k < 27; ++k) {
            const CellRange range =
                find_cell(grid, neighbour_key(cell, near_cell(k), grid.cells.axis_bits));
            for (std::uint32_t t = range.begin; t < range.end; ++t) {
                if (within(p, grid.points[t], squared_radius)) {
                    add_neighbour(spread, p, grid.points[t]);
                }
            }
        }
    }
    normals[grid.order[s]] = normal_of(spread, config);
}

inline constexpr std::uint32_t kNoSlot = ~0U;

__device__ __forceinline__ std::uint32_t find_slot(const MapView& map, std::uint64_t key) {
    if (key == kRejectedKey) {
        return kNoSlot;
    }
    // The table is at most half full, so an empty slot ends each search.
    for (std::uint32_t slot = static_cast<std::uint32_t>(mix_bits(key)) & map.slot_mask;;
         slot = (slot + 1) & map.slot_mask) {
        const std::uint64_t found = map.keys[slot];
        if (found == key) {
            return slot;
        }
        if (found == kRejectedKey) {
            return kNoSlot;
        }
    }
}

// Reserves a slot for the key. When the map has too many voxels, it stops: the caller then removes
// the new empty voxels again.
__device__ __forceinline__ void reserve_slot(const MapView& map, std::uint64_t key,
                                             std::uint32_t max_voxels, std::uint32_t* voxels) {
    std::uint32_t slot = static_cast<std::uint32_t>(mix_bits(key)) & map.slot_mask;
    for (std::uint32_t probes = 0; probes <= map.slot_mask; ++probes) {
        std::uint64_t found = load_state(&map.keys[slot]);
        if (found == kRejectedKey) {
            if (load_state(voxels) > max_voxels) {
                return;
            }
            found = atomicCAS(reinterpret_cast<unsigned long long*>(&map.keys[slot]),
                              static_cast<unsigned long long>(kRejectedKey),
                              static_cast<unsigned long long>(key));
            if (found == kRejectedKey) {
                atomicAdd(voxels, 1U);
                return;
            }
        }
        if (found == key) {
            return;
        }
        slot = (slot + 1) & map.slot_mask;
    }
}

__global__ void reserve_kernel(const Point4* points, std::uint32_t n, Transform pose, MapView map,
                               std::uint32_t max_voxels, std::uint32_t* voxels) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !in_registration_range(points[i])) {
        return;
    }
    const std::uint64_t key = locate(rotate(pose, points[i]), pose.t, map.config).key;
    if (key != kRejectedKey) {
        reserve_slot(map, key, max_voxels, voxels);
    }
}

// The signed sums are added as unsigned numbers: the bits are the same.
__device__ __forceinline__ void atomic_add(GaussianSums* sum, const GaussianSums& g) {
    static_assert(sizeof(GaussianSums) == 10 * sizeof(unsigned long long));
    auto* const out = reinterpret_cast<unsigned long long*>(sum);
    const auto* const in = reinterpret_cast<const unsigned long long*>(&g);
    for (int k = 0; k < 10; ++k) {
        atomicAdd(&out[k], in[k]);
    }
}

__global__ void add_points_kernel(const Point4* points, const Point4* normals, std::uint32_t n,
                                  Transform pose, MapView map) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !in_registration_range(points[i])) {
        return;
    }
    const MapPoint where = locate(rotate(pose, points[i]), pose.t, map.config);
    const std::uint32_t slot = find_slot(map, where.key);
    if (slot != kNoSlot) {
        atomic_add(&map.sums[slot],
                   point_gaussian(where, flat_covariance(rotate(pose, normals[i]))));
    }
}

// Copies the voxels that have points and are near the position to an empty table.
__global__ void copy_near_kernel(MapView from, MapView to, double x, double y, double z,
                                 double squared_range, std::uint32_t* voxels) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s > from.slot_mask || from.keys[s] == kRejectedKey || from.sums[s].n == 0) {
        return;
    }
    const double position[3] = {x, y, z};
    const std::uint64_t key = from.keys[s];
    if (!is_near(key, position, squared_range, from.config)) {
        return;
    }
    std::uint32_t slot = static_cast<std::uint32_t>(mix_bits(key)) & to.slot_mask;
    while (atomicCAS(reinterpret_cast<unsigned long long*>(&to.keys[slot]),
                     static_cast<unsigned long long>(kRejectedKey),
                     static_cast<unsigned long long>(key)) != kRejectedKey) {
        slot = (slot + 1) & to.slot_mask;  // each key comes one time, so it is a different key
    }
    to.sums[slot] = from.sums[s];
    atomicAdd(voxels, 1U);
}

__global__ void equations_kernel(const Point4* points, const Point4* normals, std::uint32_t n,
                                 Transform pose, MapView map, float kernel, bool use_adjacent,
                                 NormalEquations* sum) {
    __shared__ std::int64_t warp_sums[kWarps][kEquationTerms];
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    NormalEquations one{};
    if (i < n && in_registration_range(points[i])) {
        const Point4 q = rotate(pose, points[i]);
        const MapPoint where = locate(q, pose.t, map.config);
        std::uint64_t key = where.key;
        std::uint32_t slot = find_slot(map, key);
        for (int rank = 0; use_adjacent && slot == kNoSlot && rank < 3; ++rank) {
            key = adjacent_key(where, rank, map.config);
            slot = find_slot(map, key);
        }
        if (slot != kNoSlot) {
            const GaussianSums voxel = map.sums[slot];
            one = point_equations(q, relative_mean(voxel, key, pose.t, map.config),
                                  mean_covariance(voxel), flat_covariance(rotate(pose, normals[i])),
                                  kernel);
        }
    }
    const std::uint32_t lane = threadIdx.x % kWarpSize;
    const std::uint32_t warp = threadIdx.x / kWarpSize;
    for (std::uint32_t t = 0; t < kEquationTerms; ++t) {
        std::int64_t value = one.terms[t];
        for (std::uint32_t distance = kWarpSize / 2; distance > 0; distance /= 2) {
            value += __shfl_xor_sync(0xffffffffU, value, distance);
        }
        if (lane == 0) {
            warp_sums[warp][t] = value;
        }
    }
    __syncthreads();
    if (threadIdx.x < kEquationTerms) {
        std::int64_t value = 0;
        for (std::uint32_t w = 0; w < kWarps; ++w) {
            value += warp_sums[w][threadIdx.x];
        }
        atomicAdd(reinterpret_cast<unsigned long long*>(&sum->terms[threadIdx.x]),
                  static_cast<unsigned long long>(value));
    }
}

}  // namespace
}  // namespace detail

NormalFinder::NormalFinder(std::uint32_t max_points)
    : max_points_(max_points), grid_(max_points), normals_(max_points) {}

Status NormalFinder::run(DeviceSpan<const Point4> points, const NormalConfig& config,
                         cudaStream_t stream) noexcept {
    points_ = 0;
    if (!is_valid(config) || (points.data == nullptr && points.size != 0)) {
        return Status::invalid_argument();
    }
    if (points.size > max_points_) {
        return Status::capacity(points.size);
    }
    const Status status =
        grid_.build(points, detail::grid_cells(config.radius, config.axis_bits), stream);
    if (!status.ok()) {
        return status;
    }
    detail::Work work(stream);
    work.launch(detail::blocks_for(points.size, detail::kThreads), detail::normals_kernel,
                grid_.view(), config, normals_.data());
    points_ = work.ok() ? points.size : 0;
    return work.status();
}

namespace {

std::uint32_t slots_for(const GaussianMapLimits& limits) {
    if (limits.max_voxels > (1U << 30)) {
        throw std::invalid_argument("the map has too many voxels");
    }
    return std::bit_ceil(std::max(limits.max_voxels, 128U) * 2);
}

}  // namespace

GaussianMap::GaussianMap(const MapConfig& config, const GaussianMapLimits& limits)
    : config_(config),
      limits_(limits),
      slot_count_(slots_for(limits)),
      keys_(slot_count_),
      spare_keys_(slot_count_),
      sums_(slot_count_),
      spare_sums_(slot_count_),
      device_count_(1),
      equations_(detail::kEquationTerms),
      host_count_(1),
      host_equations_(detail::kEquationTerms) {
    if (!is_valid(config)) {
        throw std::invalid_argument("the map configuration is not valid");
    }
}

detail::MapView GaussianMap::view() const {
    return {keys_.data(), sums_.data(), slot_count_ - 1, config_};
}

Status GaussianMap::clear(cudaStream_t stream) noexcept {
    detail::Work work(stream);
    work.fill_bytes(keys_.data(), 0xff, slot_count_);
    work.fill_bytes(sums_.data(), 0, slot_count_);
    voxels_ = 0;
    ready_ = work.ok();
    return work.status();
}

Status GaussianMap::insert(DeviceSpan<const Point4> points, DeviceSpan<const Point4> normals,
                           const Pose& map_from_sensor, cudaStream_t stream) noexcept {
    if (points.size != normals.size ||
        (points.size != 0 && (points.data == nullptr || normals.data == nullptr))) {
        return Status::invalid_argument();
    }
    if (!ready_) {
        if (const Status status = clear(stream); !status.ok()) {
            return status;
        }
    }
    const detail::Transform pose = detail::to_transform(map_from_sensor);
    const std::uint32_t blocks = detail::blocks_for(points.size, detail::kThreads);
    detail::Work work(stream);
    work.upload(device_count_.data(), host_count_.data(), voxels_);
    work.launch(blocks, detail::reserve_kernel, points.data, points.size, pose, view(),
                limits_.max_voxels, device_count_.data());
    work.download(host_count_.data(), device_count_.data(), 1);
    if (!work.ok()) {
        return work.status();
    }
    const std::uint32_t needed = host_count_[0];
    if (needed > limits_.max_voxels) {
        // Remove the voxels that have no points. The map is then the same as before.
        const Status status = copy_near({0, 0, 0}, HUGE_VAL, stream);
        return status.ok() ? Status::capacity(needed) : status;
    }
    work.launch(blocks, detail::add_points_kernel, points.data, normals.data, points.size, pose,
                view());
    voxels_ = needed;
    return work.status();
}

Status GaussianMap::remove_far(const Vector3& position, double range,
                               cudaStream_t stream) noexcept {
    return ready_ ? copy_near(position, range, stream) : Status::success();
}

Status GaussianMap::copy_near(const Vector3& position, double range, cudaStream_t stream) noexcept {
    detail::Work work(stream);
    work.fill_bytes(spare_keys_.data(), 0xff, slot_count_);
    work.fill_bytes(spare_sums_.data(), 0, slot_count_);
    work.fill_bytes(device_count_.data(), 0, 1);
    const detail::MapView to{spare_keys_.data(), spare_sums_.data(), slot_count_ - 1, config_};
    work.launch(detail::blocks_for(slot_count_, detail::kThreads), detail::copy_near_kernel, view(),
                to, position[0], position[1], position[2], range * range, device_count_.data());
    work.download(host_count_.data(), device_count_.data(), 1);
    if (work.ok()) {
        std::swap(keys_, spare_keys_);
        std::swap(sums_, spare_sums_);
        voxels_ = host_count_[0];
    }
    return work.status();
}

Status GaussianMap::align(DeviceSpan<const Point4> points, DeviceSpan<const Point4> normals,
                          const Pose& initial_guess, const RegistrationConfig& config,
                          cudaStream_t stream, RegistrationResult& result) noexcept {
    result = {initial_guess};
    if (!is_valid(config) || points.size != normals.size ||
        (points.size != 0 && (points.data == nullptr || normals.data == nullptr))) {
        return Status::invalid_argument();
    }
    if (!ready_) {
        if (const Status status = clear(stream); !status.ok()) {
            return status;
        }
    }
    auto* const sum = reinterpret_cast<detail::NormalEquations*>(equations_.data());
    detail::Work work(stream);
    while (result.iterations < config.max_iterations) {
        work.fill_bytes(sum, 0, 1);
        work.launch(detail::blocks_for(points.size, detail::kThreads), detail::equations_kernel,
                    points.data, normals.data, points.size,
                    detail::to_transform(result.map_from_sensor), view(),
                    static_cast<float>(config.kernel), config.use_adjacent, sum);
        work.download(host_equations_.data(), equations_.data(), detail::kEquationTerms);
        if (!work.ok()) {
            return work.status();
        }
        detail::NormalEquations equations;
        std::ranges::copy(host_equations_.span(), equations.terms);
        if (!detail::next_iteration(equations, points.size, config, result)) {
            break;
        }
    }
    return Status::success();
}

}  // namespace voxelrake
