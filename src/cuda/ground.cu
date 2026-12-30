#include "../common/ground_math.hpp"
#include "voxelrake/ground_finder.hpp"
#include "work.cuh"

namespace voxelrake {
namespace detail {
namespace {

constexpr std::uint32_t kMomentWords = sizeof(Moments) / sizeof(std::int64_t);
constexpr std::uint32_t kCandidateWords = sizeof(Candidate) / sizeof(std::uint64_t);
static_assert(kMomentWords == 9 && kCandidateWords * sizeof(std::uint64_t) == sizeof(Candidate));

// One block makes and scores one plane.
__global__ void score_planes_kernel(const Point4* points, std::uint32_t n,
                                    std::uint32_t score_count, GroundConfig config,
                                    Candidate* candidates) {
    __shared__ Candidate shared_candidate;
    __shared__ std::int32_t warp_scores[kWarps];
    if (threadIdx.x == 0) {
        shared_candidate = make_candidate(points, n, config, blockIdx.x);
    }
    __syncthreads();
    const Candidate candidate = shared_candidate;
    if (candidate.valid == 0) {
        if (threadIdx.x == 0) {
            candidates[blockIdx.x] = candidate;
        }
        return;
    }
    std::int32_t score = 0;
    for (std::uint32_t j = threadIdx.x; j < score_count; j += kThreads) {
        score += score_point(points[score_index(j, score_count, n)], candidate, config);
    }
    const std::int32_t total = block_exclusive_sum(score, warp_scores).total;
    if (threadIdx.x == 0) {
        candidates[blockIdx.x] = candidate;
        candidates[blockIdx.x].score = total;
    }
}

__global__ void add_moments_kernel(const Point4* points, std::uint32_t n, GroundPlane plane,
                                   GroundConfig config, Moments* moments) {
    __shared__ std::int64_t warp_sums[kWarps];
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const Moments own = i < n ? point_moments(points[i], plane, config) : Moments{};
    const auto* const values = reinterpret_cast<const std::int64_t*>(&own);
    for (std::uint32_t k = 0; k < kMomentWords; ++k) {
        const std::int64_t total = block_exclusive_sum(values[k], warp_sums).total;
        if (threadIdx.x == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(moments) + k,
                      static_cast<unsigned long long>(total));
        }
        __syncthreads();  // before the next value uses warp_sums again
    }
}

__global__ void count_heights_kernel(const Point4* points, std::uint32_t n, GroundPlane plane,
                                     std::uint32_t* histograms) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const std::uint32_t bin = height_bin(points[i], plane);
        if (bin < kGroundPatches * kHeightBins) {
            atomicAdd(histograms + bin, 1U);
        }
    }
}

__global__ void add_patch_moments_kernel(const Point4* points, std::uint32_t n, GroundPlane plane,
                                         GroundPatches patches, float tolerance, Moments* moments) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const Moments own = patch_moments(points[i], plane, patches, tolerance);
    if (own.n == 0) {
        return;
    }
    const auto* const values = reinterpret_cast<const std::int64_t*>(&own);
    auto* const sums = reinterpret_cast<unsigned long long*>(moments + patch_index(points[i]));
    for (std::uint32_t k = 0; k < kMomentWords; ++k) {
        atomicAdd(sums + k, static_cast<unsigned long long>(values[k]));
    }
}

__global__ void flag_heights_kernel(const Point4* points, std::uint32_t n, GroundPlane plane,
                                    GroundPatches patches, float min_height, float max_height,
                                    std::uint8_t* flags) {
    const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        flags[i] = keep_height(points[i], plane, patches, min_height, max_height) ? 1 : 0;
    }
}

}  // namespace
}  // namespace detail

GroundFinder::GroundFinder(std::uint32_t max_points)
    : max_points_(max_points),
      selected_(max_points),
      flags_(max_points),
      candidates_(kMaxHypotheses * detail::kCandidateWords),
      moments_(kGroundPatches * detail::kMomentWords),
      host_candidates_(kMaxHypotheses * detail::kCandidateWords),
      host_moments_(kGroundPatches * detail::kMomentWords),
      histograms_(kGroundPatches * detail::kHeightBins),
      host_histograms_(kGroundPatches * detail::kHeightBins),
      count_(1),
      host_count_(1),
      scan_workspace_(max_points) {}

Status GroundFinder::fit(DeviceSpan<const Point4> points, const GroundConfig& config,
                         cudaStream_t stream, GroundPlane& plane) noexcept {
    plane = {};
    if (!is_valid(config) || (points.data == nullptr && points.size != 0)) {
        return Status::invalid_argument();
    }
    if (points.size > std::min(max_points_, 1U << 25)) {
        return Status::capacity(points.size);
    }
    const std::uint32_t n = points.size;
    if (n == 0) {
        return Status::success();
    }
    auto* const candidates = reinterpret_cast<detail::Candidate*>(candidates_.data());
    detail::Work work(stream);
    work.launch(config.hypotheses, detail::score_planes_kernel, points.data, n,
                std::min(n, config.score_points), config, candidates);
    work.download(host_candidates_.data(), candidates_.data(),
                  std::size_t{config.hypotheses} * detail::kCandidateWords);
    if (!work.ok()) {
        return work.status();
    }
    GroundPlane best = detail::best_candidate(
        reinterpret_cast<const detail::Candidate*>(host_candidates_.data()), config.hypotheses);
    if (best.inliers == 0) {
        return Status::success();
    }
    auto* const moments = reinterpret_cast<detail::Moments*>(moments_.data());
    const auto& sum = *reinterpret_cast<const detail::Moments*>(host_moments_.data());
    for (std::uint32_t pass = 0;; ++pass) {
        work.fill_bytes(moments, 0, 1);
        work.launch(detail::blocks_for(n, detail::kThreads), detail::add_moments_kernel,
                    points.data, n, best, config, moments);
        work.download(host_moments_.data(), moments_.data(), detail::kMomentWords);
        if (!work.ok()) {
            return work.status();
        }
        best.inliers = static_cast<std::uint32_t>(sum.n);
        if (pass == config.refinements || !detail::solve_plane(sum, config, best)) {
            break;
        }
    }
    plane = best;
    return Status::success();
}

Status GroundFinder::fit_patches(DeviceSpan<const Point4> points, const GroundPlane& plane,
                                 const GroundConfig& config, cudaStream_t stream,
                                 GroundPatches& patches) noexcept {
    patches = {};
    if (!is_valid(config) || (points.data == nullptr && points.size != 0)) {
        return Status::invalid_argument();
    }
    if (points.size > std::min(max_points_, 1U << 25)) {
        return Status::capacity(points.size);
    }
    const std::uint32_t n = points.size;
    if (n == 0 || plane.inliers == 0) {
        return Status::success();
    }
    const std::uint32_t blocks = detail::blocks_for(n, detail::kThreads);
    constexpr std::uint32_t kBins = kGroundPatches * detail::kHeightBins;
    detail::Work work(stream);
    work.fill_bytes(histograms_.data(), 0, kBins);
    work.launch(blocks, detail::count_heights_kernel, points.data, n, plane, histograms_.data());
    work.download(host_histograms_.data(), histograms_.data(), kBins);
    if (!work.ok()) {
        return work.status();
    }
    GroundPatches found;
    const detail::PatchFlags flags = detail::seed_patches(host_histograms_.data(), config, found);
    auto* const moments = reinterpret_cast<detail::Moments*>(moments_.data());
    for (std::uint32_t pass = 0; pass < config.refinements; ++pass) {
        work.fill_bytes(moments, 0, kGroundPatches);
        work.launch(blocks, detail::add_patch_moments_kernel, points.data, n, plane, found,
                    config.tolerance, moments);
        work.download(host_moments_.data(), moments_.data(), kGroundPatches * detail::kMomentWords);
        if (!work.ok()) {
            return work.status();
        }
        detail::solve_patches(reinterpret_cast<const detail::Moments*>(host_moments_.data()), flags,
                              found);
    }
    detail::continue_patches(flags, found);
    patches = found;
    return Status::success();
}

Status GroundFinder::select(DeviceSpan<const Point4> points, const GroundPlane& plane,
                            const GroundPatches& patches, float min_height, float max_height,
                            cudaStream_t stream) noexcept {
    selected_count_ = 0;
    if (points.data == nullptr && points.size != 0) {
        return Status::invalid_argument();
    }
    if (points.size > max_points_) {
        return Status::capacity(points.size);
    }
    const std::uint32_t n = points.size;
    if (n == 0) {
        return Status::success();
    }
    detail::Work work(stream);
    work.launch(detail::blocks_for(n, detail::kThreads), detail::flag_heights_kernel, points.data,
                n, plane, patches, min_height, max_height, flags_.data());
    if (!work.ok()) {
        return work.status();
    }
    const Status status = compact<Point4>(points, flags_.first(n), selected_.first(n),
                                          count_.data(), scan_workspace_, stream);
    if (!status.ok()) {
        return status;
    }
    work.download(host_count_.data(), count_.data(), 1);
    if (!work.ok()) {
        return work.status();
    }
    selected_count_ = host_count_[0];
    return Status::success();
}

}  // namespace voxelrake
