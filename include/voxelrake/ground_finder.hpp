#pragma once
// Ground fit and selection by height on the device. See ground.hpp for the method.
#include "voxelrake/buffer.hpp"
#include "voxelrake/ground.hpp"
#include "voxelrake/primitives.hpp"

namespace voxelrake {

class GroundFinder {
public:
    explicit GroundFinder(std::uint32_t max_points);

    // Fits the plane and waits for the result.
    Status fit(DeviceSpan<const Point4> points, const GroundConfig& config, cudaStream_t stream,
               GroundPlane& plane) noexcept;

    // Corrects the plane in each patch and waits for the result.
    Status fit_patches(DeviceSpan<const Point4> points, const GroundPlane& plane,
                       const GroundConfig& config, cudaStream_t stream,
                       GroundPatches& patches) noexcept;

    // Copies the points with min_height < height < max_height to selected(), in the input order,
    // and waits for the count. `points` must not be selected().
    Status select(DeviceSpan<const Point4> points, const GroundPlane& plane,
                  const GroundPatches& patches, float min_height, float max_height,
                  cudaStream_t stream) noexcept;
    DeviceSpan<const Point4> selected() const { return selected_.first(selected_count_); }
    void clear() { selected_count_ = 0; }  // forgets the output of the last run

private:
    std::uint32_t max_points_;
    std::uint32_t selected_count_ = 0;
    DeviceBuffer<Point4> selected_;
    DeviceBuffer<std::uint8_t> flags_;
    DeviceBuffer<std::uint64_t> candidates_, moments_;  // device copies of the host buffers
    PinnedBuffer<std::uint64_t> host_candidates_, host_moments_;
    DeviceBuffer<std::uint32_t> histograms_;
    PinnedBuffer<std::uint32_t> host_histograms_;
    DeviceBuffer<std::uint32_t> count_;
    PinnedBuffer<std::uint32_t> host_count_;
    ScanWorkspace scan_workspace_;
};

}  // namespace voxelrake
