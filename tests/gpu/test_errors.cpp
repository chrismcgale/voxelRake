#include <catch2/catch_test_macros.hpp>

#include "device_util.hpp"
#include "synthetic.hpp"
#include "voxelrake/object_detector.hpp"

using namespace voxelrake;

// A user can handle an error of the CUDA runtime and continue. The last error of the thread then
// stays set until the user reads it.
TEST_CASE("the library ignores and keeps an old CUDA error of the user") {
    const Stream stream;
    const auto scan = io::make_synthetic_scan({});
    const auto n = static_cast<std::uint32_t>(scan.size());
    const auto points = to_device(scan);
    ObjectDetector detector({n, n, 10'000'000, 10000});
    const DeviceBuffer<std::uint32_t> values(1000);
    const DeviceBuffer<std::uint32_t> result(1);
    const ReduceWorkspace reduce(1000);
    const ScanWorkspace scan_workspace(1000);
    REQUIRE(cudaMemset(values.data(), 0, 4000) == cudaSuccess);

    void* p = nullptr;
    REQUIRE(cudaMalloc(&p, std::size_t{1} << 45) == cudaErrorMemoryAllocation);
    REQUIRE(cudaPeekAtLastError() == cudaErrorMemoryAllocation);

    DetectionStats stats;
    CHECK(detector.run(points.span(), {}, stream.get(), stats).ok());
    CHECK(stats.clusters.clusters > 0);
    CHECK(reduce_sum<std::uint32_t>(values.span(), result.data(), reduce, stream.get()).ok());
    CHECK(inclusive_scan(values.span(), values.span(), scan_workspace, stream.get()).ok());
    CHECK(cudaGetLastError() == cudaErrorMemoryAllocation);
}
