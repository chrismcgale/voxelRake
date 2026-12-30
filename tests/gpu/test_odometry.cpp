#include <catch2/catch_test_macros.hpp>
#include <cstring>

#include "device_util.hpp"
#include "drive.hpp"
#include "voxelrake/cpu_odometry.hpp"
#include "voxelrake/odometry.hpp"

using namespace voxelrake;

namespace {

bool same_result(const OdometryResult& a, const OdometryResult& b) {
    return a.map_from_sensor.rotation == b.map_from_sensor.rotation &&
           a.map_from_sensor.translation == b.map_from_sensor.translation &&
           a.tracked == b.tracked && a.coarse == b.coarse && a.restarted == b.restarted &&
           a.map_voxels == b.map_voxels && a.registration.iterations == b.registration.iterations &&
           a.registration.matches == b.registration.matches &&
           a.registration.misfit == b.registration.misfit && a.voxels.voxels == b.voxels.voxels &&
           a.voxels.non_finite == b.voxels.non_finite;
}

template <class T>
bool same_bytes(std::span<const T> a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

}  // namespace

TEST_CASE("the odometry has the same bits on the CPU and on the GPU, and allocates nothing") {
    const Stream stream;
    OdometryConfig config;
    config.map_range = 30;  // so that the map forgets voxels
    Odometry odometry(config, {50000, 50000, 50000});
    cpu::Odometry reference(config);
    for (int k = 0; k < 10; ++k) {
        MovingScan scan = k == 6 ? MovingScan{} : moving_scan(k * 0.1, 40000, k + 1);
        if (k == 4) {
            scan.points[7].x = NAN;
            scan.times[8] = NAN;
            scan.times[9] = 1e30F;
        }
        const auto points = to_device(scan.points);
        const auto times = to_device(scan.times);
        OdometryResult expected;
        OdometryResult result;
        REQUIRE(reference.run(scan.points, scan.times, k * 0.1, expected).ok());
        const auto allocations = detail::allocation_count();
        REQUIRE(odometry.run(points.span(), times.span(), k * 0.1, stream.get(), result).ok());
        CHECK(detail::allocation_count() == allocations);
        CAPTURE(k, result.tracked, result.registration.iterations);
        CHECK(result.tracked == (k != 6));
        CHECK(same_result(expected, result));
        CHECK(same_bytes(reference.points(), to_host(odometry.points())));
        CHECK(same_bytes(reference.normals(), to_host(odometry.normals())));
    }
}

TEST_CASE("the search and the restart have the same bits on the CPU and on the GPU") {
    const Stream stream;
    Odometry odometry({}, {50000, 50000, 50000});
    cpu::Odometry reference({});
    int coarse = 0;
    int restarted = 0;
    // A fast start, then a jump to another place.
    for (int k = 0; k < 9; ++k) {
        const double place = k < 4 ? k * 0.25 : 20 + k * 0.1;
        const MovingScan scan = moving_scan(place, 40000, k + 1);
        const auto points = to_device(scan.points);
        const auto times = to_device(scan.times);
        OdometryResult expected;
        OdometryResult result;
        REQUIRE(reference.run(scan.points, scan.times, k * 0.25, expected).ok());
        const auto allocations = detail::allocation_count();
        REQUIRE(odometry.run(points.span(), times.span(), k * 0.25, stream.get(), result).ok());
        CHECK(detail::allocation_count() == allocations);
        CAPTURE(k);
        CHECK(same_result(expected, result));
        coarse += result.coarse;
        restarted += result.restarted;
    }
    CHECK(coarse >= 1);
    CHECK(restarted >= 1);
}

TEST_CASE("the odometry reports each limit") {
    const Stream stream;
    const MovingScan scan = moving_scan(0, 40000, 1);
    const auto n = static_cast<std::uint32_t>(scan.points.size());
    const auto points = to_device(scan.points);
    for (const OdometryLimits limits :
         {OdometryLimits{n - 1, n, n}, OdometryLimits{n, 1000, n}, OdometryLimits{n, n, 1000}}) {
        CAPTURE(limits.max_points, limits.max_voxels, limits.max_map_voxels);
        Odometry odometry({}, limits);
        OdometryResult result;
        const Status status = odometry.run(points.span(), {}, 0, stream.get(), result);
        CHECK(status.code == StatusCode::kCapacity);
        CHECK(status.required > 1000);
    }
}
