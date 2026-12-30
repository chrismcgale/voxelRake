// Runs the odometry on consecutive scans of one drive and writes one JSON line for each scan.
//
//   odometry [--backend gpu|cpu] [--no-deskew] [--no-adjacent] [--leaf m] [--map-leaf m]
//   [--normal-radius m]
//            [--kernel k] [--points-dir directory] scan.bin ...
//
// --points-dir: writes the filtered points of each scan, without the motion, in the sensor frame.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "boreas.hpp"
#include "ply.hpp"
#include "voxelrake/cpu_odometry.hpp"
#include "voxelrake/odometry.hpp"

using namespace voxelrake;

namespace {

constexpr std::uint32_t kMaxPoints = 400'000;
using Clock = std::chrono::steady_clock;

void write_line(const std::string& path, const OdometryResult& r, double milliseconds) {
    const auto& m = r.map_from_sensor.rotation;
    const auto& t = r.map_from_sensor.translation;
    std::printf("{\"scan\":\"%s\",\"pose\":[", std::filesystem::path(path).stem().c_str());
    for (int row = 0; row < 3; ++row) {
        std::printf("%.17g,%.17g,%.17g,%.17g%s", m[3 * row], m[3 * row + 1], m[3 * row + 2], t[row],
                    row < 2 ? "," : "],");
    }
    std::printf(
        "\"tracked\":%s,\"coarse\":%s,\"restarted\":%s,\"iterations\":%u,\"matches\":%u,\"misfit\":"
        "%.4f,\"voxels\":"
        "%u,\"map_voxels\":%u,"
        "\"ms\":%.3f}\n",
        r.tracked ? "true" : "false", r.coarse ? "true" : "false", r.restarted ? "true" : "false",
        r.registration.iterations, r.registration.matches, r.registration.misfit, r.voxels.voxels,
        r.map_voxels, milliseconds);
}

// The file name is the time in microseconds. A smaller number keeps more digits.
double seconds(const std::string& path) {
    return static_cast<double>(std::stoll(std::filesystem::path(path).stem().string()) %
                               1'000'000'000'000) *
           1e-6;
}

void require(const Status& status) {
    if (!status.ok()) {
        throw std::runtime_error(std::string(to_string(status.code)) + ", required " +
                                 std::to_string(status.required));
    }
}

int run(int argc, char** argv) {
    OdometryConfig config;
    bool cpu = false;
    bool use_times = true;
    std::filesystem::path points_dir;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        if (!name.starts_with("--")) {
            paths.emplace_back(name);
        } else if (name == "--no-deskew") {
            use_times = false;
        } else if (name == "--no-adjacent") {
            config.registration.use_adjacent = false;
        } else if (i + 1 == argc) {
            throw std::invalid_argument("missing value");
        } else if (name == "--backend") {
            cpu = std::string_view(argv[++i]) == "cpu";
        } else if (name == "--points-dir") {
            points_dir = argv[++i];
        } else if (name == "--leaf") {
            config.voxel.leaf = std::stof(argv[++i]);
        } else if (name == "--map-leaf") {
            config.map.leaf = std::stof(argv[++i]);
        } else if (name == "--normal-radius") {
            config.normals.radius = std::stof(argv[++i]);
        } else if (name == "--kernel") {
            config.registration.kernel = std::stod(argv[++i]);
        } else {
            throw std::invalid_argument("unknown option " + std::string(name));
        }
    }
    if (paths.empty()) {
        throw std::invalid_argument("usage: odometry [options] scan.bin ...");
    }
    const auto report = [&](const std::string& path, auto&& step) {
        OdometryResult result;
        const auto start = Clock::now();
        require(step(result));
        const std::chrono::duration<double, std::milli> elapsed = Clock::now() - start;
        write_line(path, result, elapsed.count());
    };
    const auto write_points = [&](const std::string& path, std::span<const Point4> points) {
        if (!points_dir.empty()) {
            write_points_ply(
                points_dir / std::filesystem::path(path).stem().replace_extension(".ply"), points);
        }
    };
    if (cpu) {
        cpu::Odometry odometry(config);
        for (const std::string& path : paths) {
            const io::BoreasScan scan = io::read_boreas_scan(path, kMaxPoints);
            const std::span<const float> times =
                use_times ? std::span<const float>(scan.times) : std::span<const float>{};
            report(path, [&](OdometryResult& r) {
                return odometry.run(scan.points, times, seconds(path), r);
            });
            write_points(path, odometry.points());
        }
        return 0;
    }
    const Stream stream;
    Odometry odometry(config, {kMaxPoints, kMaxPoints / 2, 400'000});
    const PinnedBuffer<Point4> host_points(kMaxPoints);
    const PinnedBuffer<float> host_times(kMaxPoints);
    const DeviceBuffer<Point4> points(kMaxPoints);
    const DeviceBuffer<float> times(kMaxPoints);
    for (const std::string& path : paths) {
        const io::BoreasScan scan = io::read_boreas_scan(path, kMaxPoints);
        const auto n = static_cast<std::uint32_t>(scan.points.size());
        std::ranges::copy(scan.points, host_points.data());
        std::ranges::copy(scan.times, host_times.data());
        // The time includes the upload.
        report(path, [&](OdometryResult& r) {
            detail::require_cuda(
                cudaMemcpyAsync(points.data(), host_points.data(), n * sizeof(Point4),
                                cudaMemcpyHostToDevice, stream.get()),
                "upload");
            detail::require_cuda(cudaMemcpyAsync(times.data(), host_times.data(), n * sizeof(float),
                                                 cudaMemcpyHostToDevice, stream.get()),
                                 "upload");
            return odometry.run(points.first(n), times.first(use_times ? n : 0), seconds(path),
                                stream.get(), r);
        });
        if (!points_dir.empty()) {
            const DeviceSpan<const Point4> filtered = odometry.points();
            std::vector<Point4> host(filtered.size);
            detail::require_cuda(cudaMemcpy(host.data(), filtered.data,
                                            host.size() * sizeof(Point4), cudaMemcpyDeviceToHost),
                                 "download");
            write_points(path, host);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "odometry: %s\n", error.what());
        return 1;
    }
}
