// Filters one scan and writes the points and the voxels as PLY files.
#include <charconv>
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include "boreas.hpp"
#include "ply.hpp"
#include "synthetic.hpp"
#include "voxelrake/voxel_filter.hpp"

using namespace voxelrake;

namespace {

constexpr std::uint32_t kMaxScanPoints = 2'000'000;

struct Options {
    std::string scan;  // empty: use the synthetic scan
    std::string out;   // empty: write no files
    VoxelConfig voxel{0.2F, 13};
};

template <class T>
T parse_number(std::string_view text) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("not a number: " + std::string(text));
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        if (i + 1 == argc) {
            throw std::invalid_argument("usage: demo [--scan file.bin] [--leaf metres] "
                                        "[--axis-bits 1..21] [--out prefix]");
        }
        const std::string_view value = argv[++i];
        if (name == "--scan") {
            options.scan = value;
        } else if (name == "--out") {
            options.out = value;
        } else if (name == "--leaf") {
            options.voxel.leaf = parse_number<float>(value);
        } else if (name == "--axis-bits") {
            options.voxel.axis_bits = parse_number<std::uint32_t>(value);
        } else {
            throw std::invalid_argument("unknown option " + std::string(name));
        }
    }
    return options;
}

template <class T>
std::vector<T> download(DeviceSpan<const T> device) {
    std::vector<T> host(device.size);
    detail::require_cuda(
        cudaMemcpy(host.data(), device.data, device.size * sizeof(T), cudaMemcpyDeviceToHost),
        "download");
    return host;
}

int run(const Options& options) {
    std::vector<Point4> points;
    if (options.scan.empty()) {
        points = io::make_synthetic_scan({});
    } else {
        io::BoreasScan scan = io::read_boreas_scan(options.scan, kMaxScanPoints);
        points = std::move(scan.points);
        std::printf("suspicious points: %u\n", scan.suspicious);
    }
    const auto n = static_cast<std::uint32_t>(points.size());

    const Stream stream;
    const DeviceBuffer<Point4> device_points(n);
    VoxelFilter filter({n, n});
    detail::require_cuda(cudaMemcpyAsync(device_points.data(), points.data(), n * sizeof(Point4),
                                         cudaMemcpyHostToDevice, stream.get()),
                         "upload");
    VoxelStats stats{};
    const Status status = filter.run(device_points.span(), options.voxel, stream.get(), stats);
    if (!status.ok()) {
        std::fprintf(stderr, "voxel filter: %s\n", to_string(status.code));
        return 1;
    }
    std::printf("input:  %s, %u points\n",
                options.scan.empty() ? "synthetic scan" : "Boreas scan", n);
    std::printf("output: %u voxels of %.3f m; rejected: %u not finite, %u out of range\n",
                stats.voxels, options.voxel.leaf, stats.non_finite, stats.out_of_range);
    if (!options.out.empty()) {
        write_points_ply(options.out + "_points.ply", points);
        write_voxels_ply(options.out + "_voxels.ply", download(filter.centroids()),
                         download(filter.counts()), download(filter.keys()),
                         options.voxel.axis_bits);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(parse_options(argc, argv));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
