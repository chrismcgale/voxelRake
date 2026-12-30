// Runs the odometry and the mapper, and writes the path and the map with closed loops.
//
//   slam --out directory [--max-place-distance d] [--max-misfit m] [--leaf m] [--min-keyframes n]
//        [--keyframes-dir directory] scan.bin ... [--drive scan.bin ...]
//
// --drive starts a new drive with an unknown position. The program writes on the GPU:
//   poses.jsonl  one line for each scan: the pose of the odometry and the pose of the map
//   loops.jsonl  one line for each loop that the registration checked
//   map.ply      one point for each voxel of the first part; `intensity` is the number of keyframes
// --keyframes-dir: also writes the points of each keyframe in the sensor frame, as n.ply. The scan
// is line n of poses.jsonl, and the first line is 0.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "boreas.hpp"
#include "ply.hpp"
#include "voxelrake/device_aligner.hpp"
#include "voxelrake/odometry.hpp"

using namespace voxelrake;

namespace {

constexpr std::uint32_t kMaxPoints = 400'000;

double seconds(const std::string& path) {
    return static_cast<double>(std::stoll(std::filesystem::path(path).stem().string()) %
                               1'000'000'000'000) *
           1e-6;
}

void require(const Status& status, const std::string& path) {
    if (!status.ok()) {
        throw std::runtime_error(path + ": " + to_string(status.code));
    }
}

std::string json(const Pose& pose) {
    std::string out = "[";
    char number[40];
    for (int i = 0; i < 12; ++i) {
        const double v = i % 4 == 3 ? pose.translation[i / 4] : pose.rotation[i / 4 * 3 + i % 4];
        std::snprintf(number, sizeof(number), "%s%.12g", i == 0 ? "" : ",", v);
        out += number;
    }
    return out + "]";
}

std::vector<Point4> download(DeviceSpan<const Point4> device) {
    std::vector<Point4> host(device.size);
    detail::require_cuda(
        cudaMemcpy(host.data(), device.data, host.size() * sizeof(Point4), cudaMemcpyDeviceToHost),
        "download");
    return host;
}

int run(int argc, char** argv) {
    MapperConfig config;
    std::filesystem::path out, keyframes_dir;
    float leaf = 0.25F;
    std::uint32_t min_keyframes = 2;
    std::vector<std::vector<std::string>> drives(1);
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        if (!name.starts_with("--")) {
            drives.back().emplace_back(name);
        } else if (name == "--drive") {
            drives.emplace_back();
        } else if (i + 1 == argc) {
            throw std::invalid_argument("missing value");
        } else if (name == "--out") {
            out = argv[++i];
        } else if (name == "--max-place-distance") {
            config.max_place_distance = std::stod(argv[++i]);
        } else if (name == "--max-misfit") {
            config.max_misfit = std::stod(argv[++i]);
        } else if (name == "--keyframes-dir") {
            keyframes_dir = argv[++i];
        } else if (name == "--leaf") {
            leaf = std::stof(argv[++i]);
        } else if (name == "--min-keyframes") {
            min_keyframes = static_cast<std::uint32_t>(std::stoul(argv[++i]));
        } else {
            throw std::invalid_argument("unknown option " + std::string(name));
        }
    }
    if (out.empty() || std::ranges::any_of(drives, [](const auto& d) { return d.empty(); })) {
        throw std::invalid_argument("usage: slam --out directory scan.bin ... [--drive ...]");
    }
    std::filesystem::create_directories(out);

    const Stream stream;
    const DeviceBuffer<Point4> points(kMaxPoints);
    const DeviceBuffer<float> times(kMaxPoints);
    Mapper mapper(config, make_device_aligner());
    std::vector<std::string> lines;
    for (std::size_t drive = 0; drive < drives.size(); ++drive) {
        Odometry odometry({}, {kMaxPoints, kMaxPoints / 2, 400'000});
        for (const std::string& path : drives[drive]) {
            const io::BoreasScan scan = io::read_boreas_scan(path, kMaxPoints);
            const auto n = static_cast<std::uint32_t>(scan.points.size());
            detail::require_cuda(cudaMemcpy(points.data(), scan.points.data(), n * sizeof(Point4),
                                            cudaMemcpyHostToDevice),
                                 "upload");
            detail::require_cuda(cudaMemcpy(times.data(), scan.times.data(), n * sizeof(float),
                                            cudaMemcpyHostToDevice),
                                 "upload");
            OdometryResult r;
            require(odometry.run(points.first(n), times.first(n), seconds(path), stream.get(), r),
                    path);
            require(mapper.add(download(odometry.points()), download(odometry.normals()),
                               r.map_from_sensor, path == drives[drive].front() || r.restarted),
                    path);
            lines.push_back("{\"scan\":\"" + std::filesystem::path(path).stem().string() +
                            "\",\"drive\":" + std::to_string(drive) +
                            ",\"tracked\":" + (r.tracked ? "true" : "false") +
                            ",\"odometry\":" + json(r.map_from_sensor));
        }
    }
    std::ofstream poses(out / "poses.jsonl");
    const auto after = mapper.scan_poses();
    for (std::size_t i = 0; i < lines.size(); ++i) {
        poses << lines[i] << ",\"part\":" << after[i].part
              << ",\"pose\":" << json(after[i].map_from_sensor) << "}\n";
    }
    std::ofstream loops(out / "loops.jsonl");
    for (const Loop& loop : mapper.loops()) {
        loops << "{\"from\":" << mapper.keyframes()[loop.from].scan
              << ",\"to\":" << mapper.keyframes()[loop.to].scan
              << ",\"place_distance\":" << loop.place_distance << ",\"misfit\":" << loop.misfit
              << ",\"aligned\":" << (loop.aligned ? "true" : "false")
              << ",\"used\":" << (loop.used ? "true" : "false")
              << ",\"weight\":" << mapper.weight(loop) << ",\"pose\":" << json(loop.from_to)
              << "}\n";
    }
    const std::vector<Point4> map = mapper.map_points(leaf, 0, min_keyframes);
    write_points_ply(out / "map.ply", map);
    if (!keyframes_dir.empty()) {
        std::filesystem::create_directories(keyframes_dir);
        for (const Keyframe& keyframe : mapper.keyframes()) {
            write_points_ply(keyframes_dir / (std::to_string(keyframe.scan) + ".ply"),
                             keyframe.points);
        }
    }
    std::printf("%zu scans, %zu keyframes, %zu loops used of %zu checked, %zu map points\n",
                lines.size(), mapper.keyframes().size(),
                static_cast<std::size_t>(std::ranges::count_if(mapper.loops(), &Loop::used)),
                mapper.loops().size(), map.size());
    return poses && loops ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "slam: %s\n", error.what());
        return 1;
    }
}
