// Finds intervals in which the GPU does not answer. It starts a one-element scan, waits for it, makes
// a pause, and starts again. A run that takes longer than the threshold is a stall.
//
//     stall_probe [seconds] [pause_us] [threshold_us]
//
// pause_us is the mean of a uniform random pause from 0 to 2 * pause_us. A random pause cannot keep
// a constant phase to a periodic event in the driver, which a fixed period can do.
// Output: one JSON object. Each stall has its start [ms], its length [us] and the pause before it [us].
// The histogram gives, for each pause length, the number of runs and the number of stalls.
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "voxelrake/buffer.hpp"
#include "voxelrake/primitives.hpp"

using namespace voxelrake;
using Clock = std::chrono::steady_clock;

namespace {

double argument(int argc, char** argv, int index, double fallback) {
    if (index >= argc) {
        return fallback;
    }
    const std::string_view text = argv[index];
    double value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 0) {
        throw std::invalid_argument("usage: stall_probe [seconds] [pause_us] [threshold_us]");
    }
    return value;
}

struct Stall {
    double start_ms, length_us, pause_us;
};
constexpr std::size_t kBins = 20;  // equal parts of the pause range

void run(int argc, char** argv) {
    const double seconds = argument(argc, argv, 1, 10);
    const double pause_us = argument(argc, argv, 2, 100);
    const double threshold_us = argument(argc, argv, 3, 1000);

    detail::require_cuda(cudaSetDeviceFlags(cudaDeviceScheduleSpin), "set the wait mode");
    const Stream stream;
    const DeviceBuffer<std::uint32_t> value(1);
    const ScanWorkspace workspace(1);
    std::mt19937_64 random(1);
    std::uniform_real_distribution<double> pause(0.0, 2.0 * pause_us);

    std::vector<Stall> stalls;
    std::uint64_t runs = 0;
    std::array<std::uint64_t, kBins> bin_runs{};
    std::array<std::uint64_t, kBins> bin_stalls{};
    double last_pause_us = 0;
    const auto start = Clock::now();
    double now_ms = 0;
    while (now_ms < 1000.0 * seconds) {
        const auto before = Clock::now();
        if (!inclusive_scan(value.span(), value.span(), workspace, stream.get()).ok()) {
            throw std::runtime_error("the probe kernel failed");
        }
        stream.wait();
        const auto after = Clock::now();
        const double length_us = std::chrono::duration<double, std::micro>(after - before).count();
        now_ms = std::chrono::duration<double, std::milli>(after - start).count();
        ++runs;
        const auto bin = pause_us > 0 ? static_cast<std::size_t>(last_pause_us / (2.0 * pause_us) *
                                                                 static_cast<double>(kBins))
                                      : 0;
        ++bin_runs[std::min(bin, kBins - 1)];
        if (length_us > threshold_us) {
            ++bin_stalls[std::min(bin, kBins - 1)];
            stalls.push_back({now_ms - length_us / 1000.0, length_us, last_pause_us});
        }
        last_pause_us = pause(random);
        const auto resume = after + std::chrono::duration<double, std::micro>(last_pause_us);
        while (Clock::now() < resume) {
        }
    }

    std::cout << "{\"seconds\":" << seconds << ",\"pause_us\":" << pause_us
              << ",\"threshold_us\":" << threshold_us << ",\"runs\":" << runs << ",\"stalls\":[";
    for (std::size_t i = 0; i < stalls.size(); ++i) {
        std::cout << (i == 0 ? "[" : ",[") << stalls[i].start_ms << ',' << stalls[i].length_us << ','
                  << stalls[i].pause_us << ']';
    }
    std::cout << "],\"histogram\":[";
    for (std::size_t i = 0; i < kBins; ++i) {
        std::cout << (i == 0 ? "[" : ",[") << 2.0 * pause_us * static_cast<double>(i) / kBins << ','
                  << bin_runs[i] << ',' << bin_stalls[i] << ']';
    }
    std::cout << ']';
    std::cout << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(argc, argv);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
