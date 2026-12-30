#include <algorithm>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>

#include "device_util.hpp"
#include "voxelrake/primitives.hpp"
#include "voxelrake/voxel_key.hpp"
#ifdef HAVE_CUB_REFERENCE
#include "cub_reference.hpp"
#endif

using namespace voxelrake;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

namespace {

// 4096: tile of the scan, the reduction and the 32-bit sort. 3072: tile of the 64-bit sort.
// 4096 * 4096 + 1: the reduction needs a third level.
const std::vector<u32> kSizes{0,    1,    2,     31,    32,    33,     255,      256,    257,
                              3071, 3072, 3073,  4095,  4096,  4097,   6144,     6145,   8191,
                              8192, 8193, 12289, 65535, 65537, 211000, 1U << 20, 1234567};

template <class T>
std::vector<T> random_values(u32 n, u64 seed, T largest = std::numeric_limits<T>::max()) {
    std::mt19937_64 random(seed);
    std::uniform_int_distribution<T> values(0, largest);
    std::vector<T> out(n);
    std::generate(out.begin(), out.end(), [&] { return values(random); });
    return out;
}

template <class Key>
struct KeyPattern {
    const char* name;
    std::function<std::vector<Key>(u32)> make;
};

template <class Key>
std::vector<KeyPattern<Key>> key_patterns() {
    return {
        {"random", [](u32 n) { return random_values<Key>(n, 11); }},
        {"few distinct", [](u32 n) { return random_values<Key>(n, 12, 3); }},
        {"all zero", [](u32 n) { return std::vector<Key>(n, 0); }},
        {"all ones", [](u32 n) { return std::vector<Key>(n, ~Key{0}); }},  // same as the padding
        {"sorted",
         [](u32 n) {
             auto keys = random_values<Key>(n, 13);
             std::sort(keys.begin(), keys.end());
             return keys;
         }},
        {"reversed",
         [](u32 n) {
             auto keys = random_values<Key>(n, 14);
             std::sort(keys.begin(), keys.end(), std::greater<>());
             return keys;
         }},
    };
}

template <class Key>
std::vector<u32> stable_order(const std::vector<Key>& keys, u32 key_bits) {
    const Key mask = static_cast<Key>(~Key{0}) >> (sizeof(Key) * 8 - key_bits);
    std::vector<u32> order(keys.size());
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(),
                     [&](u32 a, u32 b) { return (keys[a] & mask) < (keys[b] & mask); });
    return order;
}

template <class T>
std::vector<T> gather(const std::vector<T>& values, const std::vector<u32>& order) {
    std::vector<T> out;
    out.reserve(order.size());
    std::transform(order.begin(), order.end(), std::back_inserter(out),
                   [&](u32 i) { return values[i]; });
    return out;
}

template <class Key>
struct SortBuffers {
    explicit SortBuffers(u32 n) : keys(n), spare_keys(n), values(n), spare_values(n) {}
    SortPairs<Key> load(const std::vector<Key>& host_keys) {
        const auto n = static_cast<u32>(host_keys.size());
        std::vector<u32> index(n);
        std::iota(index.begin(), index.end(), 0U);
        if (n != 0) {
            REQUIRE(cudaMemcpy(keys.data(), host_keys.data(), n * sizeof(Key),
                               cudaMemcpyHostToDevice) == cudaSuccess);
            REQUIRE(cudaMemcpy(values.data(), index.data(), n * sizeof(u32),
                               cudaMemcpyHostToDevice) == cudaSuccess);
        }
        return {keys.first(n), spare_keys.first(n), values.first(n), spare_values.first(n)};
    }
    DeviceBuffer<Key> keys, spare_keys;
    DeviceBuffer<u32> values, spare_values;
};

}  // namespace

TEST_CASE("scans agree with the standard library") {
    const Stream stream;
    for (const u32 n : kSizes) {
        CAPTURE(n);
        // Full-range values: the sums wrap modulo 2^32 on both sides.
        const auto input = random_values<u32>(n, n + 1);
        const auto device_in = to_device(input);
        DeviceBuffer<u32> device_out(n);
        const ScanWorkspace workspace(n);
        std::vector<u32> expected(n);

        REQUIRE(inclusive_scan(device_in.span(), device_out.span(), workspace, stream.get()).ok());
        stream.wait();
        std::inclusive_scan(input.begin(), input.end(), expected.begin());
        CHECK(to_host(device_out.span()) == expected);

        REQUIRE(exclusive_scan(device_in.span(), device_out.span(), workspace, stream.get()).ok());
        stream.wait();
        std::exclusive_scan(input.begin(), input.end(), expected.begin(), 0U);
        CHECK(to_host(device_out.span()) == expected);

        // In place.
        REQUIRE(exclusive_scan(device_in.span(), device_in.span(), workspace, stream.get()).ok());
        stream.wait();
        CHECK(to_host(device_in.span()) == expected);
    }
}

TEST_CASE("reductions agree with the standard library") {
    const Stream stream;
    auto sizes = kSizes;
    sizes.push_back(4096U * 4096U + 1);
    for (const u32 n : sizes) {
        CAPTURE(n);
        const ReduceWorkspace workspace(n);
        const auto narrow = random_values<u32>(n, n + 2);
        const auto wide = random_values<u64>(n, n + 3);
        const auto device_narrow = to_device(narrow);
        const auto device_wide = to_device(wide);
        const DeviceBuffer<u32> narrow_sum(1);
        const DeviceBuffer<u64> wide_sum(1);
        REQUIRE(
            reduce_sum<u32>(device_narrow.span(), narrow_sum.data(), workspace, stream.get()).ok());
        REQUIRE(reduce_sum<u64>(device_wide.span(), wide_sum.data(), workspace, stream.get()).ok());
        stream.wait();
        CHECK(to_host(narrow_sum.span())[0] == std::reduce(narrow.begin(), narrow.end(), 0U));
        CHECK(to_host(wide_sum.span())[0] == std::reduce(wide.begin(), wide.end(), u64{0}));

        std::vector<float> values(n);
        std::mt19937 random(n);
        std::normal_distribution<float> normal(0.0F, 100.0F);
        float low = INFINITY;
        float high = -INFINITY;
        for (u32 i = 0; i < n; ++i) {
            values[i] = i % 7 == 3 ? NAN : normal(random);
            if (!std::isnan(values[i])) {
                low = std::min(low, values[i]);
                high = std::max(high, values[i]);
            }
        }
        const auto device_values = to_device(values);
        const DeviceBuffer<float> extremes(2);
        REQUIRE(reduce_min(device_values.span(), extremes.data(), workspace, stream.get()).ok());
        stream.wait();
        REQUIRE(
            reduce_max(device_values.span(), extremes.data() + 1, workspace, stream.get()).ok());
        stream.wait();
        CHECK(to_host(extremes.span()) == std::vector<float>{low, high});
    }
}

TEMPLATE_TEST_CASE("compaction keeps the selected elements in order", "", u32, Point4) {
    const Stream stream;
    const std::vector<std::function<bool(u32)>> rules{
        [](u32) { return false; }, [](u32) { return true; }, [](u32 i) { return i % 3 == 0; },
        [](u32 i) { return (i / 5000) % 2 == 1; }};
    for (const u32 n : kSizes) {
        for (std::size_t rule = 0; rule < rules.size(); ++rule) {
            CAPTURE(n, rule);
            std::vector<TestType> input(n);
            std::vector<u8> flags(n);
            std::vector<u32> expected;
            for (u32 i = 0; i < n; ++i) {
                if constexpr (std::is_same_v<TestType, u32>) {
                    input[i] = i;
                } else {
                    input[i] = {static_cast<float>(i), 0, 0, 0};
                }
                flags[i] = rules[rule](i) ? static_cast<u8>(1 + i % 255) : u8{0};
                if (flags[i] != 0) {
                    expected.push_back(i);
                }
            }
            const auto device_in = to_device(input);
            const auto device_flags = to_device(flags);
            const DeviceBuffer<TestType> device_out(n);
            const DeviceBuffer<u32> count(1);
            const ScanWorkspace workspace(n);
            REQUIRE(compact<TestType>(device_in.span(), device_flags.span(), device_out.span(),
                                      count.data(), workspace, stream.get())
                        .ok());
            stream.wait();
            REQUIRE(to_host(count.span())[0] == expected.size());
            const auto output = to_host(device_out.data(), expected.size());
            std::vector<u32> indices;
            for (const auto& value : output) {
                if constexpr (std::is_same_v<TestType, u32>) {
                    indices.push_back(value);
                } else {
                    indices.push_back(static_cast<u32>(value.x));
                }
            }
            CHECK(indices == expected);
        }
    }
}

TEMPLATE_TEST_CASE("the radix sort agrees with std::stable_sort", "", u32, u64) {
    const Stream stream;
    constexpr u32 kAllBits = sizeof(TestType) * 8;
    const SortWorkspace workspace(kSizes.back(), kAllBits);
    SortBuffers<TestType> buffers(kSizes.back());
    for (const auto& pattern : key_patterns<TestType>()) {
        for (const u32 n : kSizes) {
            CAPTURE(pattern.name, n);
            const auto keys = pattern.make(n);
            const auto order = stable_order(keys, kAllBits);
            auto pairs = buffers.load(keys);
            REQUIRE(radix_sort(pairs, kAllBits, workspace, stream.get()).ok());
            stream.wait();
            CHECK(to_host(pairs.values) == order);
            CHECK(to_host(pairs.keys) == gather(keys, order));

            const auto fresh = buffers.load(keys);
            SortKeys<TestType> only_keys{fresh.keys, fresh.spare_keys};
            REQUIRE(radix_sort(only_keys, kAllBits, workspace, stream.get()).ok());
            stream.wait();
            CHECK(to_host(only_keys.keys) == gather(keys, order));
        }
    }
}

TEMPLATE_TEST_CASE("the radix sort uses only the given key bits", "", u32, u64) {
    const Stream stream;
    constexpr u32 kAllBits = sizeof(TestType) * 8;
    const u32 n = 10000;
    const SortWorkspace workspace(n, kAllBits);
    SortBuffers<TestType> buffers(n);
    const auto keys = random_values<TestType>(n, 21);
    for (u32 bits = 1; bits <= kAllBits; ++bits) {
        CAPTURE(bits);
        auto pairs = buffers.load(keys);
        REQUIRE(radix_sort(pairs, bits, workspace, stream.get()).ok());
        stream.wait();
        CHECK(to_host(pairs.values) == stable_order(keys, bits));
    }
}

TEST_CASE("primitives report a small buffer or a bad argument") {
    const Stream stream;
    const DeviceBuffer<u32> a(100);
    const DeviceBuffer<u32> b(100);
    const DeviceBuffer<u8> flags(100);
    const ScanWorkspace scan_50(50);
    const ScanWorkspace scan_100(100);
    const ReduceWorkspace reduce_50(50);
    const SortWorkspace sort_50(50, 32);
    const SortWorkspace sort_16_bits(100, 16);
    const auto is_capacity = [](const Status& s, u64 required) {
        return s.code == StatusCode::kCapacity && s.required == required;
    };
    CHECK(is_capacity(inclusive_scan(a.span(), b.span(), scan_50, stream.get()), 100));
    CHECK(is_capacity(inclusive_scan(a.span(), b.first(99), scan_100, stream.get()), 100));
    CHECK(is_capacity(reduce_sum<u32>(a.span(), b.data(), reduce_50, stream.get()), 100));
    CHECK(is_capacity(
        compact<u32>(a.span(), flags.span(), b.first(99), b.data(), scan_100, stream.get()), 100));
    const auto is_invalid = [](const Status& s) { return s.code == StatusCode::kInvalidArgument; };
    const DeviceBuffer<u32> count(1);
    CHECK(is_invalid(
        compact<u32>(a.span(), flags.first(99), b.span(), count.data(), scan_100, stream.get())));
    CHECK(is_invalid(compact<u32>(a.first(50), flags.first(50), {a.data() + 49, 50}, count.data(),
                                  scan_100, stream.get())));
    CHECK(compact<u32>(a.first(50), flags.first(50), {a.data() + 50, 50}, count.data(), scan_100,
                       stream.get())
              .ok());
    SortKeys<u32> overlapping{a.span(), a.span()};
    CHECK(is_invalid(radix_sort(overlapping, 16, sort_16_bits, stream.get())));
    SortKeys<u32> keys{a.span(), b.span()};
    CHECK(is_capacity(radix_sort(keys, 32, sort_50, stream.get()), 100));
    keys.spare_keys = b.first(99);
    CHECK(is_capacity(radix_sort(keys, 16, sort_16_bits, stream.get()), 100));
    keys.spare_keys = b.span();
    CHECK(radix_sort(keys, 32, sort_16_bits, stream.get()).code == StatusCode::kInvalidArgument);
    CHECK(radix_sort(keys, 0, sort_16_bits, stream.get()).code == StatusCode::kInvalidArgument);
    CHECK(radix_sort(keys, 33, sort_16_bits, stream.get()).code == StatusCode::kInvalidArgument);
    CHECK(inclusive_scan({nullptr, 5}, b.span(), scan_100, stream.get()).code ==
          StatusCode::kInvalidArgument);
    CHECK_THROWS_AS(ScanWorkspace(kMaxElements + 1), std::invalid_argument);
    CHECK_THROWS_AS(SortWorkspace(100, 0), std::invalid_argument);
    CHECK_THROWS_AS(SortWorkspace(100, 65), std::invalid_argument);
}

TEST_CASE("repeated runs show no race in the look-back", "[repeat]") {
    const Stream stream;
    const u32 n = 211000;
    const auto input = random_values<u32>(n, 31);
    const auto device_in = to_device(input);
    const DeviceBuffer<u32> out(n);
    const ScanWorkspace scan_workspace(n);
    std::vector<u32> expected(n);
    std::inclusive_scan(input.begin(), input.end(), expected.begin());

    const auto keys = random_values<u64>(n, 32, (u64{1} << 40) - 1);
    const auto order = stable_order(keys, 40);
    const SortWorkspace sort_workspace(n, 40);
    SortBuffers<u64> buffers(n);
    int wrong_scans = 0;
    int wrong_sorts = 0;
    for (int repeat = 0; repeat < 1000; ++repeat) {
        REQUIRE(inclusive_scan(device_in.span(), out.span(), scan_workspace, stream.get()).ok());
        stream.wait();
        wrong_scans += to_host(out.span()) != expected;
        auto pairs = buffers.load(keys);
        REQUIRE(radix_sort(pairs, 40, sort_workspace, stream.get()).ok());
        stream.wait();
        wrong_sorts += to_host(pairs.values) != order;
    }
    CHECK(wrong_scans == 0);
    CHECK(wrong_sorts == 0);
}

#ifdef HAVE_CUB_REFERENCE
TEST_CASE("native primitives agree with CUB") {
    const Stream stream;
    for (const u32 n : {1U, 4097U, 211000U, 4000000U}) {
        CAPTURE(n);
        const cub_reference::Workspace cub_workspace(cub_reference::bytes_for(n));
        const auto device_in = to_device(random_values<u32>(n, 41));
        const DeviceBuffer<u32> native_out(n);
        const DeviceBuffer<u32> cub_out(n);
        const ScanWorkspace workspace(n);
        REQUIRE(inclusive_scan(device_in.span(), native_out.span(), workspace, stream.get()).ok());
        REQUIRE(cub_reference::inclusive_scan(device_in.span(), cub_out.data(), cub_workspace,
                                              stream.get())
                    .ok());
        stream.wait();
        CHECK(to_host(native_out.span()) == to_host(cub_out.span()));

        const auto keys = random_values<u64>(n, 42);
        const SortWorkspace sort_workspace(n, 64);
        SortBuffers<u64> native_buffers(n);
        SortBuffers<u64> cub_buffers(n);
        auto native_pairs = native_buffers.load(keys);
        auto cub_pairs = cub_buffers.load(keys);
        REQUIRE(radix_sort(native_pairs, 64, sort_workspace, stream.get()).ok());
        REQUIRE(cub_reference::radix_sort(cub_pairs, 64, cub_workspace, stream.get()).ok());
        stream.wait();
        CHECK(to_host(native_pairs.keys) == to_host(cub_pairs.keys));
        CHECK(to_host(native_pairs.values) == to_host(cub_pairs.values));
    }
}
#endif
