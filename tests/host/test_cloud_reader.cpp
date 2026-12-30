// The reader of the ROS node does not need ROS.
#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <limits>

#include "voxelrake_ros/cloud_reader.hpp"

using namespace voxelrake_ros;

namespace {

constexpr std::uint8_t kFloat32 = 7, kFloat64 = 8, kUint32 = 6, kUint16 = 4;

template <class T>
void put(std::vector<std::uint8_t>& bytes, std::size_t offset, T value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

// Points i = 0, 1, ... at (i, -i, 0.5 i), with 8 bytes for the time at offset 16 and a gap of 4
// bytes after each row.
struct Message {
    std::vector<std::uint8_t> bytes;
    CloudBytes cloud;

    Message(std::uint32_t width, std::uint32_t height) {
        cloud.fields = {{"x", 0, kFloat32}, {"y", 4, kFloat32}, {"z", 8, kFloat32}};
        cloud.width = width;
        cloud.height = height;
        cloud.point_step = 24;
        cloud.row_step = 24 * width + 4;
        cloud.stamp = 1'700'000'000.25;
        bytes.resize(static_cast<std::size_t>(cloud.row_step) * height);
        for (std::uint32_t i = 0; i < width * height; ++i) {
            const auto v = static_cast<float>(i);
            put(bytes, at(i), v);
            put(bytes, at(i) + 4, -v);
            put(bytes, at(i) + 8, 0.5F * v);
        }
        cloud.data = bytes;
    }
    std::size_t at(std::uint32_t i) const {
        return static_cast<std::size_t>(i / cloud.width) * cloud.row_step + i % cloud.width * 24;
    }
};

}  // namespace

TEST_CASE("the cloud reader reads rows with a gap") {
    const Message message(5, 3);
    Cloud cloud;
    REQUIRE(read_cloud(message.cloud, cloud).empty());
    REQUIRE(cloud.points.size() == 15);
    CHECK(cloud.times.empty());
    CHECK(cloud.points[7].x == 7);
    CHECK(cloud.points[14].y == -14);
    CHECK(cloud.points[14].z == 7);
    CHECK(cloud.points[14].w == 0);
}

TEST_CASE("the cloud reader reads the time formats of different sensors") {
    Message message(4, 1);
    Cloud cloud;
    const auto read = [&](const char* name, std::uint8_t type) {
        message.cloud.fields.resize(3);
        message.cloud.fields.push_back({name, 16, type});
        REQUIRE(read_cloud(message.cloud, cloud).empty());
        REQUIRE(cloud.times.size() == 4);
        return cloud.times[2];
    };
    put(message.bytes, message.at(2) + 16, std::uint32_t{50'000'000});
    CHECK(read("t", kUint32) == 0.05F);
    CHECK(read("offset_time", kUint32) == 0.05F);
    put(message.bytes, message.at(2) + 16, -0.03F);
    CHECK(read("time", kFloat32) == -0.03F);
    for (const double value :
         {0.0625, message.cloud.stamp + 0.0625, (message.cloud.stamp + 0.0625) * 1e9}) {
        put(message.bytes, message.at(2) + 16, value);
        CHECK(std::abs(read("timestamp", kFloat64) - 0.0625F) < 1e-6F);
    }
    // A field with a known name and another type is not a time.
    message.cloud.fields.back() = {"t", 16, kUint16};
    REQUIRE(read_cloud(message.cloud, cloud).empty());
    CHECK(cloud.times.empty());
}

TEST_CASE("the cloud reader rejects bad messages and does not read outside of the data") {
    Cloud cloud;
    const auto fails = [&](auto&& change) {
        Message message(5, 3);
        change(message.cloud);
        return !read_cloud(message.cloud, cloud).empty() && cloud.points.empty();
    };
    const std::uint32_t huge = std::numeric_limits<std::uint32_t>::max();
    CHECK(fails([](CloudBytes& c) { c.big_endian = true; }));
    CHECK(fails([](CloudBytes& c) { c.fields.pop_back(); }));
    CHECK(fails([](CloudBytes& c) { c.fields[0].type = kFloat64; }));
    CHECK(fails([](CloudBytes& c) { c.fields[2].offset = 21; }));
    CHECK(fails([&](CloudBytes& c) { c.fields[2].offset = huge; }));
    CHECK(fails([](CloudBytes& c) { c.width = 6; }));
    CHECK(fails([](CloudBytes& c) { c.height = 4; }));
    CHECK(fails([&](CloudBytes& c) { c.width = c.height = huge; }));
    CHECK(fails([&](CloudBytes& c) { c.width = c.height = c.point_step = c.row_step = huge; }));
    CHECK(fails([](CloudBytes& c) { c.row_step = 100; }));
    CHECK(fails([](CloudBytes& c) { c.row_step = 0; }));
    CHECK(fails([](CloudBytes& c) { c.point_step = 0; }));
    CHECK(fails([](CloudBytes& c) { c.data = c.data.first(c.data.size() - 5); }));
    // The last row can be without its gap.
    Message message(5, 3);
    message.cloud.data = message.cloud.data.first(message.bytes.size() - 4);
    CHECK(read_cloud(message.cloud, cloud).empty());
    CHECK(cloud.points.size() == 15);
    // An empty cloud is a valid cloud.
    message.cloud.width = 0;
    message.cloud.data = {};
    CHECK(read_cloud(message.cloud, cloud).empty());
    CHECK(cloud.points.empty());
}
