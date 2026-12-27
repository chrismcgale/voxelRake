#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>

#include "voxelrake/voxel_key.hpp"

using namespace voxelrake;

namespace {
Cell cell_at(float x, float y, float z, float leaf, unsigned bits = 21) {
    const KeyedPoint keyed = make_key({x, y, z, 0}, {leaf, bits});
    REQUIRE(keyed.point_class == PointClass::kValid);
    return cell_of_key(keyed.key, bits);
}
}  // namespace

TEST_CASE("a cell covers its lower border and not its upper border") {
    CHECK(cell_at(0.0F, 0.5F, 0.49999997F, 0.5F).x == 0);
    CHECK(cell_at(0.0F, 0.5F, 0.49999997F, 0.5F).y == 1);
    CHECK(cell_at(0.0F, 0.5F, 0.49999997F, 0.5F).z == 0);
}

TEST_CASE("negative coordinates round down, not to zero") {
    const Cell c = cell_at(-0.1F, -0.5F, -0.50001F, 0.5F);
    CHECK(c.x == -1);
    CHECK(c.y == -1);
    CHECK(c.z == -2);
    CHECK(cell_at(-0.0F, 0, 0, 0.5F).x == 0);
}

TEST_CASE("keys have the documented layout") {
    // Cell (1, 2, 3) with 4 bits for each axis: biased (9, 10, 11).
    CHECK(make_key({1.5F, 2.5F, 3.5F, 0}, {1.0F, 4}).key == ((11U << 8) | (10U << 4) | 9U));
    CHECK(make_key({-8.0F, -8.0F, -8.0F, 0}, {1.0F, 4}).key == 0);
    CHECK(make_key({7.5F, 7.5F, 7.5F, 0}, {1.0F, 4}).key == 0xfff);
}

TEST_CASE("the range limit rejects a point and does not wrap it") {
    for (const unsigned bits : {1U, 4U, 13U, 21U}) {
        const float limit = std::ldexp(1.0F, static_cast<int>(bits) - 1);
        const VoxelConfig config{1.0F, bits};
        CHECK(make_key({-limit, 0, 0, 0}, config).point_class == PointClass::kValid);
        CHECK(make_key({0, limit, 0, 0}, config).point_class == PointClass::kOutOfRange);
        CHECK(make_key({0, limit, 0, 0}, config).key == kRejectedKey);
        CHECK(make_key({0, std::nextafter(limit, 0.0F), 0, 0}, config).point_class ==
              PointClass::kValid);
        CHECK(make_key({0, 0, std::nextafter(-limit, -INFINITY), 0}, config).point_class ==
              PointClass::kOutOfRange);
        CHECK(make_key({3e38F, 0, 0, 0}, config).point_class == PointClass::kOutOfRange);
    }
    // The quotient itself overflows to infinity.
    CHECK(make_key({3e38F, 0, 0, 0}, {0.01F, 21}).point_class == PointClass::kOutOfRange);
}

TEST_CASE("NaN and infinity are not finite on each axis") {
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
        CHECK(make_key({bad, 0, 0, 0}, {}).point_class == PointClass::kNonFinite);
        CHECK(make_key({0, bad, 0, 0}, {}).point_class == PointClass::kNonFinite);
        CHECK(make_key({0, 0, bad, 0}, {}).point_class == PointClass::kNonFinite);
        CHECK(make_key({0, 0, 0, bad}, {}).point_class == PointClass::kValid);
    }
}

TEST_CASE("a valid key is smaller than the rejected key in the sorted bits") {
    for (unsigned bits = 1; bits <= kMaxAxisBits; ++bits) {
        const VoxelConfig config{1.0F, bits};
        const float top = std::ldexp(1.0F, static_cast<int>(bits) - 1) - 1.0F;
        const std::uint64_t mask = ~std::uint64_t{0} >> (64 - sort_bits(config));
        CHECK((make_key({top, top, top, 0}, config).key & mask) < (kRejectedKey & mask));
    }
}

TEST_CASE("the configuration check rejects bad values") {
    CHECK(is_valid({0.1F, 21}));
    CHECK_FALSE(is_valid({0.0F, 21}));
    CHECK_FALSE(is_valid({-0.1F, 21}));
    CHECK_FALSE(is_valid({std::numeric_limits<float>::quiet_NaN(), 21}));
    CHECK_FALSE(is_valid({std::numeric_limits<float>::infinity(), 21}));
    CHECK_FALSE(is_valid({0.1F, 0}));
    CHECK_FALSE(is_valid({0.1F, 22}));
}
