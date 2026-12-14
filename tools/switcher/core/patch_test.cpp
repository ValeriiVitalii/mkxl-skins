#include "patch.h"

#include "doctest/doctest.h"
#include "testutil.h"

using namespace testutil;

TEST_CASE("patch: COPY, DATA and ZERO build the result in order") {
    std::vector<uint8_t> src = random_bytes(1000, 1);
    std::vector<uint8_t> patch = patch_header(src.size(), 10 + 3 + 4);
    patch.push_back(1);
    put<uint64_t>(patch, 100);
    put<uint32_t>(patch, 10);
    patch.push_back(2);
    put<uint32_t>(patch, 3);
    patch.insert(patch.end(), {'a', 'b', 'c'});
    patch.push_back(3);
    put<uint32_t>(patch, 4);
    patch.push_back(0);

    std::vector<uint8_t> expected(src.begin() + 100, src.begin() + 110);
    expected.insert(expected.end(), {'a', 'b', 'c', 0, 0, 0, 0});
    CHECK(apply_patch(src, patch) == expected);
}

TEST_CASE("patch: roundtrip of a 200 KB change") {
    std::vector<uint8_t> src = random_bytes(200000, 2);
    std::vector<uint8_t> res = changed(src, 5000, 7);
    std::fill(res.begin() + 90000, res.begin() + 94096, 0);
    res.resize(201000, 9);
    CHECK(apply_patch(src, simple_patch(src, res)) == res);
}

TEST_CASE("patch: POOL takes bytes of the kit's shared pool, in version 2 only") {
    std::vector<uint8_t> src = random_bytes(1000, 1), pool = random_bytes(500, 2);
    PoolReader reader = [&](uint64_t offset, size_t length, uint8_t* out) {
        if (offset > pool.size() || length > pool.size() - offset) return false;
        std::copy_n(pool.begin() + offset, length, out);
        return true;
    };
    auto patch = [&](uint32_t version, uint64_t offset, uint32_t length, uint64_t size) {
        std::vector<uint8_t> p = patch_header(src.size(), size, version);
        p.push_back(1);
        put<uint64_t>(p, 0);
        put<uint32_t>(p, 5);
        p.push_back(4);
        put<uint64_t>(p, offset);
        put<uint32_t>(p, length);
        p.push_back(0);
        return p;
    };
    std::vector<uint8_t> expected(src.begin(), src.begin() + 5);
    expected.insert(expected.end(), pool.begin() + 490, pool.end());
    CHECK(apply_patch(src, patch(2, 490, 10, 15), reader) == expected);
    CHECK_THROWS_AS(apply_patch(src, patch(2, 491, 10, 15), reader), PatchError);
    CHECK_THROWS_AS(apply_patch(src, patch(2, 490, 10, 14), reader), PatchError);
    CHECK_THROWS_AS(apply_patch(src, patch(2, 490, 10, 15)), PatchError);
    CHECK_THROWS_AS(apply_patch(src, patch(1, 490, 10, 15), reader), PatchError);
}

TEST_CASE("patch: damaged patches are refused") {
    std::vector<uint8_t> src = random_bytes(50000, 3);
    std::vector<uint8_t> res = changed(src, 100, 1);
    std::vector<uint8_t> good = simple_patch(src, res);
    REQUIRE(apply_patch(src, good) == res);

    SUBCASE("magic") {
        std::vector<uint8_t> p = good;
        p[0] = 'X';
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("version") {
        std::vector<uint8_t> p = good;
        p[4] = 3;
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("source size") {
        std::vector<uint8_t> shorter(src.begin(), src.end() - 1);
        CHECK_THROWS_AS(apply_patch(shorter, good), PatchError);
    }
    SUBCASE("copy out of range") {
        std::vector<uint8_t> p = patch_header(src.size(), 100);
        p.push_back(1);
        put<uint64_t>(p, src.size() - 10);
        put<uint32_t>(p, 100);
        p.push_back(0);
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("copy offset overflow") {
        std::vector<uint8_t> p = patch_header(src.size(), 100);
        p.push_back(1);
        put<uint64_t>(p, UINT64_MAX - 10);
        put<uint32_t>(p, 100);
        p.push_back(0);
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("truncated before END") {
        std::vector<uint8_t> p(good.begin(), good.end() - 1);
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("truncated inside DATA") {
        std::vector<uint8_t> p = patch_header(src.size(), 100);
        p.push_back(2);
        put<uint32_t>(p, 100);
        p.insert(p.end(), {'a', 'b'});
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("truncated header") {
        std::vector<uint8_t> p(good.begin(), good.begin() + 10);
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("result size") {
        std::vector<uint8_t> p = good;
        p[16] ^= 1;
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("unknown command") {
        std::vector<uint8_t> p = patch_header(src.size(), 0);
        p.push_back(9);
        p.push_back(0);
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
    SUBCASE("bytes after END") {
        std::vector<uint8_t> p = good;
        p.push_back(0);
        CHECK_THROWS_AS(apply_patch(src, p), PatchError);
    }
}
