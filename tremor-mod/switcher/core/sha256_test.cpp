#include "sha256.h"

#include <stdexcept>
#include <string>

#include "doctest/doctest.h"
#include "testutil.h"

TEST_CASE("sha256 known vectors") {
    CHECK(sha256_hex(nullptr, 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(reinterpret_cast<const uint8_t*>("abc"), 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    std::string a(1000000, 'a');
    CHECK(sha256_hex(reinterpret_cast<const uint8_t*>(a.data()), a.size()) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST_CASE("sha256_file equals sha256 of the bytes") {
    testutil::TempDir dir;
    auto data = testutil::random_bytes(3 * 1024 * 1024 + 17, 42);
    testutil::write_bytes(dir.path() / "blob.bin", data);
    CHECK(sha256_file(dir.path() / "blob.bin") == sha256_hex(data.data(), data.size()));
}

TEST_CASE("sha256_file throws on a missing file") {
    CHECK_THROWS_AS(sha256_file("/nonexistent/mkxskins/x.bin"), std::runtime_error);
}
