#include "hash_cache.h"

#include "doctest/doctest.h"
#include "testutil.h"

using namespace testutil;
namespace fs = std::filesystem;

TEST_CASE("hash cache: hashes once per file version and survives a restart") {
    TempDir dir;
    fs::path file = dir.path() / fs::u8path("пакет 1.xxx");
    write_bytes(file, random_bytes(100000, 1));
    fs::path cache_file = dir.path() / "_hash_cache.json";

    HashCache cache(cache_file);
    CHECK(cache.sha256(file) == sha256_file(file));
    CHECK(cache.computed() == 1);
    CHECK(cache.sha256(file) == sha256_file(file));
    CHECK(cache.computed() == 1);

    // Steam verification rewrites a file with the same size and a new time.
    write_bytes(file, random_bytes(100000, 2));
    fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds(5));
    CHECK(cache.sha256(file) == sha256_file(file));
    CHECK(cache.computed() == 2);

    cache.save();
    HashCache again(cache_file);
    CHECK(again.sha256(file) == sha256_file(file));
    CHECK(again.computed() == 0);
}

TEST_CASE("hash cache: broken cache file is ignored") {
    TempDir dir;
    fs::path file = dir.path() / "a.xxx";
    write_bytes(file, random_bytes(1000, 1));
    write_text(dir.path() / "_hash_cache.json", "{broken");
    HashCache cache(dir.path() / "_hash_cache.json");
    CHECK(cache.sha256(file) == sha256_file(file));
    CHECK(cache.computed() == 1);
}

TEST_CASE("hash cache: missing file throws") {
    TempDir dir;
    HashCache cache(dir.path() / "_hash_cache.json");
    CHECK_THROWS(cache.sha256(dir.path() / "none.xxx"));
}
