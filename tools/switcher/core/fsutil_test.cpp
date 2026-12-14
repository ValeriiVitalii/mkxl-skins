#include "fsutil.h"

#include <string>

#include "doctest/doctest.h"
#include "testutil.h"

using testutil::read_bytes;
using testutil::TempDir;
using testutil::write_text;

static std::string text_of(const std::filesystem::path& file) {
    auto b = read_bytes(file);
    return std::string(b.begin(), b.end());
}

TEST_CASE("replace_file replaces an existing target") {
    TempDir dir;
    write_text(dir.path() / "to.bin", "old");
    write_text(dir.path() / "from.bin", "new");
    std::string error;
    CHECK(replace_file(dir.path() / "from.bin", dir.path() / "to.bin", &error));
    CHECK(error.empty());
    CHECK(text_of(dir.path() / "to.bin") == "new");
    CHECK_FALSE(std::filesystem::exists(dir.path() / "from.bin"));
}

TEST_CASE("replace_file reports a missing source") {
    TempDir dir;
    write_text(dir.path() / "to.bin", "old");
    std::string error;
    CHECK_FALSE(replace_file(dir.path() / "missing.bin", dir.path() / "to.bin", &error));
    CHECK_FALSE(error.empty());
    CHECK(text_of(dir.path() / "to.bin") == "old");
}

TEST_CASE("read_file and write_file: roundtrip with a Cyrillic name") {
    testutil::TempDir dir;
    auto file = dir.path() / std::filesystem::u8path("пакет 1.xxx");
    std::vector<uint8_t> data = testutil::random_bytes(300000, 7), back;
    std::string error;
    CHECK(write_file(file, data, &error));
    CHECK(read_file(file, &back, &error));
    CHECK(back == data);
}

TEST_CASE("read_file and write_file: errors come back in Russian") {
    testutil::TempDir dir;
    std::vector<uint8_t> back;
    std::string error;
    CHECK_FALSE(read_file(dir.path() / "none.xxx", &back, &error));
    CHECK(error == "файл не найден");
    std::filesystem::permissions(dir.path(), std::filesystem::perms::owner_write, std::filesystem::perm_options::remove);
    CHECK_FALSE(write_file(dir.path() / "new.xxx", {1, 2, 3}, &error));
    CHECK(error == "нет прав на запись");
    std::filesystem::permissions(dir.path(), std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
    CHECK_FALSE(std::filesystem::exists(dir.path() / "new.xxx"));
}
