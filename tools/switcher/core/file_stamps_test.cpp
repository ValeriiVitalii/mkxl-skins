#include "file_stamps.h"

#include "doctest/doctest.h"
#include "testutil.h"

using namespace testutil;
namespace fs = std::filesystem;

TEST_CASE("file stamps: a preview is read again only after it changes on disk") {
    TempDir dir;
    fs::path file = dir.path() / fs::u8path("превью.png");
    write_bytes(file, random_bytes(1000, 1));

    FileStamps stamps;
    CHECK(stamps.changed(file));
    CHECK_FALSE(stamps.changed(file));

    // A rebuilt skin writes its preview under the same name.
    write_bytes(file, random_bytes(1000, 2));
    fs::last_write_time(file, fs::last_write_time(file) + std::chrono::seconds(5));
    CHECK(stamps.changed(file));
    CHECK_FALSE(stamps.changed(file));
}

TEST_CASE("file stamps: a missing preview is reported once and again when it appears") {
    TempDir dir;
    fs::path file = dir.path() / "preview.png";

    FileStamps stamps;
    CHECK(stamps.changed(file));
    CHECK_FALSE(stamps.changed(file));

    write_bytes(file, random_bytes(1000, 1));
    CHECK(stamps.changed(file));
}
