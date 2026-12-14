#include "skin.h"

#include <algorithm>

#include "doctest/doctest.h"
#include "testutil.h"

using namespace testutil;
namespace fs = std::filesystem;

static FakePackage pkg(const std::string& file, uint32_t seed) {
    std::vector<uint8_t> o = random_bytes(70000, seed);
    return {file, o, changed(o, 1000, 5)};
}

static bool mentions(const std::vector<std::string>& problems, const std::string& text) {
    return std::any_of(problems.begin(), problems.end(), [&](const std::string& p) { return p.find(text) != std::string::npos; });
}

TEST_CASE("skins: two valid skins load, service folders are skipped") {
    TempDir dir;
    write_skin(dir.path(), "b-skin", "b", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1), pkg("UI_X.xxx", 2)});
    write_skin(dir.path(), "a-skin", "a", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    write_bytes(dir.path() / "a-skin" / "preview.jpg", {1, 2, 3});
    write_skin(dir.path(), "_originals", "orig", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    write_text(dir.path() / "settings.json", "{}");

    std::vector<std::string> problems;
    std::vector<Skin> skins = load_skins(dir.path(), &problems);
    CHECK(problems.empty());
    REQUIRE(skins.size() == 2);
    CHECK(skins[0].id == "a");
    CHECK(skins[0].title == "Скин a");
    CHECK(skins[0].hero_id == "Tremor");
    CHECK(skins[0].hero_title == "Герой Tremor");
    CHECK(skins[0].preview == dir.path() / "a-skin" / "preview.jpg");
    CHECK(skins[0].preview_option.empty());
    CHECK(skins[0].preview_both.empty());
    REQUIRE(skins[0].packages.size() == 1);
    const PackageEntry& e = skins[0].packages[0];
    CHECK(e.file == "CHAR_Tremor_A.xxx");
    CHECK(e.size == 70000);
    CHECK(e.patch == "CHAR_Tremor_A.patch");
    CHECK(e.original_sha256.size() == 64);
    CHECK(skins[1].packages.size() == 2);
}

TEST_CASE("skins: broken folders are reported and skipped") {
    TempDir dir;
    write_skin(dir.path(), "good", "good", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    fs::create_directories(dir.path() / "no-json");
    write_skin(dir.path(), "bad-json", "bad-json", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    write_text(dir.path() / "bad-json" / "skin.json", "{\"format\": 1, ");
    write_skin(dir.path(), "format2", "format2", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    {
        auto j = nlohmann::json::parse(read_bytes(dir.path() / "format2" / "skin.json"));
        j["format"] = 2;
        write_text(dir.path() / "format2" / "skin.json", j.dump());
    }
    write_skin(dir.path(), "no-patch", "no-patch", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    fs::remove(dir.path() / "no-patch" / "CHAR_Tremor_A.patch");

    std::vector<std::string> problems;
    std::vector<Skin> skins = load_skins(dir.path(), &problems);
    REQUIRE(skins.size() == 1);
    CHECK(skins[0].id == "good");
    CHECK(problems.size() == 4);
    CHECK(mentions(problems, "no-json"));
    CHECK(mentions(problems, "bad-json"));
    CHECK(mentions(problems, "format2"));
    CHECK(mentions(problems, "no-patch"));
}

TEST_CASE("skins: package and patch names cannot leave their folders") {
    TempDir dir;
    for (const char* name : {"../evil.xxx", "sub/evil.xxx", "evil.tfc", "..\\evil.xxx"}) {
        std::string folder = std::string("bad-") + std::to_string(std::hash<std::string>()(name));
        write_skin(dir.path(), folder, folder, "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
        auto j = nlohmann::json::parse(read_bytes(dir.path() / folder / "skin.json"));
        j["packages"][name] = j["packages"]["CHAR_Tremor_A.xxx"];
        j["packages"].erase("CHAR_Tremor_A.xxx");
        write_text(dir.path() / folder / "skin.json", j.dump());
    }
    write_skin(dir.path(), "bad-patch", "bad-patch", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    auto j = nlohmann::json::parse(read_bytes(dir.path() / "bad-patch" / "skin.json"));
    j["packages"]["CHAR_Tremor_A.xxx"]["patch"] = "../good/CHAR_Tremor_A.patch";
    write_text(dir.path() / "bad-patch" / "skin.json", j.dump());

    std::vector<std::string> problems;
    CHECK(load_skins(dir.path(), &problems).empty());
    CHECK(problems.size() == 5);
}

TEST_CASE("skins: duplicate id keeps the first folder") {
    TempDir dir;
    write_skin(dir.path(), "one", "same", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    write_skin(dir.path(), "two", "same", "Tremor", {pkg("CHAR_Tremor_A.xxx", 2)});
    std::vector<std::string> problems;
    std::vector<Skin> skins = load_skins(dir.path(), &problems);
    REQUIRE(skins.size() == 1);
    CHECK(skins[0].dir == dir.path() / "one");
    CHECK(mentions(problems, "two"));
}

TEST_CASE("skins: one picture of both colours is found next to or instead of the two separate ones") {
    TempDir dir;
    write_skin(dir.path(), "a-skin", "a", "Raiden", {pkg("CHAR_Raiden_B.xxx", 1)});
    write_bytes(dir.path() / "a-skin" / "preview_both.jpg", {1, 2, 3});
    std::vector<std::string> problems;
    std::vector<Skin> skins = load_skins(dir.path(), &problems);
    CHECK(problems.empty());
    REQUIRE(skins.size() == 1);
    CHECK(skins[0].preview_both == dir.path() / "a-skin" / "preview_both.jpg");
    CHECK(skins[0].preview.empty());
}

TEST_CASE("skins: folder with spaces and Cyrillic loads the same way") {
    TempDir dir;
    fs::path base = dir.path() / fs::u8path("Мои скины");
    write_skin(base, "тремор 1", "t1", "Tremor", {pkg("CHAR_Tremor_A.xxx", 1)});
    write_bytes(base / fs::u8path("тремор 1") / "preview_option.jpg", {1});
    std::vector<std::string> problems;
    std::vector<Skin> skins = load_skins(base, &problems);
    CHECK(problems.empty());
    REQUIRE(skins.size() == 1);
    CHECK(skins[0].dir == base / fs::u8path("тремор 1"));
    CHECK(skins[0].preview_option == base / fs::u8path("тремор 1") / "preview_option.jpg");
}

TEST_CASE("skins: missing Skins folder gives nothing and no problems") {
    TempDir dir;
    std::vector<std::string> problems;
    CHECK(load_skins(dir.path() / "nope", &problems).empty());
    CHECK(problems.empty());
}
