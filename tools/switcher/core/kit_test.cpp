#include "kit.h"

#include "apply.h"
#include "doctest/doctest.h"
#include "state.h"
#include "testutil.h"

using namespace testutil;
namespace fs = std::filesystem;

namespace {

struct KitWorld {
    TempDir tmp;
    fs::path asset = tmp.path() / "Asset", skins = tmp.path() / "Skins";
    FakeKit kit;

    KitWorld() {
        kit.original = random_bytes(100 * 1024, 1);
        kit.write(skins, "tremor-a");
        write_bytes(asset / kit.file, kit.original);
    }
};

const Skin* find(const std::vector<Skin>& skins, const std::string& id) {
    for (const Skin& s : skins)
        if (s.id == id) return &s;
    return nullptr;
}

}  // namespace

TEST_CASE("kit: every combination is a skin, the kit tells what they are made of") {
    KitWorld w;
    std::vector<std::string> problems;
    std::vector<Kit> kits;
    std::vector<Skin> skins = load_skins(w.skins, &problems, &kits);
    CHECK(problems.empty());
    CHECK(skins.size() == 11);
    REQUIRE(kits.size() == 1);
    const Kit& k = kits[0];
    CHECK(k.costume_title == "Основной");
    REQUIRE(k.palettes.size() == 2);
    CHECK(k.palettes[0].colors[0] == 0x010203);
    REQUIRE(k.sets.size() == 1);
    REQUIRE(k.sets[0].items.size() == 3);
    CHECK(k.sets[0].items[0].note == "На плечах");
    CHECK(k.sets[0].items[2].needs == std::vector<std::string>{"pads"});

    const Skin* full = find(skins, "tremor-a:red:set1:pads+belt+back");
    REQUIRE(full);
    CHECK(full->title == "Гроза, Красная");
    CHECK(full->kit == "tremor-a");
    CHECK(full->costume == "A");
    const Skin* bare = find(skins, "tremor-a:red");
    REQUIRE(bare);
    CHECK(bare->set.empty());
    CHECK(bare->items.empty());
    CHECK(bare->title == "Красная");
    CHECK(!find(skins, "tremor-a:default"));
}

TEST_CASE("kit: every combination goes into the game, is recognised there and gives the originals back") {
    KitWorld w;
    std::vector<Skin> skins = load_skins(w.skins, nullptr);
    HashCache cache(w.skins / "_hash_cache.json");
    Paths paths{w.asset, w.skins, w.skins / "_originals"};
    auto choose = [&](const std::string& id) { return apply_choice(skins, "Tremor", id, paths, cache, [](const std::string&) {}); };
    for (const Skin& s : skins) {
        INFO(s.id);
        REQUIRE(choose(s.id).ok);
        CHECK(read_bytes(w.asset / w.kit.file) == w.kit.result(s.items, s.palette));
        HeroState st = detect_state(skins, "Tremor", w.asset, cache);
        CHECK(st.kind == HeroStateKind::Skin);
        CHECK(st.skin_id == s.id);
    }
    REQUIRE(choose("").ok);
    CHECK(read_bytes(w.asset / w.kit.file) == w.kit.original);
}

TEST_CASE("kit: a damaged pool leaves the game's file alone") {
    KitWorld w;
    std::vector<uint8_t> data = read_bytes(w.skins / "tremor-a" / "kit.bin");
    std::fill_n(data.begin(), w.kit.meta["pool"].get<size_t>(), 0);
    write_bytes(w.skins / "tremor-a" / "kit.bin", data);
    std::vector<Skin> skins = load_skins(w.skins, nullptr);
    HashCache cache(w.skins / "_hash_cache.json");
    ApplyResult r = apply_choice(skins, "Tremor", "tremor-a:red", Paths{w.asset, w.skins, w.skins / "_originals"}, cache,
                                 [](const std::string&) {});
    CHECK(!r.ok);
    CHECK(r.message == "Папка скина «tremor-a» повреждена: не собрать P1.xxx. Скопируйте её заново. Ничего не изменено.");
    CHECK(read_bytes(w.asset / w.kit.file) == w.kit.original);
}

TEST_CASE("kit: a folder with a wrong description is reported and skipped whole") {
    KitWorld w;
    nlohmann::json& j = w.kit.meta;
    std::string want;
    SUBCASE("no data file") {
        fs::remove(w.skins / "tremor-a" / "kit.bin");
        want = "нет файла kit.bin";
    }
    SUBCASE("data file copied in part") {
        fs::resize_file(w.skins / "tremor-a" / "kit.bin", 1000);
        want = "короче";
    }
    SUBCASE("a name that leads out of the folder") {
        j["data"] = "../kit.bin";
        want = "недопустимое имя";
    }
    SUBCASE("a package name that leads out of Asset") {
        j["files"]["../P1.xxx"] = j["files"]["P1.xxx"];
        want = "недопустимое имя";
    }
    SUBCASE("an item nobody described") {
        j["builds"][1]["items"][0] = "cape";
        want = "«cape» не описан";
    }
    SUBCASE("a result that is not there") {
        j["builds"][1]["files"]["P1.xxx"] = 99;
        want = "неполное описание";
    }
    SUBCASE("a missing field") {
        j.erase("palettes");
        want = "palettes";
    }
    SUBCASE("a field of another type") {
        j["sets"] = "set1";
        want = "неполное описание";
    }
    SUBCASE("no sets") {
        j["sets"] = nlohmann::json::array();
        j["builds"] = {j["builds"][0]};
        want = "нет ни одного набора";
    }
    SUBCASE("a set without items") {
        j["sets"].push_back({{"id", "set2"}, {"title", "Пустой"}, {"items", nlohmann::json::array()}});
        want = "«set2» нет предметов";
    }
    SUBCASE("no palette of the game's own colours") {
        j["palettes"][0]["id"] = "own";
        want = "«default» не описан";
    }
    SUBCASE("a number that is not a whole one") {
        j["files"]["P1.xxx"]["size"] = 1e300;
        want = "целое число";
    }
    SUBCASE("a negative number") {
        j["builds"][1]["files"]["P1.xxx"] = -1;
        want = "целое число";
    }
    SUBCASE("a picture that leads out of the folder") {
        nlohmann::json side = {{"file", "../x.png"}, {"at", {0, 0}}};
        j["art"] = {{"canvas", {520, 900}}, {"dolls", {{"red", {{"front", side}, {"back", side}}}}}, {"items", nlohmann::json::object()}};
        want = "недопустимое имя";
    }
    w.kit.save(w.skins, "tremor-a");
    std::vector<std::string> problems;
    std::vector<Kit> kits;
    CHECK(load_skins(w.skins, &problems, &kits).empty());
    CHECK(kits.empty());
    REQUIRE(problems.size() == 1);
    INFO(problems[0]);
    CHECK(problems[0].find("tremor-a") != std::string::npos);
    CHECK(problems[0].find(want) != std::string::npos);
}

TEST_CASE("kit: the second kit of a costume is skipped, another costume's one is not") {
    KitWorld w;
    w.kit.write(w.skins, "tremor-a2");
    w.kit.write(w.skins, "raiden-a", "Raiden");
    std::vector<std::string> problems;
    std::vector<Kit> kits;
    std::vector<Skin> skins = load_skins(w.skins, &problems, &kits);
    REQUIRE(kits.size() == 2);
    CHECK(kits[0].id == "raiden-a");
    CHECK(kits[1].id == "tremor-a");
    CHECK(skins.size() == 2 * 11);
    REQUIRE(problems.size() == 1);
    CHECK(problems[0] == "«tremor-a2»: у этого костюма уже есть комплект в другой папке");
}

TEST_CASE("kit: pictures are found by palette, set, item and side") {
    KitWorld w;
    // Kits built before 2026-12-15 also give each layer an "anchor"; nothing reads it any more.
    auto side = [](const char* file) { return nlohmann::json{{"file", file}, {"at", {10, 20}}, {"anchor", {0.25, 0.5}}}; };
    w.kit.meta["art"] = {{"canvas", {520, 900}},
                         {"dolls", {{"red", {{"front", side("f.png")}, {"back", side("b.png")}}}}},
                         {"items", {{"red", {{"set1", {{"pads", {{"icon", {{"file", "i.png"}}}, {"back", side("p.png")}}}}}}}}}};
    w.kit.save(w.skins, "tremor-a");
    std::vector<std::string> problems;
    std::vector<Kit> kits;
    load_skins(w.skins, &problems, &kits);
    CHECK(problems.empty());
    REQUIRE(kits.size() == 1);
    CHECK(kits[0].canvas_w == 520);
    CHECK(kits[0].dolls["red"][kBack].file == w.skins / "tremor-a" / "b.png");
    REQUIRE(kits[0].art_of("red", "set1", "pads"));
    CHECK(!kits[0].art_of("default", "set1", "pads"));
    CHECK(!kits[0].art_of("red", "set1", "belt"));
    const ItemArt& pads = *kits[0].art_of("red", "set1", "pads");
    CHECK(pads.icon == w.skins / "tremor-a" / "i.png");
    CHECK(pads.sides[kFront].file.empty());
    CHECK(pads.sides[kBack].x == 10);
    CHECK(pads.sides[kBack].y == 20);
}
