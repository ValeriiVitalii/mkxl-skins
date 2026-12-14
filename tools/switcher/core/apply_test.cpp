#include "apply.h"

#include "doctest/doctest.h"
#include "state.h"
#include "world.h"

using namespace testutil;
namespace fs = std::filesystem;

namespace {

struct Run {
    World& w;
    std::vector<Skin> skins;
    HashCache cache;
    std::vector<std::string> log;

    explicit Run(World& world)
        : w(world), skins(load_skins(world.skins, nullptr)), cache(world.skins / "_hash_cache.json") {}

    ApplyResult choose(const std::string& hero, const std::string& skin, const ReplaceFn& replace = replace_file) {
        return apply_choice(skins, hero, skin, Paths{w.asset, w.skins, w.originals}, cache,
                            [this](const std::string& line) { log.push_back(line); }, replace);
    }
};

bool no_temp_files(const fs::path& dir) {
    for (const auto& e : fs::directory_iterator(dir))
        if (e.path().filename().u8string().find(".tmp") != std::string::npos) return false;
    return true;
}

void age(const fs::path& file) { fs::last_write_time(file, fs::last_write_time(file) - std::chrono::hours(1)); }

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

const char* kDone = "Готово. Новый вид — со следующего боя.";

}  // namespace

TEST_CASE("apply 1: default to a skin writes its results and keeps copies of the originals") {
    World w;
    Run r(w);
    ApplyResult res = r.choose("Tremor", "a");
    CHECK(res.ok);
    CHECK(res.message == kDone);
    CHECK(w.file("P1.xxx") == w.a1);
    CHECK(w.file("P2.xxx") == w.a2);
    CHECK(w.file("P3.xxx") == w.s3);
    CHECK(read_bytes(w.originals / "P1.xxx") == w.o1);
    CHECK(read_bytes(w.originals / "P2.xxx") == w.o2);
    CHECK(read_bytes(w.originals / "P3.xxx") == w.o3);
    CHECK(no_temp_files(w.asset));
    CHECK(no_temp_files(w.originals));
    CHECK(!r.log.empty());
    CHECK(detect_state(r.skins, "Tremor", w.asset, r.cache).skin_id == "a");
}

TEST_CASE("apply 2: switching skins leaves a shared package alone, default brings the originals back") {
    World w;
    Run r(w);
    REQUIRE(r.choose("Tremor", "a").ok);
    age(w.asset / "P3.xxx");
    auto p3_time = fs::last_write_time(w.asset / "P3.xxx");

    ApplyResult res = r.choose("Tremor", "b");
    CHECK(res.ok);
    CHECK(w.file("P1.xxx") == w.b1);
    CHECK(w.file("P2.xxx") == w.o2);
    CHECK(w.file("P3.xxx") == w.s3);
    CHECK(fs::last_write_time(w.asset / "P3.xxx") == p3_time);

    res = r.choose("Tremor", "");
    CHECK(res.ok);
    CHECK(res.message == kDone);
    CHECK(w.file("P1.xxx") == w.o1);
    CHECK(w.file("P2.xxx") == w.o2);
    CHECK(w.file("P3.xxx") == w.o3);
    CHECK(no_temp_files(w.asset));
}

TEST_CASE("apply 3: choosing the skin that is already there changes nothing") {
    World w;
    Run r(w);
    REQUIRE(r.choose("Tremor", "a").ok);
    for (const char* f : {"P1.xxx", "P2.xxx", "P3.xxx"}) age(w.asset / f);
    auto t1 = fs::last_write_time(w.asset / "P1.xxx");
    auto t2 = fs::last_write_time(w.asset / "P2.xxx");
    ApplyResult res = r.choose("Tremor", "a");
    CHECK(res.ok);
    CHECK(res.message == kDone);
    CHECK(fs::last_write_time(w.asset / "P1.xxx") == t1);
    CHECK(fs::last_write_time(w.asset / "P2.xxx") == t2);
}

TEST_CASE("apply 4: a foreign file without a saved copy is refused") {
    World w;
    std::vector<uint8_t> foreign = random_bytes(w.o2.size(), 99);
    write_bytes(w.asset / "P2.xxx", foreign);
    Run r(w);
    ApplyResult res = r.choose("Tremor", "b");
    CHECK(!res.ok);
    CHECK(res.message ==
          "Файлы героя «Герой Tremor» не совпадают с оригиналом игры, а сохранённой копии нет. "
          "Проверьте целостность файлов в Steam и попробуйте снова.");
    CHECK(w.file("P1.xxx") == w.o1);
    CHECK(w.file("P2.xxx") == foreign);
    CHECK(w.file("P3.xxx") == w.o3);
    CHECK(no_temp_files(w.asset));
}

TEST_CASE("apply 5: a skin made for another original is refused") {
    World w;
    Run first(w);
    REQUIRE(first.choose("Tremor", "a").ok);
    std::vector<uint8_t> other = random_bytes(w.o1.size(), 50);
    write_skin(w.skins, "c", "c", "Tremor", {{"P1.xxx", other, changed(other, 0, 1)}});
    Run r(w);
    ApplyResult res = r.choose("Tremor", "c");
    CHECK(!res.ok);
    CHECK(res.message == "Скин «Скин c» сделан для другой версии игры: P1.xxx не совпадает. Ничего не изменено.");
    CHECK(w.file("P1.xxx") == w.a1);
    CHECK(w.file("P2.xxx") == w.a2);
    CHECK(w.file("P3.xxx") == w.s3);
}

TEST_CASE("apply 5b: a patch that does not give the promised result is refused") {
    World w;
    write_skin(w.skins, "d", "d", "Tremor", {{"P1.xxx", w.o1, w.a1}});
    auto j = nlohmann::json::parse(read_bytes(w.skins / "d" / "skin.json"));
    j["packages"]["P1.xxx"]["result_sha256"] = sha(w.b1);
    write_text(w.skins / "d" / "skin.json", j.dump());
    Run r(w);
    ApplyResult res = r.choose("Tremor", "d");
    CHECK(!res.ok);
    CHECK(contains(res.message, "повреждена"));
    CHECK(w.file("P1.xxx") == w.o1);
    CHECK(no_temp_files(w.asset));
}

TEST_CASE("apply 6: a failed replace puts every package of the hero back to the original") {
    World w;
    Run r(w);
    REQUIRE(r.choose("Tremor", "b").ok);
    int calls = 0;
    ReplaceFn flaky = [&](const fs::path& from, const fs::path& to, std::string* error) {
        if (++calls == 2) {
            *error = "файл занят";
            return false;
        }
        return replace_file(from, to, error);
    };
    ApplyResult res = r.choose("Tremor", "a", flaky);
    CHECK(!res.ok);
    CHECK(res.message ==
          "Не удалось заменить P2.xxx: файл занят. Файлы героя возвращены к оригиналу. Попробуйте из главного меню.");
    CHECK(w.file("P1.xxx") == w.o1);
    CHECK(w.file("P2.xxx") == w.o2);
    CHECK(w.file("P3.xxx") == w.o3);
    CHECK(no_temp_files(w.asset));
}

TEST_CASE("apply 7: a package held by another hero's skin is refused") {
    World w(true);
    Run r(w);
    REQUIRE(r.choose("Reptile", "r").ok);
    ApplyResult res = r.choose("Tremor", "a");
    CHECK(!res.ok);
    CHECK(res.message == "P2.xxx уже занят скином «Скин r» героя «Герой Reptile». Сначала снимите с него все предметы и выберите «Стандартную».");
    CHECK(w.file("P1.xxx") == w.o1);
    CHECK(w.file("P2.xxx") == w.r2);
    CHECK(w.file("Q1.xxx") == w.q1);
}

TEST_CASE("apply 8: a read-only game folder changes nothing and leaves no temporary files") {
    World w;
    Run r(w);
    fs::permissions(w.asset, fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write,
                    fs::perm_options::remove);
    ApplyResult res = r.choose("Tremor", "a");
    fs::permissions(w.asset, fs::perms::owner_write, fs::perm_options::add);
    CHECK(!res.ok);
    CHECK(contains(res.message, "Не удалось записать файлы: "));
    CHECK(contains(res.message, ". Ничего не изменено."));
    CHECK(w.file("P1.xxx") == w.o1);
    CHECK(w.file("P2.xxx") == w.o2);
    CHECK(w.file("P3.xxx") == w.o3);
    CHECK(no_temp_files(w.asset));
}

TEST_CASE("apply: unknown skin id changes nothing") {
    World w;
    Run r(w);
    ApplyResult res = r.choose("Tremor", "zzz");
    CHECK(!res.ok);
    CHECK(w.file("P1.xxx") == w.o1);
}

TEST_CASE("apply: the message names the costume the skin is seen on, the game's own look needs none") {
    World w;
    std::vector<uint8_t> text = read_bytes(w.skins / "a" / "skin.json");
    nlohmann::json j = nlohmann::json::parse(text.begin(), text.end());
    j["costume"] = "B";
    j["costume_title"] = "Турнирный";
    write_text(w.skins / "a" / "skin.json", j.dump());
    Run r(w);
    const char* on_costume = "Готово. Со следующего боя — на костюме «Турнирный».";
    CHECK(r.choose("Tremor", "a").message == on_costume);
    CHECK(r.choose("Tremor", "a").message == on_costume);
    CHECK(r.choose("Tremor", "b").message == kDone);
    CHECK(r.choose("Tremor", "").message == kDone);
}
