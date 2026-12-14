#include "wardrobe.h"

#include "doctest/doctest.h"
#include "testutil.h"

using namespace testutil;
using namespace wardrobe;

namespace {

struct Wardrobes {
    TempDir dir;
    std::vector<Kit> kits;
    std::vector<Skin> skins;
    std::vector<Costume> costumes;

    explicit Wardrobes(bool with_old = false) {
        FakeKit kit;
        kit.original = random_bytes(100 * 1024, 1);
        kit.write(dir.path(), "tremor-a");
        if (with_old) {
            auto old = [&](const std::string& id, nlohmann::json extra) {
                write_skin(dir.path(), id, id, "Tremor", {{"CHAR_Tremor_A.xxx", random_bytes(9000, 2), random_bytes(9000, 3)}});
                nlohmann::json j = nlohmann::json::parse(read_bytes(dir.path() / id / "skin.json"));
                j.update(extra);
                write_text(dir.path() / id / "skin.json", j.dump());
            };
            old("old-a-red", {{"set", "set1"}, {"set_title", "Набор 1"}, {"palette", "red"}, {"palette_title", "Красная"}});
            old("old-set1", {{"set", "set1"}, {"set_title", "Набор 1"}, {"palette", "default"}});
            old("x-test-glow", nlohmann::json::object());
        }
        skins = load_skins(dir.path(), nullptr, &kits);
        costumes = costumes_of(skins, kits);
    }

    const Costume& costume() const { return costumes.at(0); }
    const Skin* skin(const std::string& id) const {
        for (const Skin& s : skins)
            if (s.id == id) return &s;
        return nullptr;
    }
};

using Ids = std::set<std::string>;

}  // namespace

TEST_CASE("wardrobe: every choice the window can make leads to its skin and back") {
    Wardrobes w;
    REQUIRE(w.costumes.size() == 1);
    REQUIRE(w.costume().tabs.size() == 1);
    const Tab& tab = w.costume().tabs[0];
    for (const auto& items : FakeKit::subsets())
        for (const KitPalette& p : tab.palettes) {
            Outfit o{tab.id, p.id, Ids(items.begin(), items.end())};
            std::optional<std::string> id = skin_of(w.skins, w.costume(), o);
            REQUIRE(id);
            CHECK(id->empty() == (items.empty() && p.id == "default"));
            Outfit back = outfit_of(w.costume(), w.skin(*id));
            CHECK(back.worn == o.worn);
            CHECK(back.palette == o.palette);
            CHECK(back.tab == o.tab);
        }
    CHECK(!skin_of(w.skins, w.costume(), {"set1", "red", {"back"}}));
}

TEST_CASE("wardrobe: an item goes on and off with what it hangs on") {
    Wardrobes w;
    const Tab& tab = w.costume().tabs[0];
    Ids worn;
    auto others = toggle(tab, worn, "back");
    CHECK(worn == Ids{"pads", "back"});
    REQUIRE(others.size() == 1);
    CHECK(others[0]->id == "pads");
    CHECK(toggle(tab, worn, "belt").empty());
    others = toggle(tab, worn, "pads");
    CHECK(worn == Ids{"belt"});
    REQUIRE(others.size() == 1);
    CHECK(others[0]->id == "back");
    CHECK(toggle(tab, worn, "pads").empty());
    CHECK(worn == Ids{"pads", "belt"});
}

TEST_CASE("wardrobe: a chain of items goes off whole") {
    Tab tab{"s", "S", {{"a", "A", "", {}}, {"b", "B", "", {"a"}}, {"c", "C", "", {"b"}}}, {}, false};
    Ids worn;
    CHECK(toggle(tab, worn, "c").size() == 2);
    CHECK(worn == Ids{"a", "b", "c"});
    CHECK(toggle(tab, worn, "a").size() == 2);
    CHECK(worn.empty());
}

TEST_CASE("wardrobe: the line by the button names what will change") {
    Wardrobes w;
    const Tab& tab = w.costume().tabs[0];
    Outfit game{"set1", "red", {"pads", "belt"}};
    auto text = [&](const std::string& palette, Ids worn, const Outfit& now) { return changes_text(tab, {"set1", palette, worn}, now); };
    CHECK(text("red", {"pads"}, game) == "Не применено: 1\u00a0предмет");
    CHECK(text("default", {"pads", "back"}, game) == "Не применено: 2\u00a0предмета, расцветка");
    CHECK(text("default", {"pads", "belt"}, game) == "Не применено: расцветка");
    CHECK(text("red", {}, game) == "Останется только расцветка");
    CHECK(text("default", {}, game) == "Станет как в игре, без скина");
    CHECK(text("red", {}, {"set1", "default", {}}) == "Не применено: расцветка");
    CHECK(text("red", {"pads", "belt", "back"}, {"set1", "default", {}}) == "Не применено: 3\u00a0предмета, расцветка");
    CHECK(text("red", {"pads"}, {"set2", "red", {"cape"}}) == "Не применено: другой набор");
    CHECK(!item_changed({"set1", "red", {"pads"}}, {"set2", "red", {"cape"}}, "pads"));
    CHECK(item_changed({"set1", "red", {"pads"}}, {"set1", "red", {}}, "pads"));
}

TEST_CASE("wardrobe: skins of format 1 stand next to the kit and come off whole") {
    Wardrobes w(true);
    REQUIRE(w.costumes.size() == 1);
    const Costume& c = w.costume();
    REQUIRE(c.tabs.size() == 3);
    const Tab &old = c.tabs[1], &test = c.tabs[2];
    CHECK(old.title == "Набор 1");
    CHECK(old.whole);
    REQUIRE(old.items.size() == 1);
    REQUIRE(old.palettes.size() == 2);
    CHECK(old.palettes[0].id == "default");
    CHECK(old.palettes[0].title == "Стандартная");
    CHECK(test.title == "Скин x-test-glow");

    for (const char* id : {"old-set1", "old-a-red", "x-test-glow"}) {
        Outfit o = outfit_of(c, w.skin(id));
        CHECK(skin_of(w.skins, c, o) == std::string(id));
        toggle(*tab_of(c, o.tab), o.worn, "*");
        CHECK(skin_of(w.skins, c, o) == std::string());
        CHECK(changes_text(*tab_of(c, o.tab), o, outfit_of(c, w.skin(id))) == "Станет как в игре, без скина");
    }
}

TEST_CASE("fitting: the choice follows the game until the first click and after it is applied") {
    Wardrobes w;
    const Costume& c = w.costume();
    const Tab& tab = c.tabs[0];
    Fitting fit;
    fit.follow(c, {"set1", "default", {}});
    fit.follow(c, {"set1", "red", {"pads"}});
    CHECK(fit.chosen().palette == "red");
    CHECK(fit.chosen().worn == Ids{"pads"});
    fit.take_item(tab, "belt");
    fit.follow(c, {"set1", "default", {}});
    CHECK(fit.chosen().worn == Ids{"pads", "belt"});
    fit.applied();
    fit.follow(c, {"set1", "red", {"pads", "belt"}});
    fit.follow(c, {"set1", "default", {}});
    CHECK(fit.chosen().worn.empty());
}

TEST_CASE("fitting: a costume left without items stays at its set") {
    Wardrobes w;
    Costume c = w.costume();
    c.tabs.push_back({"set2", "Вторая", c.tabs[0].items, c.tabs[0].palettes, false});
    Fitting f;
    f.follow(c, {"set1", "default", {}});
    f.take_tab(c.tabs[1]);
    f.take_palette(c.tabs[1], "red");
    f.take_all(c.tabs[1], false);
    f.applied();
    f.follow(c, outfit_of(c, w.skin("tremor-a:red")));
    CHECK(f.chosen().tab == "set2");
    CHECK(f.chosen().palette == "red");
    f.applied();
    f.follow(c, {"set1", "red", {"pads"}});
    CHECK(f.chosen().tab == "set1");
}

TEST_CASE("wardrobe: a skin of format 1 that is not worn is shown in its own palette") {
    Wardrobes w(true);
    const Tab& kit = w.costume().tabs[0];
    const Tab& lone = *tab_of(w.costume(), "skin/x-test-glow");
    CHECK(shown_palette(kit, {kit.id, "red", {}}).id == "red");
    CHECK(shown_palette(lone, {lone.id, "default", {}}).id == "x-test-glow");
}

TEST_CASE("fitting: a choice that is no longer there gives way to the game") {
    Wardrobes w;
    const Costume& c = w.costume();
    Fitting fit;
    fit.follow(c, {"set1", "default", {}});
    fit.take_all(c.tabs[0], true);
    fit.take_palette(c.tabs[0], "red");
    Costume less = c;
    SUBCASE("item") { less.tabs[0].items.pop_back(); }
    SUBCASE("palette") { less.tabs[0].palettes.pop_back(); }
    SUBCASE("set") { less.tabs[0].id = "set9"; }
    fit.follow(less, {"set1", "default", {"pads"}});
    CHECK(fit.chosen().worn == Ids{"pads"});
    CHECK(fit.chosen().palette == "default");
}

TEST_CASE("fitting: the note names what went on or off together with the item") {
    Wardrobes w;
    const Tab& tab = w.costume().tabs[0];
    Fitting fit;
    fit.follow(w.costume(), {"set1", "default", {}});
    fit.take_item(tab, "back");
    CHECK(fit.note() == "Вместе надето: Наплечники");
    fit.take_item(tab, "pads");
    CHECK(fit.note() == "Вместе снято: Щитки");
    fit.take_item(tab, "belt");
    CHECK(fit.note().empty());
}

TEST_CASE("fitting: another set comes whole, keeps the palette and remembers what was taken off") {
    Wardrobes w;
    Costume c = w.costume();
    c.tabs.push_back({"set2", "Другой", {{"cape", "Плащ", "", {}}, {"mask", "Маска", "", {}}}, c.tabs[0].palettes, false});
    Fitting fit;
    fit.follow(c, {"set1", "red", {"pads"}});
    fit.take_tab(c.tabs[1]);
    CHECK(fit.chosen().worn == Ids{"cape", "mask"});
    CHECK(fit.chosen().palette == "red");
    CHECK(fit.worn_in(c.tabs[0]) == Ids{"pads"});
    fit.take_item(c.tabs[1], "cape");
    fit.take_tab(c.tabs[0]);
    CHECK(fit.chosen().worn == Ids{"pads"});
    CHECK(fit.worn_in(c.tabs[1]) == Ids{"mask"});
    CHECK(fit.worn_in(c.tabs[1], "default") == Ids{"cape", "mask"});
    fit.take_all(c.tabs[0], false);
    CHECK(fit.chosen().worn.empty());
    CHECK(fit.chosen().palette == "red");
}

TEST_CASE("fitting: every palette keeps its own items, and one not opened yet comes whole") {
    Wardrobes w;
    const Costume& c = w.costume();
    const Tab& tab = c.tabs[0];
    Ids all;
    for (const KitItem& i : tab.items) all.insert(i.id);
    Ids less = all;
    less.erase("belt");
    Fitting fit;
    fit.follow(c, {"set1", "red", all});
    fit.take_item(tab, "belt");
    REQUIRE(fit.chosen().worn == less);
    CHECK(fit.worn_in(tab, "default") == all);
    fit.take_palette(tab, "default");
    CHECK(fit.chosen().worn == all);
    CHECK(fit.worn_in(tab, "red") == less);
    fit.take_all(tab, false);
    fit.take_palette(tab, "red");
    CHECK(fit.chosen().worn == less);
    fit.take_palette(tab, "red");
    CHECK(fit.chosen().worn == less);
    fit.take_palette(tab, "default");
    CHECK(fit.chosen().worn.empty());
}

TEST_CASE("fitting: the palette the game has nothing worn in stays bare, the others come whole") {
    Wardrobes w;
    const Costume& c = w.costume();
    const Tab& tab = c.tabs[0];
    Fitting fit;
    fit.follow(c, {"set1", "default", {}});
    fit.take_palette(tab, "red");
    CHECK(fit.chosen().worn.size() == tab.items.size());
    fit.take_palette(tab, "default");
    CHECK(fit.chosen().worn.empty());
    CHECK(skin_of(w.skins, c, fit.chosen()) == std::string());
}

TEST_CASE("fitting: a format 1 skin always ends up in one of its own palettes") {
    Wardrobes w(true);
    const Costume& c = w.costume();
    Fitting fit;
    fit.follow(c, {"set1", "red", {"pads"}});
    fit.take_tab(c.tabs[2]);
    CHECK(skin_of(w.skins, c, fit.chosen()) == std::string("x-test-glow"));
    fit.take_tab(c.tabs[1]);
    fit.take_item(c.tabs[1], "*");
    CHECK(skin_of(w.skins, c, fit.chosen()) == std::string());
    fit.take_palette(c.tabs[1], "red");
    CHECK(skin_of(w.skins, c, fit.chosen()) == std::string("old-a-red"));
}
