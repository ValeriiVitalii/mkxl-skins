#include "state.h"

#include "doctest/doctest.h"
#include "world.h"

using namespace testutil;

static HeroState state_of(World& w) {
    HashCache cache(w.skins / "_hash_cache.json");
    return detect_state(load_skins(w.skins, nullptr), "Tremor", w.asset, cache);
}

TEST_CASE("state: hero packages are the union over its skins") {
    World w(true);
    std::vector<Skin> skins = load_skins(w.skins, nullptr);
    CHECK(hero_packages(skins, "Tremor") == std::set<std::string>{"P1.xxx", "P2.xxx", "P3.xxx"});
    CHECK(hero_packages(skins, "Reptile") == std::set<std::string>{"P2.xxx", "Q1.xxx"});
}

TEST_CASE("state: original files are Default") {
    World w;
    CHECK(state_of(w).kind == HeroStateKind::Default);
}

TEST_CASE("state: each skin is recognised by its result files") {
    World w;
    write_bytes(w.asset / "P1.xxx", w.a1);
    write_bytes(w.asset / "P2.xxx", w.a2);
    write_bytes(w.asset / "P3.xxx", w.s3);
    HeroState a = state_of(w);
    CHECK(a.kind == HeroStateKind::Skin);
    CHECK(a.skin_id == "a");

    write_bytes(w.asset / "P1.xxx", w.b1);
    write_bytes(w.asset / "P2.xxx", w.o2);
    HeroState b = state_of(w);
    CHECK(b.kind == HeroStateKind::Skin);
    CHECK(b.skin_id == "b");
}

TEST_CASE("state: one foreign byte makes it Modified") {
    World w;
    std::vector<uint8_t> x = w.o3;
    x[777] ^= 1;
    write_bytes(w.asset / "P3.xxx", x);
    CHECK(state_of(w).kind == HeroStateKind::Modified);
}

TEST_CASE("state: half of a skin is Modified") {
    World w;
    write_bytes(w.asset / "P1.xxx", w.b1);
    CHECK(state_of(w).kind == HeroStateKind::Modified);
}

TEST_CASE("state: a missing package is Modified") {
    World w;
    std::filesystem::remove(w.asset / "P2.xxx");
    CHECK(state_of(w).kind == HeroStateKind::Modified);
}
