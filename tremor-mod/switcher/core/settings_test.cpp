#include "settings.h"

#include "doctest/doctest.h"
#include "testutil.h"

using namespace testutil;

TEST_CASE("settings: hotkey F1..F12, otherwise F7") {
    TempDir dir;
    auto file = dir.path() / "settings.json";
    CHECK(load_settings(file).hotkey_vk == 0x76);
    write_text(file, "{\"hotkey\": \"F9\"}");
    CHECK(load_settings(file).hotkey_vk == 0x78);
    write_text(file, "{\"hotkey\": \"F1\"}");
    CHECK(load_settings(file).hotkey_vk == 0x70);
    write_text(file, "{\"hotkey\": \"F12\"}");
    CHECK(load_settings(file).hotkey_vk == 0x7B);
    write_text(file, "{\"hotkey\": \"Esc\"}");
    CHECK(load_settings(file).hotkey_vk == 0x76);
    write_text(file, "{\"hotkey\": \"F13\"}");
    CHECK(load_settings(file).hotkey_vk == 0x76);
    write_text(file, "{\"hotkey\": 5}");
    CHECK(load_settings(file).hotkey_vk == 0x76);
    write_text(file, "{broken");
    CHECK(load_settings(file).hotkey_vk == 0x76);
}
