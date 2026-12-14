#include "key_filter.h"

#include "doctest/doctest.h"
#include "pad.h"

namespace {
constexpr int kEsc = 0x1B, kEnter = 0x0D, kLeft = 0x25, kUp = 0x26, kRight = 0x27, kDown = 0x28,
              kSpace = 0x20;
using Ch = KeyChannel;
using namespace pad;
}  // namespace

TEST_CASE("keys: Esc with the window open closes it and the game gets none of that press") {
    KeyFilter keys;
    CHECK(keys.key(Ch::Raw, kEsc, true, true));
    CHECK(keys.take_close());
    // The window is already hidden when the rest of the same press arrives.
    CHECK(keys.key(Ch::Message, kEsc, true, false));
    CHECK(keys.character());
    CHECK(keys.key(Ch::Raw, kEsc, false, false));
    CHECK(keys.key(Ch::Message, kEsc, false, false));
    CHECK_FALSE(keys.take_close());
}

TEST_CASE("keys: with the window closed the game gets every key as usual") {
    KeyFilter keys;
    for (int vk : {kEsc, int('W'), kEnter}) {
        CHECK_FALSE(keys.key(Ch::Raw, vk, true, false));
        CHECK_FALSE(keys.key(Ch::Message, vk, true, false));
        CHECK_FALSE(keys.character());
        CHECK_FALSE(keys.key(Ch::Raw, vk, false, false));
        CHECK_FALSE(keys.key(Ch::Message, vk, false, false));
    }
    CHECK_FALSE(keys.take_close());
}

TEST_CASE("keys: repeats of a held Esc stay hidden until it is released, the next press goes to the game") {
    KeyFilter keys;
    CHECK(keys.key(Ch::Message, kEsc, true, true));
    CHECK(keys.take_close());
    CHECK(keys.key(Ch::Message, kEsc, true, false));
    CHECK(keys.key(Ch::Message, kEsc, true, false));
    CHECK(keys.key(Ch::Message, kEsc, false, false));
    CHECK_FALSE(keys.character());
    CHECK_FALSE(keys.key(Ch::Message, kEsc, true, false));
}

TEST_CASE("keys: when the focus is lost the release will not come, the next press goes to the game") {
    KeyFilter keys;
    CHECK(keys.key(Ch::Raw, kEsc, true, true));
    CHECK(keys.key(Ch::Message, kEsc, true, false));
    keys.focus_lost();
    CHECK_FALSE(keys.key(Ch::Raw, kEsc, true, false));
    CHECK_FALSE(keys.key(Ch::Message, kEsc, true, false));
}

TEST_CASE("keys: polling sees a taken key up until every channel has released it") {
    KeyFilter keys;
    CHECK_FALSE(keys.hiding(kEsc));
    keys.key(Ch::Raw, kEsc, true, true);
    CHECK(keys.hiding(kEsc));
    keys.key(Ch::Message, kEsc, true, false);
    keys.key(Ch::Raw, kEsc, false, false);
    CHECK(keys.hiding(kEsc));
    keys.key(Ch::Message, kEsc, false, false);
    CHECK_FALSE(keys.hiding(kEsc));
}

TEST_CASE("keys: W pressed in the window moves the focus there, not in the game, and keeps the window open") {
    KeyFilter keys;
    CHECK(keys.key(Ch::Raw, 'W', true, true));
    CHECK(keys.key(Ch::Message, 'W', true, true));
    CHECK(keys.character());
    CHECK_FALSE(keys.take_close());
    CHECK(keys.nav_buttons() == kDpadUp);
    CHECK(keys.hiding('W'));
    CHECK(keys.key(Ch::Raw, 'W', false, true));
    CHECK(keys.key(Ch::Message, 'W', false, true));
    CHECK(keys.nav_buttons() == 0);
    CHECK_FALSE(keys.hiding('W'));
}

TEST_CASE("keys: WASD and the arrows are the d-pad, Enter is A, Space is X") {
    struct Case {
        int vk;
        uint16_t bit;
    };
    for (Case c : {Case{'W', kDpadUp}, Case{'A', kDpadLeft}, Case{'S', kDpadDown}, Case{'D', kDpadRight},
                   Case{kUp, kDpadUp}, Case{kLeft, kDpadLeft}, Case{kDown, kDpadDown}, Case{kRight, kDpadRight},
                   Case{kEnter, kA}, Case{kSpace, kX}}) {
        KeyFilter keys;
        CHECK(keys.key(Ch::Message, c.vk, true, true));
        CHECK(keys.nav_buttons() == c.bit);
    }
}

TEST_CASE("keys: a key held since before the window opened stays the game's until released") {
    KeyFilter keys;
    CHECK_FALSE(keys.key(Ch::Raw, 'D', true, false));
    CHECK_FALSE(keys.key(Ch::Message, 'D', true, false));
    // Auto-repeat while the window is open, then the release.
    CHECK_FALSE(keys.key(Ch::Raw, 'D', true, true));
    CHECK_FALSE(keys.key(Ch::Message, 'D', true, true));
    CHECK(keys.nav_buttons() == 0);
    CHECK_FALSE(keys.hiding('D'));
    CHECK_FALSE(keys.key(Ch::Raw, 'D', false, true));
    CHECK_FALSE(keys.key(Ch::Message, 'D', false, true));
}

TEST_CASE("keys: other keys reach the game while the window is open") {
    KeyFilter keys;
    CHECK_FALSE(keys.key(Ch::Raw, 'Q', true, true));
    CHECK_FALSE(keys.key(Ch::Message, 'Q', true, true));
    CHECK_FALSE(keys.character());
    CHECK_FALSE(keys.hiding('Q'));
    CHECK(keys.nav_buttons() == 0);
}

TEST_CASE("keys: the character of a hidden press is hidden whatever the keyboard layout, others are not") {
    KeyFilter keys;
    keys.key(Ch::Message, 'W', true, true);
    CHECK(keys.character());
    keys.key(Ch::Message, 'Q', true, true);
    CHECK_FALSE(keys.character());
}

TEST_CASE("keys: one Esc press closes the window once, though both channels see it before the window hides") {
    KeyFilter keys;
    CHECK(keys.key(Ch::Raw, kEsc, true, true));
    CHECK(keys.take_close());
    CHECK(keys.key(Ch::Message, kEsc, true, true));
    CHECK_FALSE(keys.take_close());
}
