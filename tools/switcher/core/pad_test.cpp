#include "pad.h"

#include "doctest/doctest.h"

static PadFrame buttons(uint16_t b) {
    PadFrame f;
    f.buttons = b;
    return f;
}

TEST_CASE("pad: both sticks toggle the window once per press") {
    PadToggle t;
    bool visible = false;
    visible = t.update(buttons(pad::kL3), visible).visible;
    CHECK_FALSE(visible);
    visible = t.update(buttons(pad::kL3 | pad::kR3), visible).visible;
    CHECK(visible);
    visible = t.update(buttons(pad::kL3 | pad::kR3), visible).visible;
    CHECK(visible);
    visible = t.update(buttons(0), visible).visible;
    CHECK(visible);
    visible = t.update(buttons(pad::kR3), visible).visible;
    visible = t.update(buttons(pad::kL3 | pad::kR3), visible).visible;
    CHECK_FALSE(visible);
}

TEST_CASE("pad: B closes an open window and does not open a closed one") {
    PadToggle t;
    CHECK_FALSE(t.update(buttons(pad::kB), false).visible);
    CHECK_FALSE(t.update(buttons(0), false).visible);
    CHECK(t.update(buttons(pad::kL3 | pad::kR3), false).visible);
    CHECK(t.update(buttons(0), true).visible);
    CHECK_FALSE(t.update(buttons(pad::kB), true).visible);
}

TEST_CASE("pad: B held from before does not close the window again") {
    PadToggle t;
    t.update(buttons(pad::kB), false);
    CHECK(t.update(buttons(pad::kB | pad::kL3 | pad::kR3), false).visible);
    CHECK(t.update(buttons(pad::kB), true).visible);
}

TEST_CASE("pad: the game stays blocked after closing until everything is released") {
    PadToggle t;
    PadToggle::Result r = t.update(buttons(pad::kL3 | pad::kR3), false);
    CHECK(r.block_game);
    r = t.update(buttons(0), true);
    CHECK(r.block_game);
    r = t.update(buttons(pad::kB), true);
    CHECK_FALSE(r.visible);
    CHECK(r.block_game);
    r = t.update(buttons(pad::kB), false);
    CHECK(r.block_game);

    PadFrame stick;
    stick.lx = 20000;
    r = t.update(stick, false);
    CHECK(r.block_game);
    PadFrame trigger;
    trigger.right_trigger = 200;
    r = t.update(trigger, false);
    CHECK(r.block_game);

    PadFrame drift;
    drift.lx = 3000;
    drift.ry = -5000;
    drift.left_trigger = 10;
    r = t.update(drift, false);
    CHECK_FALSE(r.block_game);
    r = t.update(buttons(pad::kA), false);
    CHECK_FALSE(r.block_game);
}

TEST_CASE("pad: closing with F7 also waits for the release") {
    PadToggle t;
    t.update(buttons(pad::kL3 | pad::kR3), false);
    PadToggle::Result r = t.update(buttons(pad::kDpadDown), false);
    CHECK(r.block_game);
    r = t.update(buttons(0), false);
    CHECK_FALSE(r.block_game);
}

TEST_CASE("pad: never-opened window never blocks the game") {
    PadToggle t;
    CHECK_FALSE(t.update(buttons(pad::kA | pad::kB), false).block_game);
}

TEST_CASE("pad: several gamepads merge") {
    PadFrame a, b;
    a.buttons = pad::kA;
    a.left_trigger = 100;
    a.lx = 1000;
    b.buttons = pad::kDpadUp;
    b.left_trigger = 20;
    b.right_trigger = 50;
    b.lx = -30000;
    b.ly = 100;
    PadFrame m = merge_pads({a, b});
    CHECK(m.buttons == (pad::kA | pad::kDpadUp));
    CHECK(m.left_trigger == 100);
    CHECK(m.right_trigger == 50);
    CHECK(m.lx == -30000);
    CHECK(m.ly == 100);
    CHECK(merge_pads({}).buttons == 0);
}

static DInputJoy sony(std::initializer_list<int> pressed) {
    DInputJoy j;
    for (int b : pressed) j.buttons[b] = 0x80;
    return j;
}

TEST_CASE("pad: PlayStation buttons through DirectInput") {
    CHECK(pad_from_sony_dinput(sony({})).buttons == 0);
    CHECK(pad_from_sony_dinput(sony({1})).buttons == pad::kA);
    CHECK(pad_from_sony_dinput(sony({2})).buttons == pad::kB);
    CHECK(pad_from_sony_dinput(sony({0})).buttons == pad::kX);
    CHECK(pad_from_sony_dinput(sony({3})).buttons == pad::kY);
    CHECK(pad_from_sony_dinput(sony({4, 5})).buttons == (pad::kL1 | pad::kR1));
    CHECK(pad_from_sony_dinput(sony({8})).buttons == pad::kBack);
    CHECK(pad_from_sony_dinput(sony({9})).buttons == pad::kStart);
    CHECK(pad_from_sony_dinput(sony({10, 11})).buttons == (pad::kL3 | pad::kR3));
    CHECK(pad_from_sony_dinput(sony({6, 7, 12, 13})).buttons == 0);
}

TEST_CASE("pad: PlayStation hat becomes the d-pad") {
    auto hat = [](uint32_t pov) {
        DInputJoy j;
        j.pov = pov;
        return pad_from_sony_dinput(j).buttons;
    };
    CHECK(hat(0xFFFFFFFF) == 0);
    CHECK(hat(0) == pad::kDpadUp);
    CHECK(hat(9000) == pad::kDpadRight);
    CHECK(hat(18000) == pad::kDpadDown);
    CHECK(hat(27000) == pad::kDpadLeft);
    CHECK(hat(4500) == (pad::kDpadUp | pad::kDpadRight));
    CHECK(hat(31500) == (pad::kDpadUp | pad::kDpadLeft));
    CHECK(hat(0x0000FFFF) == 0);
}

TEST_CASE("pad: PlayStation sticks and triggers") {
    DInputJoy j;
    j.x = 20000;
    j.y = -32768;
    j.z = -100;
    j.rz = 32767;
    j.rx = 32767;
    j.ry = -32768;
    PadFrame p = pad_from_sony_dinput(j);
    CHECK(p.lx == 20000);
    CHECK(p.ly == 32767);
    CHECK(p.rx == -100);
    CHECK(p.ry == -32767);
    CHECK(p.left_trigger == 255);
    CHECK(p.right_trigger == 0);
    CHECK(pad_neutral(pad_from_sony_dinput(DInputJoy())));
}

TEST_CASE("pad: left stick moves the window focus like the d-pad") {
    auto nav = [](int16_t lx, int16_t ly) {
        PadFrame p;
        p.lx = lx;
        p.ly = ly;
        return pad_for_nav(p).buttons;
    };
    CHECK(nav(0, 0) == 0);
    CHECK(nav(10000, -10000) == 0);  // a light touch past the dead zone is not a move yet
    CHECK(nav(30000, 0) == pad::kDpadRight);
    CHECK(nav(-30000, 0) == pad::kDpadLeft);
    CHECK(nav(0, 30000) == pad::kDpadUp);
    CHECK(nav(0, -30000) == pad::kDpadDown);
    CHECK(nav(30000, -20000) == pad::kDpadRight);  // only the stronger axis, no diagonal double step
    CHECK(nav(-18000, -26000) == pad::kDpadDown);
    PadFrame held;
    held.buttons = pad::kA | pad::kDpadUp;
    held.lx = 30000;
    held.rx = 30000;
    PadFrame out = pad_for_nav(held);
    CHECK(out.buttons == (pad::kA | pad::kDpadUp | pad::kDpadRight));
    CHECK(out.lx == 30000);
    CHECK(out.rx == 30000);
}
