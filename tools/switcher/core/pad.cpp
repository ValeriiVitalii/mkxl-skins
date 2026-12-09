#include "pad.h"

#include <algorithm>
#include <cstdlib>

static long magnitude(int x, int y) { return static_cast<long>(x) * x + static_cast<long>(y) * y; }

PadFrame merge_pads(const std::vector<PadFrame>& connected) {
    PadFrame m;
    for (const PadFrame& p : connected) {
        m.buttons |= p.buttons;
        m.left_trigger = std::max(m.left_trigger, p.left_trigger);
        m.right_trigger = std::max(m.right_trigger, p.right_trigger);
        if (magnitude(p.lx, p.ly) > magnitude(m.lx, m.ly)) {
            m.lx = p.lx;
            m.ly = p.ly;
        }
        if (magnitude(p.rx, p.ry) > magnitude(m.rx, m.ry)) {
            m.rx = p.rx;
            m.ry = p.ry;
        }
    }
    return m;
}

bool pad_neutral(const PadFrame& p) {
    return p.buttons == 0 && p.left_trigger <= pad::kTriggerThreshold && p.right_trigger <= pad::kTriggerThreshold &&
           std::abs(p.lx) < pad::kLeftDeadZone && std::abs(p.ly) < pad::kLeftDeadZone &&
           std::abs(p.rx) < pad::kRightDeadZone && std::abs(p.ry) < pad::kRightDeadZone;
}

PadToggle::Result PadToggle::update(const PadFrame& p, bool visible) {
    const uint16_t combo = pad::kL3 | pad::kR3;
    uint16_t pressed = p.buttons & ~prev_buttons_;
    prev_buttons_ = p.buttons;
    bool now = visible;
    if ((p.buttons & combo) == combo && (pressed & combo))
        now = !visible;
    else if (visible && (pressed & pad::kB))
        now = false;
    if (now || visible)
        hold_ = true;
    if (!now && pad_neutral(p)) hold_ = false;
    return {now, now || hold_};
}

static int16_t flip(int32_t v) { return static_cast<int16_t>(std::min(32767, std::max(-32767, -v))); }

static uint8_t trigger(int32_t v) { return static_cast<uint8_t>(std::min(255, std::max(0, (v + 32768) / 257))); }

PadFrame pad_from_sony_dinput(const DInputJoy& j) {
    static const uint16_t kButtons[12] = {pad::kX,  pad::kA,     pad::kB,    pad::kY,     pad::kL1,  pad::kR1,
                                          0,        0,           pad::kBack, pad::kStart, pad::kL3,  pad::kR3};
    PadFrame p;
    for (int i = 0; i < 12; ++i)
        if (j.buttons[i] & 0x80) p.buttons |= kButtons[i];
    if ((j.pov & 0xFFFF) != 0xFFFF) {
        uint32_t a = j.pov % 36000;
        if (a >= 31500 || a <= 4500) p.buttons |= pad::kDpadUp;
        if (a >= 4500 && a <= 13500) p.buttons |= pad::kDpadRight;
        if (a >= 13500 && a <= 22500) p.buttons |= pad::kDpadDown;
        if (a >= 22500 && a <= 31500) p.buttons |= pad::kDpadLeft;
    }
    p.lx = static_cast<int16_t>(std::min(32767, std::max(-32768, j.x)));
    p.ly = flip(j.y);
    p.rx = static_cast<int16_t>(std::min(32767, std::max(-32768, j.z)));
    p.ry = flip(j.rz);
    p.left_trigger = trigger(j.rx);
    p.right_trigger = trigger(j.ry);
    return p;
}

PadFrame pad_for_nav(const PadFrame& p) {
    PadFrame out = p;
    int ax = std::abs(static_cast<int>(p.lx)), ay = std::abs(static_cast<int>(p.ly));
    if (std::max(ax, ay) < pad::kNavStickThreshold) return out;
    if (ax >= ay)
        out.buttons |= p.lx > 0 ? pad::kDpadRight : pad::kDpadLeft;
    else
        out.buttons |= p.ly > 0 ? pad::kDpadUp : pad::kDpadDown;
    return out;
}
