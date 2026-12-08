#pragma once

#include <cstdint>
#include <vector>

// The XINPUT_GAMEPAD fields, without Windows headers, so the logic is tested on the Mac.
struct PadFrame {
    uint16_t buttons = 0;
    uint8_t left_trigger = 0, right_trigger = 0;
    int16_t lx = 0, ly = 0, rx = 0, ry = 0;
};

namespace pad {
constexpr uint16_t kDpadUp = 0x0001, kDpadDown = 0x0002, kDpadLeft = 0x0004, kDpadRight = 0x0008;
constexpr uint16_t kStart = 0x0010, kBack = 0x0020, kL3 = 0x0040, kR3 = 0x0080, kL1 = 0x0100, kR1 = 0x0200;
constexpr uint16_t kA = 0x1000, kB = 0x2000, kX = 0x4000, kY = 0x8000;
constexpr int kLeftDeadZone = 7849, kRightDeadZone = 8689, kTriggerThreshold = 30;  // XInput's own values
constexpr int kNavStickThreshold = 16384;
}  // namespace pad

// A PlayStation pad as DirectInput reports it with axes set to -32768..32767: buttons 0..13 are
// Square, Cross, Circle, Triangle, L1, R1, L2, R2, Share, Options, L3, R3, PS, touchpad; X/Y left stick,
// Z/Rz right stick, Rx/Ry triggers; the hat in hundredths of a degree, 0xFFFFFFFF when centred.
struct DInputJoy {
    int32_t x = 0, y = 0, z = 0, rx = -32768, ry = -32768, rz = 0;
    uint32_t pov = 0xFFFFFFFF;
    uint8_t buttons[32] = {};
};
PadFrame pad_from_sony_dinput(const DInputJoy& j);

PadFrame merge_pads(const std::vector<PadFrame>& connected);
bool pad_neutral(const PadFrame& pad);

// ImGui moves the focus only with the d-pad; the left stick pushed past half way acts as the d-pad along its
// stronger axis.
PadFrame pad_for_nav(const PadFrame& pad);

// Both sticks pressed together toggle the window, B closes it. While the window is open, and after it closes
// until everything is released, the game gets an idle gamepad: the press that closed the window must not
// reach the game's menu.
class PadToggle {
public:
    struct Result {
        bool visible;
        bool block_game;
    };
    Result update(const PadFrame& pad, bool visible);

private:
    uint16_t prev_buttons_ = 0;
    bool hold_ = false;
};
