#pragma once

#include <cstdint>

// When to look at empty gamepad slots. XInputGetState on an empty slot is slow, and the game itself checks them
// only at start, so the switcher checks at start and after device changes, never on a timer: in a match, with
// nothing plugged in or out, it makes no such calls.
class DeviceProbe {
public:
    static constexpr uint64_t kSettleMs = 1500;  // one plugged device changes several devnodes in a row
    static constexpr uint64_t kMaxWaitMs = 5000;  // a device that keeps changing must not hold the probe off

    void device_changed(uint64_t now_ms);
    // True on the first call and once after each burst of device changes settles.
    bool due(uint64_t now_ms);

private:
    bool started_ = false, pending_ = false;
    uint64_t first_ = 0, last_ = 0;
};
