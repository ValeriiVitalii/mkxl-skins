#include "device_probe.h"

void DeviceProbe::device_changed(uint64_t now_ms) {
    if (!pending_) {
        pending_ = true;
        first_ = now_ms;
    }
    last_ = now_ms;
}

bool DeviceProbe::due(uint64_t now_ms) {
    if (!started_) {
        started_ = true;
        pending_ = false;
        return true;
    }
    if (!pending_) return false;
    // The window procedure stamps changes on another thread, so a change may look newer than this frame.
    uint64_t since_last = now_ms > last_ ? now_ms - last_ : 0;
    uint64_t since_first = now_ms > first_ ? now_ms - first_ : 0;
    if (since_last < kSettleMs && since_first < kMaxWaitMs) return false;
    pending_ = false;
    return true;
}
