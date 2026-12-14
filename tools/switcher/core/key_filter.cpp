#include "key_filter.h"

#include "pad.h"

namespace {

constexpr int kEsc = 0x1B;

// The pad bit a taken key stands for; 0 for Esc, which only closes, and for keys the window does not take.
uint16_t nav_bit(int vk) {
    switch (vk) {
    case 'W': case 0x26: return pad::kDpadUp;
    case 'S': case 0x28: return pad::kDpadDown;
    case 'A': case 0x25: return pad::kDpadLeft;
    case 'D': case 0x27: return pad::kDpadRight;
    case 0x0D: return pad::kA;
    case 0x20: return pad::kX;
    default: return 0;
    }
}

bool taken(int vk) { return vk == kEsc || nav_bit(vk) != 0; }

}  // namespace

bool KeyFilter::key(KeyChannel channel, int vk, bool down, bool window_open) {
    bool message = channel == KeyChannel::Message;
    if (!taken(vk)) {
        if (message && down) last_down_hidden_ = false;
        return false;
    }
    int c = static_cast<int>(channel);
    std::array<State, 2>& s = state_[vk];
    bool hide = s[c] == Hidden;
    if (!down) {
        s[c] = Up;
        if (message) last_down_hidden_ = false;
        return hide;
    }
    if (s[c] == Up) {
        // The other channel may have seen this press first, while the window was still open; then it also closed it.
        bool seen = s[1 - c] == Hidden;
        hide = window_open || seen;
        s[c] = hide ? Hidden : Passed;
        if (window_open && !seen && vk == kEsc) close_ = true;
    }
    if (message) last_down_hidden_ = hide;
    return hide;
}

bool KeyFilter::character() const { return last_down_hidden_; }

bool KeyFilter::hiding(int vk) const {
    auto it = state_.find(vk);
    return it != state_.end() && (it->second[0] == Hidden || it->second[1] == Hidden);
}

uint16_t KeyFilter::nav_buttons() const {
    uint16_t bits = 0;
    for (const auto& [vk, s] : state_)
        if (s[static_cast<int>(KeyChannel::Message)] == Hidden) bits |= nav_bit(vk);
    return bits;
}

void KeyFilter::focus_lost() {
    state_.clear();
    last_down_hidden_ = false;
}

bool KeyFilter::take_close() {
    bool c = close_;
    close_ = false;
    return c;
}
