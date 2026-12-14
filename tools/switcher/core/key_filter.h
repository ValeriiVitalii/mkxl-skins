#pragma once

#include <array>
#include <cstdint>
#include <map>

enum class KeyChannel { Raw, Message };

// Keys the switcher window takes from the game while it is open: Esc closes it, WASD and the arrows move the focus
// like the d-pad, Enter chooses like A, Space applies like X. A key reaches the game twice per press: as raw input and as key messages
// followed by a character message. A press the window takes must reach the game on neither, or the game acts on it
// too (pause in a fight, back or a step in a menu), even after Esc has hidden the window: every channel keeps hiding
// it until its own release. A key already held when the window opened stays the game's until released, so the game
// never misses a release and nothing gets stuck.
class KeyFilter {
public:
    // vk: Windows virtual key code. Returns true when the game must not get this event.
    bool key(KeyChannel channel, int vk, bool down, bool window_open);
    // A character message, translated from the last key-down on the message channel.
    bool character() const;
    // A polled key state (GetAsyncKeyState) must read as up while any channel hides the key.
    bool hiding(int vk) const;
    // Keys pressed in the window and not released yet, as d-pad, A and X bits of PadFrame.
    uint16_t nav_buttons() const;
    // No release comes after the focus is lost.
    void focus_lost();
    // True once after a press that closes the window.
    bool take_close();

private:
    enum State : uint8_t { Up, Passed, Hidden };
    std::map<int, std::array<State, 2>> state_;
    bool last_down_hidden_ = false;
    bool close_ = false;
};
