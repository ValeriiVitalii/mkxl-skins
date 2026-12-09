#pragma once

#include <windows.h>

#include <cstdint>

// The keys the switcher window takes from the game while it is open (see KeyFilter). The game reads the keyboard
// through its USER32 imports of GetRawInputData (raw input), GetAsyncKeyState and GetKeyState, and also gets key
// messages: the imports are pointed here, the messages come from the window procedure.
void install_key_hooks();

// True when the game's window procedure must not get this message.
bool keys_hide_message(UINT msg, WPARAM wparam);

// True once after Esc asked to close the window.
bool keys_take_close();

// WASD, arrows and Enter pressed in the window, as d-pad and A bits of PadFrame.
uint16_t keys_nav_buttons();
