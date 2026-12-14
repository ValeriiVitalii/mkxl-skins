#pragma once

#include <vector>

#include "pad.h"

// The game reads gamepads through its import of XINPUT9_1_0.dll!XInputGetState. Steam Input hooks that function
// to serve a PlayStation pad as a virtual Xbox one, so the window hooks the game's own import entry instead:
// it then sees exactly what the game sees and can hand the game an idle gamepad while it is open.
bool install_xinput_hook();

// Connected gamepads as the game would read them now. Render thread only.
std::vector<PadFrame> read_pads();

void set_game_pad_blocked(bool blocked);

// Logs once what is known about the gamepad path: the import entry, Steam Input, DirectInput devices.
void log_gamepad_diagnostics();
