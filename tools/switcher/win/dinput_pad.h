#pragma once

#include <windows.h>

#include <vector>

#include "pad.h"

// Under PixelPort a DualShock reaches the game through DirectInput, not XInput. The window reads PlayStation
// pads (Sony VID 054C) with its own DirectInput device, and hooks GetDeviceState/GetDeviceData of the game's
// gamepad devices so that the game sees the pad at rest while the window is open.
void install_dinput_hooks();

// Looks for a PlayStation pad on a background thread, at once and again after each dinput_devices_changed.
// hwnd is the game window. Call once.
void start_dinput_search(HWND hwnd);

// On WM_DEVICECHANGE: a pad may have been plugged in.
void dinput_devices_changed();

// PlayStation pads, read with the window's own device. Render thread only.
std::vector<PadFrame> read_dinput_pads();

// pad_neutral tells the hooks when the game's own reading is a good "at rest" picture to replay later.
void set_dinput_blocked(bool blocked, bool pad_neutral);

// Which DirectInput devices the game reads and how, into the log.
void dinput_log_stats(const char* why);
