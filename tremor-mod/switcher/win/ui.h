#pragma once

#include "paths.h"

// Reads settings.json, sets the hotkey and starts the background warm-up: stale temporary files are removed,
// hero packages are hashed into the log and the cache, so the first opening of the window is instant.
void ui_init(const GamePaths& paths);

// Called by the overlay on the render thread, only while the window is open.
void ui_draw();
