#pragma once

#include <windows.h>

#include <filesystem>

struct GamePaths {
    std::filesystem::path root, asset, skins, originals;
};

GamePaths game_paths(HMODULE self);
