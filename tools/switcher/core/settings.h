#pragma once

#include <filesystem>

struct Settings {
    int hotkey_vk;
};

// {"hotkey": "F1".."F12"}; anything else, or no file, gives F7.
Settings load_settings(const std::filesystem::path& file);
