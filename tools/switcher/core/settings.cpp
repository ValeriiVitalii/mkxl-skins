#include "settings.h"

#include <fstream>

#include "nlohmann/json.hpp"

Settings load_settings(const std::filesystem::path& file) {
    Settings s{0x76};
    std::ifstream in(file, std::ios::binary);
    if (!in) return s;
    nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (!j.is_object() || !j.contains("hotkey") || !j["hotkey"].is_string()) return s;
    std::string key = j["hotkey"];
    if (key.size() < 2 || (key[0] != 'F' && key[0] != 'f')) return s;
    int n = 0;
    for (size_t i = 1; i < key.size(); ++i) {
        if (key[i] < '0' || key[i] > '9' || n > 12) return s;
        n = n * 10 + (key[i] - '0');
    }
    if (n >= 1 && n <= 12) s.hotkey_vk = 0x70 + n - 1;
    return s;
}
