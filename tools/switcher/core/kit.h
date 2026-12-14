#pragma once

#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "skin.h"

// A costume's sets of items and its palettes, any of them together (skin.json of format 2, see tools/skin_kit.py).
struct KitItem {
    std::string id, title, note;
    std::vector<std::string> needs;  // ids of the items this one hangs on
};

struct KitSet {
    std::string id, title;
    std::vector<KitItem> items;
};

struct KitPalette {
    std::string id, title;
    std::array<uint32_t, 3> colors{};  // 0xRRGGBB; all zero when the skin does not say
};

// A picture cut out of the canvas and its top left corner there, in pixels. The file is empty when there is no such
// picture.
struct Layer {
    std::filesystem::path file;
    float x = 0, y = 0;
};

enum Side { kFront, kBack };

struct ItemArt {
    std::filesystem::path icon;
    Layer sides[2];
};

struct Kit {
    std::string id, hero_id, hero_title, costume, costume_title;
    std::vector<KitPalette> palettes;
    std::vector<KitSet> sets;
    float canvas_w = 0, canvas_h = 0;
    std::map<std::string, std::array<Layer, 2>> dolls;                       // palette -> the fighter with no items
    std::map<std::string, std::map<std::string, std::map<std::string, ItemArt>>> art;  // palette, set, item

    const ItemArt* art_of(const std::string& palette, const std::string& set, const std::string& item) const;
};

// Returns an empty string and fills kit and skins, or says what is wrong with the folder.
std::string read_kit(const std::filesystem::path& dir, const nlohmann::json& j, Kit& kit, std::vector<Skin>& skins);

// Names from skin.json end up in paths under Asset/ and the skin folder, so only plain file names pass.
bool plain_name(const std::string& name);
bool package_name(const std::string& name);
bool is_sha256(const nlohmann::json& v);
