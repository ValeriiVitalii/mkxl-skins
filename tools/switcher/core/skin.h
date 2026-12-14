#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

struct PackageEntry {
    std::string file;  // name in Asset/, always *.xxx without folders
    uint64_t size;
    std::string original_sha256, result_sha256, patch;
    // A kit keeps its patches in one file, behind the pool of blocks they share. With length 0 the patch is the
    // whole file and needs no pool.
    uint64_t patch_offset = 0, patch_length = 0, pool_length = 0;
};

// Files the game can be given for one hero: a folder of format 1, or one combination of items and palette of a kit.
struct Skin {
    std::string id, title, hero_id, hero_title;
    std::string costume, costume_title;  // the costume is never empty, except in a format 1 skin without a model
    std::string set, set_title;          // empty when nothing of a set is worn
    std::string palette, palette_title;  // "default" for the costume's own colours
    std::string kit;                     // id of the kit, empty for format 1
    std::vector<std::string> items;      // of the kit's set
    // Previews are empty when the files are missing. preview_both is one picture of a mirror match, the main colours
    // on the left and Option on the right; it stands for the other two.
    std::filesystem::path dir, preview, preview_option, preview_both;
    std::vector<PackageEntry> packages;
};

extern const char* const kDefaultPalette;

struct Kit;

// Folders whose names start with '_' are service folders (_originals) and are skipped silently. A kit's folder gives
// one skin for every combination, and the kit itself to kits.
std::vector<Skin> load_skins(const std::filesystem::path& skins_dir, std::vector<std::string>* problems,
                             std::vector<Kit>* kits = nullptr);
