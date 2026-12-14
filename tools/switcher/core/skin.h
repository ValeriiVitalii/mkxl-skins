#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

struct PackageEntry {
    std::string file;  // name in Asset/, always *.xxx without folders
    uint64_t size;
    std::string original_sha256, result_sha256, patch;
};

struct Skin {
    std::string id, title, hero_id, hero_title;
    // Previews are empty when the files are missing. preview_both is one picture of a mirror match, the main colours
    // on the left and Option on the right; it stands for the other two.
    std::filesystem::path dir, preview, preview_option, preview_both;
    std::vector<PackageEntry> packages;
};

// Folders whose names start with '_' are service folders (_originals) and are skipped silently.
std::vector<Skin> load_skins(const std::filesystem::path& skins_dir, std::vector<std::string>* problems);
