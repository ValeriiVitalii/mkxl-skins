#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "fsutil.h"
#include "hash_cache.h"
#include "skin.h"

struct Paths {
    std::filesystem::path asset, skins, originals;
};

struct ApplyResult {
    bool ok;
    std::string message;  // Russian, shown in the window as is
};

using ReplaceFn = std::function<bool(const std::filesystem::path&, const std::filesystem::path&, std::string*)>;

// The original turned into what the skin puts into the game. Throws PatchError when the skin's folder is damaged.
std::vector<uint8_t> make_result(const Skin& skin, const PackageEntry& entry, const std::vector<uint8_t>& original);

// skin_id "" means the game's own look.
ApplyResult apply_choice(const std::vector<Skin>& skins, const std::string& hero_id, const std::string& skin_id,
                         const Paths& paths, HashCache& cache, const std::function<void(const std::string&)>& log,
                         const ReplaceFn& replace = replace_file);
