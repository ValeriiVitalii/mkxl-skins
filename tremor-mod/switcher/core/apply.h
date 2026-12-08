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

// skin_id "" means the game's own look («По умолчанию»).
ApplyResult apply_choice(const std::vector<Skin>& skins, const std::string& hero_id, const std::string& skin_id,
                         const Paths& paths, HashCache& cache, const std::function<void(const std::string&)>& log,
                         const ReplaceFn& replace = replace_file);
