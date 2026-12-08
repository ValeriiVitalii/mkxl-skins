#pragma once

#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "hash_cache.h"
#include "skin.h"

enum class HeroStateKind { Default, Skin, Modified };

struct HeroState {
    HeroStateKind kind;
    std::string skin_id;
};

// A hero's packages are the union of the packages of all its skins.
std::set<std::string> hero_packages(const std::vector<Skin>& skins, const std::string& hero_id);

HeroState detect_state(const std::vector<Skin>& skins, const std::string& hero_id,
                       const std::filesystem::path& asset_dir, HashCache& cache);
