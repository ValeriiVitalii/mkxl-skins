#pragma once

#include <map>
#include <string>
#include <vector>

#include "kit.h"
#include "skin.h"
#include "state.h"
#include "wardrobe.h"

// What one reading of the Skins folder found. Costumes point into kits, so it is neither copied nor moved.
struct Catalog {
    std::vector<Skin> skins;
    std::vector<Kit> kits;
    std::vector<wardrobe::Costume> costumes;

    Catalog() = default;
    Catalog(const Catalog&) = delete;
    Catalog& operator=(const Catalog&) = delete;
};

using HeroStates = std::map<std::string, HeroState>;  // by hero id
