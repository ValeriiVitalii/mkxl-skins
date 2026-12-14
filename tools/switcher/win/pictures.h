#pragma once

#include <filesystem>
#include <map>
#include <string>

#include "catalog.h"
#include "textures.h"

// The pictures of the skins and kits: files are read and prepared on the worker thread, textures are made and looked
// up on the render thread.
namespace pictures {

// What a picture is prepared for; the file alone is the picture at full size.
extern const char* const kThumb;    // a skin's shot or an item's icon on a card
extern const char* const kGray;     // the same without colour, for an item that is taken off
extern const char* const kOutline;  // a white outline of an item's layer, kOutlinePad pixels larger on every side
extern const char* const kSmall;    // a kit's layer seen from the front, small_factor() times smaller
extern const char* const kPortrait; // head and shoulders of a kit's fighter, cut out of its front layer
constexpr int kOutlinePad = 5;

// How many times smaller than its files the kit's fighter is prepared for a palette's card: a power of two, so that
// the layers still fit together.
int small_factor(const Kit& kit, float scale);

// Files unchanged since the last call at the same scale are left out.
std::map<std::string, Image> read(const Catalog& catalog, float scale);

void keep(const std::map<std::string, Image>& prepared);
const Texture* find(const std::filesystem::path& file, const char* variant = "");
// Light behind the fighter.
const Texture* backdrop();

}  // namespace pictures
