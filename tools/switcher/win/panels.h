#pragma once

#include <map>
#include <string>

#include "catalog.h"
#include "hints.h"
#include "imgui.h"
#include "overlay.h"

// The three columns of the window: costumes, the wardrobe of the selected costume, the fighter in what is chosen.
namespace panels {

// Widths at scale 1; the fighter takes the rest.
constexpr float kCostumesWidth = 186, kWardrobeWidth = 430;
// The largest size at scale 1 a picture is drawn at on an item's card, a skin's shot next to the cards, and the box
// the kit's canvas is fitted into on a palette's card.
constexpr ImVec2 kCardPicture(126, 126), kShot(330, 215), kPaletteFighter(126, 150);
// The side of a hero's portrait next to the name.
constexpr float kPortrait = 26;

// Sizes in whole pixels: an edge that falls between two pixels is drawn as a soft line.
float u(float units);
// Follows ImGui::BeginDisabled().
ImU32 col(ImU32 color);

// Lives until the window closes.
struct Session {
    std::string costume;  // key() of the line chosen on the left
    std::map<std::string, wardrobe::Fitting> fittings;  // by key()
    Side side = kFront;
    std::string pointed;  // the item under the mouse or the gamepad's focus
};

std::string key(const wardrobe::Costume& costume);

// The selected costume in this frame.
struct Dressing {
    const Catalog& catalog;
    const wardrobe::Costume& costume;
    wardrobe::Fitting& fitting;
    wardrobe::Outfit game;
    std::string game_skin;  // empty for the costume as the game ships it
    bool modified;          // the game's files match no skin, so nothing is marked as being in the game
    bool locked;            // a job is running
};
Dressing dressing(const Catalog& catalog, const HeroStates& heroes, const wardrobe::Costume& costume, Session& session, bool locked);

void draw_costumes(const Catalog& catalog, const HeroStates& heroes, Session& session);
void draw_wardrobe(Dressing& d, Session& session);
// True when the choice is to be put into the game, be it the button here or its key on the gamepad.
bool draw_fighter(Dressing& d, Session& session);

// What the footer's hints depend on, as the columns drawn since the last call left it.
struct Controls {
    hints::Under under = hints::Under::None;  // where the gamepad's focus is
    bool ready = false;                       // the apply button can be pressed
};
Controls take_controls();

}  // namespace panels
