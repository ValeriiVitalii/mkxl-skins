#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "kit.h"
#include "skin.h"

// What the window offers for one costume and what is chosen there. Nothing here touches the game: the choice turns
// into a skin id for apply_choice().
namespace wardrobe {

// A set of items. Skins of format 1 cannot be taken apart, so their set has one item, the whole of it.
struct Tab {
    std::string id, title;
    std::vector<KitItem> items;
    std::vector<KitPalette> palettes;
    bool whole = false;
};

// The kit's sets come first, then the format 1 skins of the same costume. kit is null without a kit.
struct Costume {
    std::string hero_id, hero_title, id, title;
    const Kit* kit = nullptr;
    std::vector<Tab> tabs;
};

// Pointers lead into kits; load_skins() gives one kit per costume at most. Every costume has a tab.
std::vector<Costume> costumes_of(const std::vector<Skin>& skins, const std::vector<Kit>& kits);

// With nothing worn the tab does not matter: only the palette is left.
struct Outfit {
    std::string tab, palette;
    std::set<std::string> worn;
};

// What is in the game; skin is null for the costume as the game ships it.
Outfit outfit_of(const Costume& costume, const Skin* skin);

// The skin that gives this outfit: "" for the costume as the game ships it, nothing when no such skin is there.
std::optional<std::string> skin_of(const std::vector<Skin>& skins, const Costume& costume, const Outfit& outfit);

const Tab* tab_of(const Costume& costume, const std::string& id);
const KitPalette* palette_of(const Tab& tab, const std::string& id);
// The palette the tab is drawn in: the chosen one, or the first when the tab has no such palette. A format 1 skin that
// is not worn is drawn too, while the choice still says «default».
const KitPalette& shown_palette(const Tab& tab, const Outfit& chosen);

// Takes the item on or off together with the items it hangs on or that hang on it; returns those others.
std::vector<const KitItem*> toggle(const Tab& tab, std::set<std::string>& worn, const std::string& item);

// The item differs from what is in the game. With another set in the game there is nothing to compare with.
bool item_changed(const Outfit& chosen, const Outfit& game, const std::string& item);

// How the choice differs from the game, for the line next to the button.
std::string changes_text(const Tab& tab, const Outfit& chosen, const Outfit& game);

// The choice made in the window for one costume. It follows the game until the first click and again once applied.
// What is worn is kept apart for every palette of every set: an item taken off in one palette is still on in the
// others.
class Fitting {
public:
    // Every frame: the game may change under the window, and so may the folders of the skins.
    void follow(const Costume& costume, const Outfit& game);
    void applied() { touched_ = false; }

    void take_tab(const Tab& tab);
    void take_item(const Tab& tab, const std::string& item);
    void take_all(const Tab& tab, bool on);
    void take_palette(const Tab& tab, const std::string& palette);

    const Outfit& chosen() const { return chosen_; }
    // What the last click took on or off besides its own item, empty when nothing.
    const std::string& note() const { return note_; }
    // What the palette of the set is worn with: whole the first time it is opened, later as it was left.
    std::set<std::string> worn_in(const Tab& tab, const std::string& palette) const;
    // In the palette the set would open in: the chosen one, or its first when it has no such palette.
    std::set<std::string> worn_in(const Tab& tab) const;

private:
    void taken(const Tab& tab);

    Outfit chosen_;
    void leave() { worn_[{chosen_.tab, chosen_.palette}] = chosen_.worn; }

    std::map<std::pair<std::string, std::string>, std::set<std::string>> worn_;  // by tab and palette
    std::string note_;
    bool touched_ = false;
};

}  // namespace wardrobe
