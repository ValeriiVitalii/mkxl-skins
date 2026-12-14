#include "wardrobe.h"

#include <algorithm>
#include <map>

namespace wardrobe {

namespace {

const char* const kWhole = "*";

std::string items_text(size_t n) {
    size_t d = n % 10, h = n % 100;
    const char* word = d == 1 && h != 11 ? "предмет" : d >= 2 && d <= 4 && (h < 12 || h > 14) ? "предмета" : "предметов";
    return std::to_string(n) + "\u00a0" + word;  // the line wraps, the number stays with its word
}

template <typename T>
const T* by_id(const std::vector<T>& list, const std::string& id) {
    auto it = std::find_if(list.begin(), list.end(), [&](const T& x) { return x.id == id; });
    return it == list.end() ? nullptr : &*it;
}

// A format 1 skin outside any set stands alone in its tab. The prefix keeps it apart from the kit's set of the same
// id: an old folder of that set may still lie next to the kit.
std::string tab_id(const Skin& s) {
    if (!s.kit.empty()) return s.set;
    return s.set.empty() ? "skin/" + s.id : "set/" + s.set;
}

std::set<std::string> all_of(const Tab& tab) {
    std::set<std::string> out;
    for (const KitItem& i : tab.items) out.insert(i.id);
    return out;
}

}  // namespace

std::vector<Costume> costumes_of(const std::vector<Skin>& skins, const std::vector<Kit>& kits) {
    std::vector<Costume> out;
    auto place = [&](const std::string& hero_id, const std::string& hero_title, const std::string& id,
                     const std::string& title) -> Costume& {
        for (Costume& c : out)
            if (c.hero_id == hero_id && c.id == id) return c;
        out.push_back({hero_id, hero_title, id, title, nullptr, {}});
        return out.back();
    };
    for (const Kit& k : kits) {
        Costume& c = place(k.hero_id, k.hero_title, k.costume, k.costume_title);
        c.kit = &k;
        for (const KitSet& s : k.sets) c.tabs.push_back({s.id, s.title, s.items, k.palettes, false});
    }
    for (const Skin& s : skins) {
        if (!s.kit.empty()) continue;
        Costume& c = place(s.hero_id, s.hero_title, s.costume, s.costume_title);
        std::string id = tab_id(s), title = s.set.empty() ? s.title : s.set_title;
        auto tab = std::find_if(c.tabs.begin(), c.tabs.end(), [&](const Tab& t) { return t.id == id; });
        if (tab == c.tabs.end()) {
            c.tabs.push_back({id, title, {{kWhole, title, "Снимается только целиком", {}}}, {}, true});
            tab = std::prev(c.tabs.end());
        }
        KitPalette palette{s.palette, s.palette_title, {}};
        // The costume's own colours come first, the rest in the order of the folders.
        tab->palettes.insert(s.palette == kDefaultPalette ? tab->palettes.begin() : tab->palettes.end(), palette);
    }
    std::stable_sort(out.begin(), out.end(), [](const Costume& a, const Costume& b) {
        return a.hero_title != b.hero_title ? a.hero_title < b.hero_title : a.id < b.id;
    });
    return out;
}

const Tab* tab_of(const Costume& costume, const std::string& id) { return by_id(costume.tabs, id); }

const KitPalette* palette_of(const Tab& tab, const std::string& id) { return by_id(tab.palettes, id); }

const KitPalette& shown_palette(const Tab& tab, const Outfit& chosen) {
    const KitPalette* p = palette_of(tab, chosen.palette);
    return p ? *p : tab.palettes.front();
}

Outfit outfit_of(const Costume& costume, const Skin* skin) {
    if (!skin) return {costume.tabs.front().id, kDefaultPalette, {}};
    if (skin->kit.empty()) return {tab_id(*skin), skin->palette, {kWhole}};
    return {skin->items.empty() ? costume.tabs.front().id : skin->set, skin->palette, {skin->items.begin(), skin->items.end()}};
}

std::optional<std::string> skin_of(const std::vector<Skin>& skins, const Costume& costume, const Outfit& outfit) {
    const Tab* tab = tab_of(costume, outfit.tab);
    if (!tab) return std::nullopt;
    if (outfit.worn.empty() && (tab->whole || outfit.palette == kDefaultPalette)) return "";
    for (const Skin& s : skins) {
        if (s.hero_id != costume.hero_id || s.costume != costume.id || s.palette != outfit.palette) continue;
        if (tab->whole ? s.kit.empty() && tab_id(s) == tab->id
                       : costume.kit && s.kit == costume.kit->id && (outfit.worn.empty() || s.set == tab->id) &&
                             std::set<std::string>(s.items.begin(), s.items.end()) == outfit.worn)
            return s.id;
    }
    return std::nullopt;
}

std::vector<const KitItem*> toggle(const Tab& tab, std::set<std::string>& worn, const std::string& item) {
    bool on = !worn.count(item);
    std::vector<std::string> queue{item};
    std::vector<const KitItem*> others;
    auto set = [&](const std::string& id) {
        bool changes = on ? worn.insert(id).second : worn.erase(id) > 0;
        if (changes && id != item) others.push_back(by_id(tab.items, id));
        return changes;
    };
    set(item);
    while (!queue.empty()) {
        std::string id = queue.back();
        queue.pop_back();
        for (const KitItem& i : tab.items) {
            const KitItem& holder = on ? *by_id(tab.items, id) : i;
            const std::string& hung = on ? i.id : id;
            bool linked = std::find(holder.needs.begin(), holder.needs.end(), hung) != holder.needs.end();
            if (linked && set(i.id)) queue.push_back(i.id);
        }
    }
    return others;
}

bool item_changed(const Outfit& chosen, const Outfit& game, const std::string& item) {
    if (!game.worn.empty() && game.tab != chosen.tab) return false;
    return chosen.worn.count(item) != game.worn.count(item);
}

std::string changes_text(const Tab& tab, const Outfit& chosen, const Outfit& game) {
    if (chosen.worn.empty() && (tab.whole || chosen.palette == kDefaultPalette)) return "Станет как в игре, без скина";
    if (tab.whole) return "Не применено";
    if (chosen.worn.empty() && !game.worn.empty()) return "Останется только расцветка";
    std::vector<std::string> parts;
    size_t n = std::count_if(tab.items.begin(), tab.items.end(), [&](const KitItem& i) { return item_changed(chosen, game, i.id); });
    if (!chosen.worn.empty() && !game.worn.empty() && chosen.tab != game.tab)
        parts.push_back("другой набор");
    else if (n > 0)
        parts.push_back(items_text(n));
    if (chosen.palette != game.palette) parts.push_back("расцветка");
    std::string out = "Не применено: ";
    for (const std::string& p : parts) out += (&p == &parts.front() ? "" : ", ") + p;
    return out;
}

void Fitting::follow(const Costume& costume, const Outfit& game) {
    const Tab* tab = tab_of(costume, chosen_.tab);
    bool valid = tab && palette_of(*tab, chosen_.palette);
    for (const std::string& i : chosen_.worn) valid = valid && by_id(tab->items, i);
    if (touched_ && valid) return;
    // With nothing worn the game does not tell one set from another: the window stays where it is.
    bool stay = tab && game.worn.empty() && (!tab->whole || game.palette == kDefaultPalette);
    std::string here = chosen_.tab;
    chosen_ = game;
    if (stay) chosen_.tab = here;
    note_.clear();
    touched_ = false;
}

void Fitting::taken(const Tab& tab) {
    if (!palette_of(tab, chosen_.palette)) chosen_.palette = tab.palettes.front().id;
    touched_ = true;
}

void Fitting::take_tab(const Tab& tab) {
    if (tab.id == chosen_.tab) return;
    leave();
    chosen_.worn = worn_in(tab);
    chosen_.tab = tab.id;
    note_.clear();
    taken(tab);
}

void Fitting::take_item(const Tab& tab, const std::string& item) {
    std::vector<const KitItem*> others = toggle(tab, chosen_.worn, item);
    note_.clear();
    for (const KitItem* i : others)
        note_ += (!note_.empty() ? ", " : chosen_.worn.count(item) ? "Вместе надето: " : "Вместе снято: ") + i->title;
    taken(tab);
}

void Fitting::take_all(const Tab& tab, bool on) {
    chosen_.worn = on ? all_of(tab) : std::set<std::string>();
    note_.clear();
    taken(tab);
}

void Fitting::take_palette(const Tab& tab, const std::string& palette) {
    if (tab.whole) {
        // A format 1 skin has no palette apart from itself.
        chosen_.worn = {kWhole};
    } else if (palette != chosen_.palette) {
        leave();
        chosen_.worn = worn_in(tab, palette);
    }
    chosen_.palette = palette;
    note_.clear();
    taken(tab);
}

std::set<std::string> Fitting::worn_in(const Tab& tab, const std::string& palette) const {
    if (tab.id == chosen_.tab && palette == chosen_.palette) return chosen_.worn;
    auto it = worn_.find({tab.id, palette});
    return it != worn_.end() ? it->second : all_of(tab);
}

std::set<std::string> Fitting::worn_in(const Tab& tab) const {
    return worn_in(tab, palette_of(tab, chosen_.palette) ? chosen_.palette : tab.palettes.front().id);
}

}  // namespace wardrobe
