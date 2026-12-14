#define IMGUI_DEFINE_MATH_OPERATORS
#include "ui.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include "apply.h"
#include "file_stamps.h"
#include "hash_cache.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "log.h"
#include "nav.h"
#include "nlohmann/json.hpp"
#include "overlay.h"
#include "settings.h"
#include "skin.h"
#include "state.h"
#include "style.h"
#include "textures.h"

namespace fs = std::filesystem;

namespace st = style;

namespace {

struct Hero {
    std::string id, title;
    HeroState state;
};

// What a skin.json says beyond what the core reads: the costume the skin is made for, and the set of things it
// belongs to together with the palette it is built on. A skin outside any set is a palette of its own.
struct Meta {
    std::string costume, costume_title;
    std::string set, set_title;  // empty outside a set
    std::string palette, palette_title;
};

// The palette of the costume's own colours: "no skin" outside a set, a skin of its own inside one.
const char* const kDefaultPalette = "default";

using SkinList = std::shared_ptr<const std::vector<Skin>>;
using HeroList = std::shared_ptr<const std::vector<Hero>>;
using MetaMap = std::shared_ptr<const std::map<std::string, Meta>>;  // by skin id

// Written by the worker thread, read by the render thread; jobs run one at a time, guarded by busy.
struct Shared {
    SkinList skins = std::make_shared<std::vector<Skin>>();
    HeroList heroes = std::make_shared<std::vector<Hero>>();
    MetaMap meta = std::make_shared<std::map<std::string, Meta>>();
    std::map<std::string, Image> decoded;  // previews waiting for upload, by path
    bool loaded = false;
    bool busy = false;
    bool quiet = false;  // the running job is the reload on open, which the window does not wait for
    std::string busy_text;
    std::string status;
    bool status_ok = true;
};

std::mutex g_mutex;
Shared g_shared;
GamePaths g_paths;
std::string g_hotkey_name = "F7";

// Worker thread only.
std::unique_ptr<HashCache> g_cache;
FileStamps g_preview_stamps;
float g_preview_scale = 0;

// Sizes at scale 1 of the two places a preview is drawn at; each gets its own texture of about that size.
const float kThumb = 52, kSlotW = 233, kSlotH = 312, kSlotGap = 13;
const char* const kThumbKey = "|thumb";

// Render thread only.
std::map<std::string, Texture> g_textures;
MetaMap g_meta = std::make_shared<std::map<std::string, Meta>>();  // taken along with the skins every frame
std::string g_selected;             // "<hero id>/<costume id>" of the line chosen in the left list
std::optional<std::string> g_set;   // the set chosen in the middle list; before that the current skin's one
std::optional<std::string> g_shown;  // the skin in the preview panel once a row was pointed at; before that the current one
bool g_reload_wanted = false;
std::optional<std::pair<std::string, std::string>> g_pending_choice;  // hero, skin; a click waits for the reload
int g_last_show = -1;
bool g_focus_pending = false;  // focus the current skin as soon as the rows are enabled
bool g_lists_drawn = false;

bool start_job(const char* busy_text, std::function<void()> job, bool quiet = false) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (g_shared.busy) return false;
        g_shared.busy = true;
        g_shared.quiet = quiet;
        g_shared.busy_text = busy_text;
    }
    std::thread([job] {
        try {
            job();
        } catch (const std::exception& e) {
            log_line(std::string("job failed: ") + e.what());
            std::lock_guard<std::mutex> lock(g_mutex);
            g_shared.status = "Что-то пошло не так, подробности в Skins/switcher.log.";
            g_shared.status_ok = false;
        }
        std::lock_guard<std::mutex> lock(g_mutex);
        g_shared.busy = false;
    }).detach();
    return true;
}

std::string describe(const HeroState& st) {
    if (st.kind == HeroStateKind::Default) return "default";
    if (st.kind == HeroStateKind::Skin) return "skin " + st.skin_id;
    return "modified";
}

HeroList compute_heroes(const std::vector<Skin>& skins) {
    std::map<std::string, std::string> titles;
    for (const Skin& s : skins) titles.emplace(s.hero_id, s.hero_title);
    auto heroes = std::make_shared<std::vector<Hero>>();
    for (const auto& [id, title] : titles) {
        HeroState st = detect_state(skins, id, g_paths.asset, *g_cache);
        log_line("state " + id + ": " + describe(st));
        heroes->push_back({id, title, st});
    }
    std::sort(heroes->begin(), heroes->end(), [](const Hero& a, const Hero& b) { return a.title < b.title; });
    return heroes;
}

struct Costume {
    std::string id, title;
};

std::string costume_title(const std::string& id) { return id == "A" ? "Основной" : "Костюм " + id; }

// Without a "costume" in skin.json the costume is read off the hero's model package, CHAR_<Hero>_<Letter>.xxx.
// The game's files call a hero's main costume A.
Costume costume_from_packages(const Skin& skin) {
    for (const PackageEntry& p : skin.packages) {
        std::string name = p.file;
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::toupper(c); });
        if (name.rfind("CHAR_", 0) != 0 || name.find("SCRIPTASSETS") != std::string::npos) continue;
        size_t dot = name.rfind('.');
        size_t under = dot == std::string::npos ? dot : name.rfind('_', dot);
        if (under == std::string::npos || dot - under < 2 || dot - under > 3) continue;
        std::string id = name.substr(under + 1, dot - under - 1);
        return {id, costume_title(id)};
    }
    return {"", "Костюм"};
}

// The core has checked the file already; a field missing or of the wrong type leaves the skin outside any set.
Meta read_meta(const Skin& skin) {
    std::ifstream in(skin.dir / "skin.json", std::ios::binary);
    nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    auto text = [&](const char* key) {
        return j.is_object() && j.contains(key) && j[key].is_string() ? j[key].get<std::string>() : std::string();
    };
    Costume c = costume_from_packages(skin);
    Meta m{c.id, c.title, "", "", skin.id, skin.title};
    if (!text("costume").empty()) {
        m.costume = text("costume");
        m.costume_title = text("costume_title").empty() ? costume_title(m.costume) : text("costume_title");
    }
    if (!text("set").empty()) {
        m.set = text("set");
        m.set_title = text("set_title").empty() ? m.set : text("set_title");
        if (!text("palette").empty()) {
            m.palette = text("palette");
            m.palette_title = !text("palette_title").empty() ? text("palette_title")
                              : m.palette == kDefaultPalette  ? "По умолчанию"
                                                              : m.palette;
        }
    }
    return m;
}

void load_job() {
    std::vector<std::string> problems;
    auto skins = std::make_shared<std::vector<Skin>>(load_skins(g_paths.skins, &problems));
    for (const std::string& p : problems) log_line("skin skipped: " + p);
    log_line("skins loaded: " + std::to_string(skins->size()));
    HeroList heroes = compute_heroes(*skins);
    auto meta = std::make_shared<std::map<std::string, Meta>>();
    for (const Skin& s : *skins) meta->emplace(s.id, read_meta(s));
    std::map<std::string, Image> decoded;
    float scale = overlay_scale();
    if (scale != g_preview_scale) {
        g_preview_stamps = FileStamps();
        g_preview_scale = scale;
    }
    for (const Skin& s : *skins) {
        for (const fs::path& file : {s.preview, s.preview_option, s.preview_both}) {
            if (file.empty() || !g_preview_stamps.changed(file)) continue;
            Image img;
            if (!decode_image(file, &img)) {
                log_line("preview not readable: " + file.u8string());
                continue;
            }
            bool both = file == s.preview_both;
            Image thumb = img;
            if (both) keep_left_half(&thumb);  // the middle of the picture is the empty arena between the fighters
            shrink(&thumb, static_cast<int>(kThumb * scale), static_cast<int>(kThumb * scale));
            shrink(&img, static_cast<int>((both ? 2 * kSlotW + kSlotGap : kSlotW) * scale), static_cast<int>(kSlotH * scale));
            decoded[file.u8string() + kThumbKey] = std::move(thumb);
            decoded[file.u8string()] = std::move(img);
        }
    }
    g_cache->save();
    std::lock_guard<std::mutex> lock(g_mutex);
    g_shared.skins = skins;
    g_shared.heroes = heroes;
    g_shared.meta = meta;
    for (auto& [k, img] : decoded) g_shared.decoded[k] = std::move(img);
    g_shared.loaded = true;
    if (!problems.empty()) {
        g_shared.status = "Пропущено папок со скинами: " + std::to_string(problems.size()) +
                          " — подробности в Skins/switcher.log.";
        g_shared.status_ok = false;
    }
}

void startup_job() {
    std::error_code ec;
    for (const fs::path& dir : {g_paths.asset, g_paths.originals}) {
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            std::string name = e.path().filename().u8string();
            bool stale = dir == g_paths.asset ? name.size() > 9 && name.compare(name.size() - 9, 9, ".skin.tmp") == 0
                                              : name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0;
            if (!stale) continue;
            std::error_code rm;
            fs::remove(e.path(), rm);
            log_line("removed stale " + name);
        }
    }
    std::set<std::string> files;
    for (const Skin& s : load_skins(g_paths.skins, nullptr))
        for (const PackageEntry& p : s.packages) files.insert(p.file);
    for (const std::string& f : files) {
        try {
            fs::path file = g_paths.asset / f;
            log_line("hash " + f + " size " + std::to_string(fs::file_size(file)) + " sha256 " + g_cache->sha256(file));
        } catch (const std::exception& e) {
            log_line("hash " + f + " FAILED: " + e.what());
        }
    }
    load_job();
}

void apply_job(const std::string& hero_id, const std::string& skin_id) {
    SkinList skins;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        skins = g_shared.skins;
    }
    log_line("choose " + hero_id + " -> " + (skin_id.empty() ? std::string("default") : skin_id));
    ApplyResult r = apply_choice(*skins, hero_id, skin_id, Paths{g_paths.asset, g_paths.skins, g_paths.originals},
                                 *g_cache, [](const std::string& line) { log_line(line); });
    log_line(std::string(r.ok ? "result ok: " : "result failed: ") + r.message);
    HeroList heroes = compute_heroes(*skins);
    g_cache->save();
    std::lock_guard<std::mutex> lock(g_mutex);
    g_shared.heroes = heroes;
    g_shared.status = r.message;
    g_shared.status_ok = r.ok;
}

const Texture* texture(const fs::path& file, const char* variant = "") {
    if (file.empty()) return nullptr;
    auto it = g_textures.find(file.u8string() + variant);
    return it != g_textures.end() && it->second.id ? &it->second : nullptr;
}

// The skins and their meta come from one load, so every skin has an entry.
const Meta& meta_of(const Skin& skin) {
    static const Meta none;
    auto it = g_meta->find(skin.id);
    return it != g_meta->end() ? it->second : none;
}

Costume costume_of(const Skin& skin) {
    const Meta& m = meta_of(skin);
    return {m.costume, m.costume_title};
}

// One line of the left list.
struct Line {
    const Hero* hero;
    Costume costume;
    std::string key() const { return hero->id + "/" + costume.id; }
};

std::vector<Line> lines_of(const std::vector<Hero>& heroes, const std::vector<Skin>& skins) {
    std::vector<Line> lines;
    for (const Hero& h : heroes) {
        std::map<std::string, Costume> costumes;
        for (const Skin& s : skins)
            if (s.hero_id == h.id) {
                Costume c = costume_of(s);
                costumes.emplace(c.id, c);
            }
        for (const auto& [id, c] : costumes) lines.push_back({&h, c});
    }
    return lines;
}

// The core keeps one state per hero. A skin belongs to one costume, so with a skin applied the hero's other
// costumes are as the game ships them. Files changed by hand cannot be told apart by costume.
HeroState state_of(const Line& line, const std::vector<Skin>& skins) {
    const HeroState& st = line.hero->state;
    if (st.kind != HeroStateKind::Skin) return st;
    for (const Skin& s : skins)
        if (s.id == st.skin_id && s.hero_id == line.hero->id && costume_of(s).id == line.costume.id) return st;
    return {HeroStateKind::Default, ""};
}

// How the current choice is marked: the costume as the game ships it, a skin.
const char* const kNow[] = {"Сейчас в игре", "Установлен"};

struct Choice {
    std::string id, title;  // the id is empty for the costume as the game ships it
    const Skin* skin;
    std::string palette() const { return skin ? meta_of(*skin).palette : kDefaultPalette; }
};

// A set of things with its skins by palette; the first set holds the skins outside any set.
struct SetChoice {
    std::string id, title;
    std::vector<Choice> rows;
};

// A palette keeps its place in the list whichever set is chosen, so the focus stays on the same colours when the
// set changes. The costume's own colours come first, then the palettes in the order of the skins' folders.
std::vector<SetChoice> sets_of(const Line& line, const std::vector<Skin>& skins) {
    std::vector<const Skin*> own;
    for (const Skin& s : skins)
        if (s.hero_id == line.hero->id && costume_of(s).id == line.costume.id) own.push_back(&s);
    std::vector<std::string> order{kDefaultPalette};
    auto add = [&](const std::string& palette) {
        if (std::find(order.begin(), order.end(), palette) == order.end()) order.push_back(palette);
    };
    for (const Skin* s : own)
        if (meta_of(*s).set.empty()) add(s->id);
    for (const Skin* s : own) add(meta_of(*s).palette);

    std::vector<SetChoice> sets{{"", "Без набора", {{"", "По умолчанию", nullptr}}}};
    std::map<std::string, std::string> titles;
    for (const Skin* s : own)
        if (!meta_of(*s).set.empty()) titles.emplace(meta_of(*s).set, meta_of(*s).set_title);
    for (const auto& [id, title] : titles) sets.push_back({id, title, {}});
    for (SetChoice& set : sets)
        for (const std::string& palette : order)
            for (const Skin* s : own) {
                const Meta& m = meta_of(*s);
                if (m.set == set.id && m.palette == palette) set.rows.push_back({s->id, m.palette_title, s});
            }
    return sets;
}

std::string palettes_text(size_t n) {
    size_t d = n % 10, h = n % 100;
    const char* word = d == 1 && h != 11 ? "расцветка" : d >= 2 && d <= 4 && (h < 12 || h > 14) ? "расцветки" : "расцветок";
    return std::to_string(n) + " " + word;
}

// What is in the game for the selected costume. Files changed by hand match no skin: nothing is marked then.
struct Current {
    std::string id, set, palette = kDefaultPalette;  // id: the skin, empty for the costume as the game ships it
    bool modified = false;
};

ImU32 col(ImU32 c) { return ImGui::GetColorU32(c); }

// Sizes in whole pixels: an edge that falls between two pixels is drawn as a soft line.
float u(float units) { return std::round(units * overlay_scale()); }

// ImGui keeps its focus on an item while the mouse is in use too (the last one clicked, or the current skin's row
// after the window opens); the window follows it only while the gamepad or the keyboard drives it.
bool focused_item() { return overlay_gamepad_active() && nav::focused(); }

void label(const char* text, float indent) {
    const st::Fonts& f = st::fonts();
    ImVec2 p = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(1, f.small->FontSize + u(5)));
    st::text(ImGui::GetWindowDrawList(), f.small, p + ImVec2(indent, 0), st::kLabel, text);
}

void draw_costumes(const std::vector<Line>& lines, const std::vector<Skin>& skins) {
    float s = overlay_scale();
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    label("ГЕРОЙ И КОСТЮМ", u(9));
    const Hero* group = nullptr;
    for (const Line& line : lines) {
        float width = ImGui::GetContentRegionAvail().x;
        if (line.hero != group) {
            group = line.hero;
            ImVec2 p = ImGui::GetCursorScreenPos();
            ImGui::Dummy(ImVec2(width, f.body->FontSize + u(9)));
            st::text(dl, f.body, p + ImVec2(u(9), u(6)), st::kTextSoft, st::fit_text(f.body, line.hero->title, width - u(12)));
        }
        HeroState state = state_of(line, skins);
        std::string sub = "По умолчанию";
        if (state.kind == HeroStateKind::Modified) sub = "изменён вручную";
        if (state.kind == HeroStateKind::Skin)
            for (const Skin& sk : skins)
                if (sk.id == state.skin_id) sub = sk.title;

        float indent = u(7), pad = u(11);
        ImVec2 p = ImGui::GetCursorScreenPos() + ImVec2(indent, 0);
        ImVec2 size(width - indent, f.body->FontSize + f.small->FontSize + u(15));
        ImGui::SetCursorScreenPos(p);
        std::string key = line.key();
        bool clicked = ImGui::InvisibleButton(key.c_str(), size, ImGuiButtonFlags_EnableNav);
        bool focused = focused_item();
        if ((clicked || focused) && g_selected != key) {
            g_selected = key;
            g_shown.reset();
        }
        bool selected = g_selected == key;
        if (selected) nav::after_selected_costume();
        if (selected) {
            dl->AddRectFilled(p, p + size, st::kRaised, u(8));
            dl->AddRectFilled(p + ImVec2(0, u(9)), p + ImVec2(u(3), size.y - u(9)), st::kAccent, u(2));
        } else if (ImGui::IsItemHovered()) {
            dl->AddRectFilled(p, p + size, st::kHover, u(8));
        }
        float text_w = size.x - pad - u(6);
        st::text(dl, f.body, p + ImVec2(pad, u(6)), st::kText, st::fit_text(f.body, line.costume.title, text_w));
        st::text(dl, f.small, p + ImVec2(pad, u(7) + f.body->FontSize), st::kTextDim, st::fit_text(f.small, sub, text_w));
        if (focused) st::focus_ring(dl, p, p + size, u(8), s);
    }
}

// Pointing at a set only shows its skins. A or Enter on it puts on the set in the colours that are in the game now;
// when the set has no such palette, the focus moves down to its skins instead.
void draw_sets(const Line& line, const std::vector<SetChoice>& sets, const std::string& chosen, const Current& now,
               bool locked) {
    float s = overlay_scale();
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImGui::BeginDisabled(locked);
    for (size_t i = 0; i < sets.size(); ++i) {
        const SetChoice& set = sets[i];
        float width = ImGui::GetContentRegionAvail().x, pad = u(11);
        ImVec2 p = ImGui::GetCursorScreenPos(), size(width, f.body->FontSize + f.small->FontSize + u(15));
        ImGui::PushID(static_cast<int>(1000 + i));
        bool clicked = ImGui::InvisibleButton("set", size, ImGuiButtonFlags_EnableNav);
        nav::after_skin_row(false);
        bool focused = focused_item();
        ImGui::PopID();
        if ((clicked || focused) && chosen != set.id) {
            g_set = set.id;
            g_shown.reset();
        }
        if (clicked && overlay_gamepad_active()) {
            auto same = std::find_if(set.rows.begin(), set.rows.end(), [&](const Choice& c) { return c.palette() == now.palette; });
            if (same == set.rows.end())
                nav::focus_current();
            else if (same->id != now.id || now.modified)
                g_pending_choice = {line.hero->id, same->id};
        }

        bool in_game = !now.modified && set.id == now.set;
        if (chosen == set.id) {
            dl->AddRectFilled(p, p + size, st::kRaised, u(8));
            dl->AddRectFilled(p + ImVec2(0, u(9)), p + ImVec2(u(3), size.y - u(9)), st::kAccent, u(2));
        } else if (ImGui::IsItemHovered()) {
            dl->AddRectFilled(p, p + size, st::kHover, u(8));
        }
        float text_w = size.x - pad - u(6) - (in_game ? u(16) : 0);
        st::text(dl, f.body, p + ImVec2(pad, u(6)), st::kText, st::fit_text(f.body, set.title, text_w));
        st::text(dl, f.small, p + ImVec2(pad, u(7) + f.body->FontSize), in_game ? st::kAccentText : st::kTextDim,
                 st::fit_text(f.small, in_game ? "Сейчас в игре" : palettes_text(set.rows.size()), text_w));
        if (in_game) dl->AddCircleFilled(ImVec2(p.x + width - u(12), p.y + size.y * 0.5f), u(4.5f), col(st::kAccent));
        if (focused) st::focus_ring(dl, p, p + size, u(8), s);
    }
    ImGui::EndDisabled();
}

void draw_skins(const Line& line, const std::vector<Choice>& choices, size_t target, bool target_is_current, bool locked) {
    float s = overlay_scale();
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImGui::BeginDisabled(locked);
    for (size_t i = 0; i < choices.size(); ++i) {
        const Choice& c = choices[i];
        bool now = target_is_current && i == target;
        float thumb = u(kThumb), pad = u(6), gap = u(10);
        float width = ImGui::GetContentRegionAvail().x;
        float text_w = width - 2 * pad - thumb - gap - (now ? u(16) : 0);
        ImVec2 title_size = st::text_size(f.body, c.title, text_w);
        std::string sub = now ? kNow[c.skin != nullptr] : !c.skin ? "Костюм как в игре" : c.skin->preview_option.empty() && c.skin->preview_both.empty() ? "" : "Две окраски";
        float text_h = title_size.y + (sub.empty() ? 0 : f.small->FontSize + u(2));
        ImVec2 size(width, std::max(thumb, text_h) + 2 * pad);
        ImVec2 p = ImGui::GetCursorScreenPos();
        ImGui::PushID(static_cast<int>(i));
        bool clicked = ImGui::InvisibleButton("row", size, ImGuiButtonFlags_EnableNav);
        nav::after_skin_row(i == target);
        bool focused = focused_item();
        ImGui::PopID();
        if (focused || (ImGui::IsItemHovered() && !overlay_gamepad_active())) g_shown = c.id;

        if (g_shown ? *g_shown == c.id : i == target) dl->AddRectFilled(p, p + size, col(st::kRaised), u(9));
        ImVec2 t0 = p + ImVec2(pad, std::floor((size.y - thumb) * 0.5f)), t1 = t0 + ImVec2(thumb, thumb);
        if (const Texture* t = c.skin ? texture(c.skin->preview_both.empty() ? c.skin->preview : c.skin->preview_both, kThumbKey) : nullptr) {
            st::picture(dl, *t, t0, t1, u(6), 0, IM_COL32_WHITE);
        } else {
            dl->AddRectFilled(t0, t1, col(st::kBorder), u(6));
            ImVec2 mid = (t0 + t1) * 0.5f;
            dl->AddLine(mid - ImVec2(u(6), 0), mid + ImVec2(u(6), 0), col(st::kLabel), u(2));
        }
        ImVec2 tp(t1.x + gap, p.y + std::floor((size.y - text_h) * 0.5f));
        st::text(dl, f.body, tp, st::kText, c.title, text_w);
        if (!sub.empty()) st::text(dl, f.small, tp + ImVec2(0, title_size.y + u(2)), now ? st::kAccentText : st::kTextDim, sub);
        if (now) dl->AddCircleFilled(ImVec2(p.x + width - pad - u(6), p.y + size.y * 0.5f), u(4.5f), col(st::kAccent));
        if (focused) st::focus_ring(dl, p, p + size, u(9), s);
        if (clicked && !now) g_pending_choice = {line.hero->id, c.id};
    }
    ImGui::EndDisabled();
}

void draw_view(const Line& line, const Choice& c, bool now, bool modified, bool locked) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 origin = ImGui::GetCursorScreenPos(), avail = ImGui::GetContentRegionAvail();
    float w = avail.x, bottom = origin.y + avail.y, y = origin.y;

    if (modified) {
        const std::string msg = "Файлы героя изменены не через переключатель";
        float pad = u(9), icon = u(15), text_w = w - 2 * pad - icon - u(8);
        ImVec2 ts = st::text_size(f.body, msg, text_w);
        ImVec2 a(origin.x, y), b(origin.x + w, y + ts.y + 2 * pad);
        dl->AddRectFilled(a, b, st::kBannerBg, u(8));
        dl->AddRect(a, b, st::kBannerBorder, u(8));
        st::warning(dl, a + ImVec2(pad, pad + (f.body->FontSize - icon) * 0.5f), icon, st::kBannerText);
        st::text(dl, f.body, a + ImVec2(pad + icon + u(8), pad), st::kBannerText, msg, text_w);
        y = b.y + u(12);
    }

    st::text(dl, f.title, ImVec2(origin.x, y), st::kText, st::fit_text(f.title, c.title, w));
    y += f.title->FontSize + u(4);
    std::string sub = line.hero->title + " · костюм «" + line.costume.title + "»";
    if (c.skin && !meta_of(*c.skin).set.empty()) sub += " · " + meta_of(*c.skin).set_title;
    if (!modified && now) sub += c.skin ? " · установлен" : " · сейчас в игре";
    if (!modified && !now && c.skin) sub += " · не установлен";
    st::text(dl, f.small, ImVec2(origin.x, y), st::kTextDim, st::fit_text(f.small, sub, w));
    y += f.small->FontSize + u(13);

    float action_h = u(36), caption_h = f.small->FontSize + u(7), gap = u(kSlotGap);
    float slot_w = std::floor((w - gap) * 0.5f);
    float slot_h = std::max(u(40), std::min(std::floor(slot_w * 1.34f), bottom - action_h - u(14) - caption_h - y));
    auto placeholder = [&](ImVec2 a, ImVec2 b, const char* text) {
        dl->AddRectFilled(a, b, st::kRaised, u(11));
        ImVec2 ts = st::text_size(f.small, text);
        st::text(dl, f.small, ImFloor((a + b - ts) * 0.5f), st::kLabel, text);
    };
    auto shot = [&](ImVec2 a, ImVec2 b, const fs::path& file) {
        if (const Texture* t = texture(file))
            st::picture(dl, *t, a, b, u(11), 0.7f, IM_COL32_WHITE);
        else
            placeholder(a, b, "Нет картинки");
    };
    auto slot_x = [&](int i) { return origin.x + i * (slot_w + gap); };
    auto caption = [&](int i, const char* text) {
        st::text(dl, f.small, ImVec2(slot_x(i), y + slot_h + u(7)), st::kTextDim, text);
    };
    if (!c.skin) {
        placeholder(ImVec2(origin.x, y), ImVec2(origin.x + w, y + slot_h), "Костюм как в игре, без скина");
    } else {
        bool both = !c.skin->preview_both.empty(), option = !c.skin->preview_option.empty();
        if (both) {
            shot(ImVec2(origin.x, y), ImVec2(origin.x + w, y + slot_h), c.skin->preview_both);
        } else {
            shot(ImVec2(origin.x, y), ImVec2(origin.x + slot_w, y + slot_h), c.skin->preview);
            if (option) shot(ImVec2(slot_x(1), y), ImVec2(slot_x(1) + slot_w, y + slot_h), c.skin->preview_option);
        }
        caption(0, "Основная окраска");
        if (both || option) caption(1, "Окраска по Option");
    }

    ImVec2 ap(origin.x, bottom - action_h);
    if (now) {
        dl->AddCircleFilled(ap + ImVec2(u(5), action_h * 0.5f), u(4.5f), st::kAccent);
        st::text(dl, f.body, ap + ImVec2(u(17), (action_h - f.body->FontSize) * 0.5f), st::kAccentText, kNow[c.skin != nullptr]);
        return;
    }
    const std::string text = c.skin ? "Поставить скин" : "Вернуть как в игре";
    ImVec2 ts = st::text_size(f.body, text), size(ts.x + u(36), action_h);
    ImGui::SetCursorScreenPos(ap);
    ImGui::BeginDisabled(locked);
    bool clicked = ImGui::InvisibleButton("apply", size);
    dl->AddRectFilled(ap, ap + size, col(ImGui::IsItemHovered() ? st::kAccentHover : st::kAccent), u(8));
    st::text(dl, f.body, ImFloor(ap + (size - ts) * 0.5f), IM_COL32_WHITE, text);
    st::text(dl, f.small, ap + ImVec2(size.x + u(13), (action_h - f.small->FontSize) * 0.5f), st::kTextDim,
             "или нажатие на строку в списке");
    ImGui::EndDisabled();
    if (clicked) g_pending_choice = {line.hero->id, c.id};
}

std::vector<st::Hint> hints() {
    using H = st::Hint;
    if (overlay_keyboard_nav())
        return {{H::Key, "WASD"}, {H::Word, "выбор"}, {H::Key, "Enter"}, {H::Word, "поставить"}, {H::Key, "Esc"}, {H::Word, "закрыть"}};
    if (overlay_gamepad_active()) return {{H::PadDown, ""}, {H::Word, "поставить"}, {H::PadRight, ""}, {H::Word, "закрыть"}};
    return {{H::Key, "Клик"}, {H::Word, "поставить"}, {H::Key, g_hotkey_name}, {H::Key, "Esc"}, {H::Word, "закрыть"}};
}

void draw_footer(ImDrawList* dl, ImVec2 a, ImVec2 b, const std::string& text, ImU32 dot, ImU32 color) {
    float s = overlay_scale(), pad = u(18), cy = std::floor((a.y + b.y) * 0.5f);
    ImFont* font = st::fonts().small;
    std::vector<st::Hint> hs = hints();
    float avail = b.x - a.x - 2 * pad, hints_w = st::hints_width(hs, s), dot_w = u(16);
    bool with_hints = text.empty() || st::text_size(font, text).x + dot_w <= avail - hints_w - u(20);
    if (!text.empty()) {
        std::string cut = st::fit_text(font, text, (with_hints ? avail - hints_w - u(20) : avail) - dot_w);
        dl->AddCircleFilled(ImVec2(a.x + pad + u(4), cy), u(4), dot);
        st::text(dl, font, ImVec2(a.x + pad + dot_w, cy - font->FontSize * 0.5f), color, cut);
        if (cut != text) {
            ImGui::SetCursorScreenPos(ImVec2(a.x + pad, a.y));
            ImGui::Dummy(ImVec2(avail, b.y - a.y));
            if (ImGui::IsItemHovered() && ImGui::BeginTooltip()) {
                ImGui::PushTextWrapPos(u(420));
                ImGui::TextUnformatted(text.c_str());
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
        }
    }
    if (with_hints) st::draw_hints(dl, ImVec2(b.x - pad - hints_w, cy), hs, s);
}

}  // namespace

void ui_init(const GamePaths& paths) {
    g_paths = paths;
    g_cache = std::make_unique<HashCache>(paths.skins / "_hash_cache.json");
    Settings settings = load_settings(paths.skins / "settings.json");
    g_hotkey_name = "F" + std::to_string(settings.hotkey_vk - 0x70 + 1);
    overlay_set_hotkey(settings.hotkey_vk);
    log_line("hotkey " + g_hotkey_name);
    start_job("Считаю…", startup_job);
}

void ui_draw() {
    SkinList skins;
    HeroList heroes;
    std::map<std::string, Image> decoded;
    bool busy, quiet, loaded, status_ok;
    std::string busy_text, status;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        skins = g_shared.skins;
        heroes = g_shared.heroes;
        g_meta = g_shared.meta;
        decoded.swap(g_shared.decoded);
        busy = g_shared.busy;
        quiet = g_shared.quiet;
        loaded = g_shared.loaded;
        busy_text = g_shared.busy_text;
        status = g_shared.status;
        status_ok = g_shared.status_ok;
    }
    for (auto& [key, img] : decoded) {
        Texture& t = g_textures[key];
        if (t.id) ((ID3D11ShaderResourceView*)(uintptr_t)t.id)->Release();
        t = upload_texture(overlay_device(), img);
    }

    // Skin folders may change while the game runs, so every opening reads them again. With the hash cache warm it
    // takes a couple of frames, so the rows stay usable meanwhile and a click made then runs right after it.
    bool opened = overlay_show_count() != g_last_show;
    g_last_show = overlay_show_count();
    if (opened) {
        g_reload_wanted = true;
        g_pending_choice.reset();
        g_shown.reset();
        g_set.reset();
        std::lock_guard<std::mutex> lock(g_mutex);
        g_shared.status.clear();
        status.clear();
    }
    if (g_reload_wanted && !busy && start_job("Считаю…", load_job, true)) {
        g_reload_wanted = false;
        busy = quiet = true;
    }
    bool locked = busy && !quiet;

    // A click on the header or the preview panel takes the focus off the lists; the next gamepad press brings it
    // back to the current skin.
    bool appearing = opened || (overlay_gamepad_active() && g_lists_drawn && !nav::lists_focused());
    if (appearing) {
        if (opened && locked) log_line("window focus waits for: " + busy_text);
        g_focus_pending = true;
        ImGui::SetNextWindowFocus();
        if (overlay_gamepad_active()) ImGui::SetNavCursorVisible(true);
    }

    const st::Fonts& f = st::fonts();
    ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowSize(ImVec2(std::floor(std::min(u(980), io.DisplaySize.x * 0.96f)),
                                    std::floor(std::min(u(640), io.DisplaySize.y * 0.96f))));
    ImGui::SetNextWindowPos(io.DisplaySize * 0.5f, ImGuiCond_FirstUseEver, ImVec2(0.5f, 0.5f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
    bool open = true;
    bool shown = ImGui::Begin("Переключатель скинов", nullptr,
                              ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                  ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    ImGui::PopStyleVar();
    g_lists_drawn = false;
    if (shown) {
        // Everything is inset by the window's 1 px border, which ImGui has already drawn.
        ImVec2 wp = ImGui::GetWindowPos() + ImVec2(1, 1), ws = ImGui::GetWindowSize() - ImVec2(2, 2);
        float header = u(50), footer = u(39), body = ws.y - header - footer;
        float round = ImGui::GetStyle().WindowRounding - 1;
        ImDrawList* dl = ImGui::GetWindowDrawList();

        dl->AddRectFilled(wp, wp + ImVec2(ws.x, header), st::kHeader, round, ImDrawFlags_RoundCornersTop);
        dl->AddLine(wp + ImVec2(0, header - 1), wp + ImVec2(ws.x, header - 1), st::kHairline);
        ImVec2 title_pos = wp + ImVec2(u(18), std::floor((header - f.title->FontSize) * 0.5f));
        st::text(dl, f.title, title_pos, st::kText, "Скины");
        st::text(dl, f.small, title_pos + ImVec2(st::text_size(f.title, "Скины").x + u(11), f.title->FontSize - f.small->FontSize - u(2)),
                 st::kTextDim, "Mortal Kombat XL");
        float close = u(28);
        ImVec2 cp = wp + ImVec2(ws.x - close - u(12), std::floor((header - close) * 0.5f));
        ImGui::SetCursorScreenPos(cp);
        if (ImGui::InvisibleButton("close", ImVec2(close, close))) open = false;
        bool close_hovered = ImGui::IsItemHovered();
        if (close_hovered) dl->AddRectFilled(cp, cp + ImVec2(close, close), st::kBorder, u(6));
        st::cross(dl, cp + ImVec2(close, close) * 0.5f, u(5), close_hovered ? st::kText : st::kTextDim, u(1.6f));

        std::vector<Line> lines = lines_of(*heroes, *skins);
        const Line* selected = nullptr;
        for (const Line& l : lines)
            if (l.key() == g_selected) selected = &l;
        if (!selected && !lines.empty()) {
            selected = &lines.front();
            g_selected = selected->key();
        }
        ImVec2 bp = wp + ImVec2(0, header);
        if (!selected) {
            const char* text = loaded ? "Скинов пока нет — положите папки скинов в Skins рядом с игрой." : "Считаю…";
            ImVec2 ts = st::text_size(f.body, text);
            st::text(dl, f.body, ImFloor(bp + (ImVec2(ws.x, body) - ts) * 0.5f), st::kTextDim, text);
        } else {
            g_lists_drawn = true;
            float costumes_w = u(196), skins_w = u(262);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(u(9), u(13)));
            ImGui::PushStyleColor(ImGuiCol_ChildBg, st::kCostumes);
            ImGui::SetCursorScreenPos(bp);
            ImGui::BeginChild("costumes", ImVec2(costumes_w, body), ImGuiChildFlags_AlwaysUseWindowPadding);
            nav::in_list();
            std::string was_selected = g_selected;
            draw_costumes(lines, *skins);
            ImGui::EndChild();
            ImGui::PopStyleColor();
            for (const Line& l : lines)
                if (l.key() == g_selected) selected = &l;
            if (g_selected != was_selected) g_set.reset();

            HeroState state = state_of(*selected, *skins);
            Current now;
            now.modified = state.kind == HeroStateKind::Modified;
            if (state.kind == HeroStateKind::Skin)
                for (const Skin& sk : *skins)
                    if (sk.id == state.skin_id) now = {sk.id, meta_of(sk).set, meta_of(sk).palette, false};
            std::vector<SetChoice> sets = sets_of(*selected, *skins);
            // The chosen set and its rows are looked up after the set list is drawn, which may change the choice.
            auto chosen_set = [&]() -> const SetChoice& {
                std::string id = g_set.value_or(now.set);
                for (const SetChoice& set : sets)
                    if (set.id == id) return set;
                return sets.front();
            };

            ImGui::PushStyleColor(ImGuiCol_ChildBg, st::kSkins);
            ImGui::SetCursorScreenPos(bp + ImVec2(costumes_w + 1, 0));
            ImGui::BeginChild("skins", ImVec2(skins_w, body), ImGuiChildFlags_AlwaysUseWindowPadding);
            nav::in_list();
            if (g_selected != was_selected) ImGui::SetScrollY(0);
            if (g_focus_pending && !locked) nav::focus_current();
            if (sets.size() > 1) {
                label("НАБОР ВЕЩЕЙ", u(6));
                draw_sets(*selected, sets, chosen_set().id, now, locked);
                ImGui::Dummy(ImVec2(1, u(8)));
                label("РАСЦВЕТКА", u(6));
            } else {
                label("СКИН", u(6));
            }
            const std::vector<Choice>& choices = chosen_set().rows;
            size_t target = 0;
            for (size_t i = 0; i < choices.size(); ++i)
                if (choices[i].palette() == now.palette) target = i;
            draw_skins(*selected, choices, target, !now.modified && choices[target].id == now.id, locked);
            ImGui::EndChild();
            ImGui::PopStyleColor();
            ImGui::PopStyleVar();

            size_t shown_choice = target;
            if (g_shown)
                for (size_t i = 0; i < choices.size(); ++i)
                    if (choices[i].id == *g_shown) shown_choice = i;
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(u(20), u(17)));
            ImGui::SetCursorScreenPos(bp + ImVec2(costumes_w + skins_w + 2, 0));
            ImGui::BeginChild("view", ImVec2(ws.x - costumes_w - skins_w - 2, body), ImGuiChildFlags_AlwaysUseWindowPadding,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
            draw_view(*selected, choices[shown_choice], !now.modified && choices[shown_choice].id == now.id, now.modified, locked);
            ImGui::EndChild();
            ImGui::PopStyleVar();
        }

        ImVec2 f0 = wp + ImVec2(0, ws.y - footer), f1 = wp + ws;
        dl->AddRectFilled(f0, f1, st::kFooter, round, ImDrawFlags_RoundCornersBottom);
        dl->AddLine(f0, ImVec2(f1.x, f0.y), st::kHairline);
        if (locked)
            draw_footer(dl, f0, f1, busy_text, st::kLabel, st::kTextDim);
        else
            draw_footer(dl, f0, f1, status, status_ok ? st::kOk : st::kError, status_ok ? st::kTextSoft : st::kError);
    }
    ImGui::End();
    if (g_pending_choice && !busy) {
        std::string hero_id = g_pending_choice->first, skin_id = g_pending_choice->second;
        if (start_job("Применяю…", [hero_id, skin_id] { apply_job(hero_id, skin_id); })) g_pending_choice.reset();
    }
    if (!locked) g_focus_pending = false;
    if (!open) overlay_set_visible(false);
}
