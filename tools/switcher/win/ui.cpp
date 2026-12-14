#define IMGUI_DEFINE_MATH_OPERATORS
#include "ui.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <thread>

#include "apply.h"
#include "catalog.h"
#include "hash_cache.h"
#include "imgui.h"
#include "imgui_internal.h"
#include "log.h"
#include "nav.h"
#include "overlay.h"
#include "panels.h"
#include "pictures.h"
#include "settings.h"
#include "style.h"

namespace fs = std::filesystem;
namespace st = style;

using panels::u;

namespace {

// Written by the worker thread, read by the render thread; jobs run one at a time, guarded by busy.
struct Shared {
    std::shared_ptr<const Catalog> catalog = std::make_shared<Catalog>();
    std::shared_ptr<const HeroStates> heroes = std::make_shared<HeroStates>();
    std::map<std::string, Image> decoded;  // pictures waiting for upload
    std::string applied;   // panels::key() of the costume whose choice has just gone into the game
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

// Render thread only.
panels::Session g_session;
bool g_reload_wanted = false;
struct Wanted {
    std::string costume, hero, skin;
};
std::optional<Wanted> g_wanted;  // a click waits for the reload
int g_last_show = -1;
bool g_focus_pending = false;  // focus the first palette as soon as the middle column is enabled
bool g_columns_drawn = false;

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

std::shared_ptr<const HeroStates> compute_heroes(const std::vector<Skin>& skins) {
    auto heroes = std::make_shared<HeroStates>();
    for (const Skin& s : skins) {
        if (heroes->count(s.hero_id)) continue;
        HeroState st = detect_state(skins, s.hero_id, g_paths.asset, *g_cache);
        log_line("state " + s.hero_id + ": " + describe(st));
        heroes->emplace(s.hero_id, st);
    }
    return heroes;
}

void load_job() {
    std::vector<std::string> problems;
    auto catalog = std::make_shared<Catalog>();
    catalog->skins = load_skins(g_paths.skins, &problems, &catalog->kits);
    catalog->costumes = wardrobe::costumes_of(catalog->skins, catalog->kits);
    for (const std::string& p : problems) log_line("skin skipped: " + p);
    log_line("skins loaded: " + std::to_string(catalog->skins.size()) + ", kits " + std::to_string(catalog->kits.size()));
    std::shared_ptr<const HeroStates> heroes = compute_heroes(catalog->skins);
    std::map<std::string, Image> decoded = pictures::read(*catalog, overlay_scale());
    g_cache->save();
    std::lock_guard<std::mutex> lock(g_mutex);
    g_shared.catalog = catalog;
    g_shared.heroes = heroes;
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
    // Pictures are prepared for the window's scale, and it is known only then.
    overlay_wait_ready();
    load_job();
}

void apply_job(const Wanted& w) {
    std::shared_ptr<const Catalog> catalog;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        catalog = g_shared.catalog;
    }
    log_line("choose " + w.hero + " -> " + (w.skin.empty() ? std::string("default") : w.skin));
    ApplyResult r = apply_choice(catalog->skins, w.hero, w.skin, Paths{g_paths.asset, g_paths.skins, g_paths.originals},
                                 *g_cache, [](const std::string& line) { log_line(line); });
    log_line(std::string(r.ok ? "result ok: " : "result failed: ") + r.message);
    std::shared_ptr<const HeroStates> heroes = compute_heroes(catalog->skins);
    g_cache->save();
    std::lock_guard<std::mutex> lock(g_mutex);
    g_shared.heroes = heroes;
    g_shared.status = r.message;
    g_shared.status_ok = r.ok;
    if (r.ok) g_shared.applied = w.costume;
}

// sets: the selected costume has more than one, so the shoulder buttons have something to switch.
std::vector<st::Hint> hints(bool sets) {
    using H = st::Hint;
    if (overlay_keyboard_nav())
        return {{H::Key, "WASD"}, {H::Word, "выбор"}, {H::Key, "Enter"}, {H::Word, "надеть или снять"},
                {H::Key, "Пробел"}, {H::Word, "применить"}, {H::Key, "Esc"}, {H::Word, "закрыть"}};
    if (overlay_gamepad_active()) {
        std::vector<st::Hint> out{{H::PadDown, ""}, {H::Word, "надеть или снять"}, {H::PadLeft, ""}, {H::Word, "применить"}};
        if (sets) out.insert(out.end(), {{H::Key, overlay_sony_pad() ? "L1" : "LB"}, {H::Key, overlay_sony_pad() ? "R1" : "RB"}, {H::Word, "набор"}});
        out.insert(out.end(), {{H::PadRight, ""}, {H::Word, "закрыть"}});
        return out;
    }
    return {{H::Key, "Клик"}, {H::Word, "надеть или снять"}, {H::Key, g_hotkey_name}, {H::Key, "Esc"}, {H::Word, "закрыть"}};
}

void draw_footer(ImDrawList* dl, ImVec2 a, ImVec2 b, const std::string& text, ImU32 dot, ImU32 color, bool sets) {
    float s = overlay_scale(), pad = u(18), cy = std::floor((a.y + b.y) * 0.5f);
    ImFont* font = st::fonts().small;
    std::vector<st::Hint> hs = hints(sets);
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

namespace {

void draw_header(ImDrawList* dl, ImVec2 wp, ImVec2 size, float rounding, bool* open) {
    const st::Fonts& f = st::fonts();
    dl->AddRectFilled(wp, wp + size, st::kHeader, rounding, ImDrawFlags_RoundCornersTop);
    dl->AddLine(wp + ImVec2(0, size.y - 1), wp + ImVec2(size.x, size.y - 1), st::kHairline);
    ImVec2 title_pos = wp + ImVec2(u(18), std::floor((size.y - f.title->FontSize) * 0.5f));
    st::text(dl, f.title, title_pos, st::kText, "Скины");
    st::text(dl, f.small, title_pos + ImVec2(st::text_size(f.title, "Скины").x + u(11), f.title->FontSize - f.small->FontSize - u(2)),
             st::kTextDim, "Mortal Kombat XL");
    float close = u(28);
    ImVec2 cp = wp + ImVec2(size.x - close - u(12), std::floor((size.y - close) * 0.5f));
    ImGui::SetCursorScreenPos(cp);
    if (ImGui::InvisibleButton("close", ImVec2(close, close))) *open = false;
    bool hovered = ImGui::IsItemHovered();
    if (hovered) dl->AddRectFilled(cp, cp + ImVec2(close, close), st::kBorder, u(6));
    st::cross(dl, cp + ImVec2(close, close) * 0.5f, u(5), hovered ? st::kText : st::kTextDim, u(1.6f));
}

// Returns whether the selected costume has more than one set.
bool draw_columns(const Catalog& catalog, const HeroStates& heroes, ImVec2 a, ImVec2 size, bool locked) {
    float costumes_w = u(panels::kCostumesWidth), wardrobe_w = u(panels::kWardrobeWidth);
    auto column = [&](const char* id, float x, float w, ImVec2 padding, ImU32 bg, ImGuiWindowFlags flags = 0) {
        ImGui::SetCursorScreenPos(a + ImVec2(x, 0));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, padding);
        ImGui::PushStyleColor(ImGuiCol_ChildBg, bg);
        ImGui::BeginChild(id, ImVec2(w, size.y), ImGuiChildFlags_AlwaysUseWindowPadding, flags);
        ImGui::PopStyleColor();
        ImGui::PopStyleVar();
    };
    column("costumes", 0, costumes_w, ImVec2(u(9), u(13)), st::kCostumes);
    nav::in_column();
    auto selected = [&] {
        return std::find_if(catalog.costumes.begin(), catalog.costumes.end(),
                            [](const wardrobe::Costume& c) { return panels::key(c) == g_session.costume; });
    };
    if (selected() == catalog.costumes.end()) g_session.costume = panels::key(catalog.costumes.front());
    std::string was = g_session.costume;
    panels::draw_costumes(catalog, heroes, g_session);
    ImGui::EndChild();
    const wardrobe::Costume& costume = *selected();
    panels::Dressing d = panels::dressing(catalog, heroes, costume, g_session, locked);

    column("wardrobe", costumes_w + 1, wardrobe_w, ImVec2(u(16), u(13)), st::kSkins);
    nav::in_column();
    if (g_session.costume != was) ImGui::SetScrollY(0);
    if (g_focus_pending && !locked) nav::focus_target();
    panels::draw_wardrobe(d, g_session);
    ImGui::EndChild();

    float x = costumes_w + wardrobe_w + 1;
    column("fighter", x, size.x - x, ImVec2(0, 0), st::kWindow, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    bool apply = panels::draw_fighter(d, g_session);
    ImGui::EndChild();
    if (apply) g_wanted = Wanted{panels::key(costume), costume.hero_id,
                                 *wardrobe::skin_of(catalog.skins, costume, d.fitting.chosen())};
    return costume.tabs.size() > 1;
}

}  // namespace

void ui_draw() {
    std::shared_ptr<const Catalog> catalog;
    std::shared_ptr<const HeroStates> heroes;
    std::map<std::string, Image> decoded;
    bool busy, quiet, loaded, status_ok;
    std::string busy_text, status, applied;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        catalog = g_shared.catalog;
        heroes = g_shared.heroes;
        decoded.swap(g_shared.decoded);
        applied.swap(g_shared.applied);
        busy = g_shared.busy;
        quiet = g_shared.quiet;
        loaded = g_shared.loaded;
        busy_text = g_shared.busy_text;
        status = g_shared.status;
        status_ok = g_shared.status_ok;
    }
    pictures::keep(decoded);
    if (!applied.empty()) g_session.fittings[applied].applied();

    // Skin folders may change while the game runs, so every opening reads them again. With the hash cache warm it
    // takes a couple of frames, so the cards stay usable meanwhile and a choice applied then goes in right after it.
    bool opened = overlay_show_count() != g_last_show;
    g_last_show = overlay_show_count();
    if (opened) {
        g_reload_wanted = true;
        g_wanted.reset();
        std::string costume = g_session.costume;
        g_session = panels::Session();
        g_session.costume = costume;
        std::lock_guard<std::mutex> lock(g_mutex);
        g_shared.status.clear();
        status.clear();
    }
    if (g_reload_wanted && !busy && start_job("Считаю…", load_job, true)) {
        g_reload_wanted = false;
        busy = quiet = true;
    }
    // What is applied is settled: a click made while it waits for the reload would be lost.
    bool locked = (busy && !quiet) || g_wanted;

    // A click on the header or the fighter takes the focus off the columns; the next gamepad press brings it back to
    // the first palette.
    bool appearing = opened || (overlay_gamepad_active() && g_columns_drawn && !nav::columns_focused());
    if (appearing) {
        if (opened && locked) log_line("window focus waits for: " + busy_text);
        g_focus_pending = true;
        ImGui::SetNextWindowFocus();
        if (overlay_gamepad_active()) ImGui::SetNavCursorVisible(true);
    }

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
    g_columns_drawn = false;
    bool sets = false;
    if (shown) {
        // Everything is inset by the window's 1 px border, which ImGui has already drawn.
        ImVec2 wp = ImGui::GetWindowPos() + ImVec2(1, 1), ws = ImGui::GetWindowSize() - ImVec2(2, 2);
        float header = u(50), footer = u(39), body = ws.y - header - footer;
        float round = ImGui::GetStyle().WindowRounding - 1;
        ImDrawList* dl = ImGui::GetWindowDrawList();
        draw_header(dl, wp, ImVec2(ws.x, header), round, &open);

        ImVec2 bp = wp + ImVec2(0, header);
        if (catalog->costumes.empty()) {
            ImFont* font = st::fonts().body;
            const char* text = loaded ? "Скинов пока нет — положите папки скинов в Skins рядом с игрой." : "Считаю…";
            st::text(dl, font, ImFloor(bp + (ImVec2(ws.x, body) - st::text_size(font, text)) * 0.5f), st::kTextDim, text);
        } else {
            g_columns_drawn = true;
            sets = draw_columns(*catalog, *heroes, bp, ImVec2(ws.x, body), locked);
        }

        ImVec2 f0 = wp + ImVec2(0, ws.y - footer), f1 = wp + ws;
        dl->AddRectFilled(f0, f1, st::kFooter, round, ImDrawFlags_RoundCornersBottom);
        dl->AddLine(f0, ImVec2(f1.x, f0.y), st::kHairline);
        if (locked)
            draw_footer(dl, f0, f1, busy_text, st::kLabel, st::kTextDim, sets);
        else
            draw_footer(dl, f0, f1, status, status_ok ? st::kOk : st::kError, status_ok ? st::kTextSoft : st::kError, sets);
    }
    ImGui::End();
    if (g_wanted && !busy) {
        Wanted w = *g_wanted;
        if (start_job("Применяю…", [w] { apply_job(w); })) g_wanted.reset();
    }
    if (!locked) g_focus_pending = false;
    if (!open) overlay_set_visible(false);
}
