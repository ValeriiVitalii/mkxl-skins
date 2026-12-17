#define IMGUI_DEFINE_MATH_OPERATORS
#include "panels.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "imgui_internal.h"
#include "nav.h"
#include "pictures.h"
#include "style.h"

namespace fs = std::filesystem;
namespace st = style;

using wardrobe::Costume;
using wardrobe::Outfit;
using wardrobe::Tab;

namespace panels {

float u(float units) { return std::round(units * overlay_scale()); }
ImU32 col(ImU32 color) { return ImGui::GetColorU32(color); }
std::string key(const Costume& costume) { return costume.hero_id + "/" + costume.id; }

namespace {

constexpr float kRound = 8;
// Heights at scale 1: a palette's card with the fighter on it, a palette's plate without a picture, and the range an
// item's card keeps to.
constexpr float kPaletteCard = 200, kPalettePlate = 49, kCardMin = 100, kCardMax = 130;

// ImGui keeps its focus on an item while the mouse is in use too (the last one clicked, or the first palette after
// the window opens); the window follows it only while the gamepad or the keyboard drives it.
bool focused_item() { return overlay_gamepad_active() && nav::focused(); }

Controls g_controls;

// The core keeps one state per hero. A skin belongs to one costume, so with a skin applied the hero's other
// costumes are as the game ships them. Files changed by hand cannot be told apart by costume.
HeroState state_of(const Costume& c, const Catalog& catalog, const HeroStates& heroes) {
    auto it = heroes.find(c.hero_id);
    if (it == heroes.end() || it->second.kind != HeroStateKind::Skin) return it == heroes.end() ? HeroState{HeroStateKind::Default, ""} : it->second;
    for (const Skin& s : catalog.skins)
        if (s.id == it->second.skin_id && s.hero_id == c.hero_id && s.costume == c.id) return it->second;
    return {HeroStateKind::Default, ""};
}

const Skin* skin_by_id(const Catalog& catalog, const std::string& id) {
    for (const Skin& s : catalog.skins)
        if (!id.empty() && s.id == id) return &s;
    return nullptr;
}

std::string count_text(size_t n, size_t of) { return std::to_string(n) + " из " + std::to_string(of); }

void label(ImVec2 p, const char* text) { st::text(ImGui::GetWindowDrawList(), st::fonts().small, p, st::kLabel, text); }

// Where a button of the middle column stands in its row: nothing the gamepad reaches is to the left of it, to the
// right of it.
struct Row {
    bool first, last;
};

struct Button {
    ImVec2 a, b;
    bool clicked, hovered, focused;
};

// A button the gamepad can reach, at its place in the middle column.
Button button(const char* id, ImVec2 a, ImVec2 size, Row row, hints::Under what, bool target = false) {
    ImGui::SetCursorScreenPos(a);
    Button r{a, a + size, false, false, false};
    r.clicked = ImGui::InvisibleButton(id, size, ImGuiButtonFlags_EnableNav);
    nav::after_button(row.first, row.last, target);
    r.hovered = ImGui::IsItemHovered() && !overlay_gamepad_active();
    r.focused = focused_item();
    if (r.focused) g_controls.under = what;
    return r;
}

// The edge of a tab or a palette, drawn over what is inside.
void frame(const Button& r, bool chosen) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (chosen)
        dl->AddRect(r.a, r.b, col(st::kAccent), u(kRound), 0, u(2));
    else
        dl->AddRect(r.a, r.b, col(r.hovered ? st::kTextDim : st::kBorder), u(kRound));
    if (r.focused) st::focus_ring(dl, r.a, r.b, u(kRound), overlay_scale());
}

// row is null for a button the gamepad does not reach.
bool small_button(const char* text, ImVec2 a, ImVec2 size, bool idle, const Row* row) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImFont* f = st::fonts().small;
    Button r;
    if (row) {
        r = button(text, a, size, *row, hints::Under::Button);
    } else {
        ImGui::SetCursorScreenPos(a);
        bool clicked = ImGui::InvisibleButton(text, size);
        r = {a, a + size, clicked, ImGui::IsItemHovered(), false};
    }
    dl->AddRectFilled(r.a, r.b, col(st::kRaised), u(6));
    dl->AddRect(r.a, r.b, col(r.hovered && !idle ? st::kTextDim : st::kBorder), u(6));
    st::text(dl, f, ImFloor(r.a + (size - st::text_size(f, text)) * 0.5f), idle ? st::kLabel : r.hovered ? st::kText : st::kTextSoft, text);
    if (r.focused) st::focus_ring(dl, r.a, r.b, u(6), overlay_scale());
    return r.clicked && !idle;
}

ImVec2 small_size(const char* text) { return ImVec2(st::text_size(st::fonts().small, text).x + u(20), u(24)); }

// Up to two lines broken between words, otherwise one line cut short: ImGui would break a long word anywhere.
std::string two_lines(ImFont* font, const std::string& text, float width) {
    bool fits = st::text_size(font, text, width).y <= 2 * font->FontSize + 1;
    for (size_t a = 0, b = 0; fits && a < text.size(); a = b + 1) {
        b = std::min(text.find(' ', a), text.size());
        fits = st::text_size(font, text.substr(a, b - a)).x <= width;
    }
    return fits ? text : st::fit_text(font, text, width);
}

// Buttons of one size in rows.
struct Grid {
    ImVec2 origin, cell;
    float gap;
    int columns;
    ImVec2 at(size_t i) const { return origin + ImVec2((i % columns) * (cell.x + gap), (i / columns) * (cell.y + gap)); }
    Row row(size_t i, size_t n) const { return {i % columns == 0, i % columns == static_cast<size_t>(columns) - 1 || i + 1 == n}; }
    static int rows(size_t n, int columns) { return (static_cast<int>(n) + columns - 1) / columns; }
    float height(size_t n) const { return rows(n, columns) * (cell.y + gap) - gap; }
};

void no_picture(ImDrawList* dl, ImVec2 a, ImVec2 b) {
    dl->AddRectFilled(a, b, col(st::kWindow), u(kRound), ImDrawFlags_RoundCornersTop);
    ImVec2 mid = (a + b) * 0.5f;
    dl->AddLine(mid - ImVec2(u(7), 0), mid + ImVec2(u(7), 0), col(st::kLabel), u(2));
}

std::string worn_text(const Dressing& d, const Tab& tab) {
    return tab.whole ? "целиком" : count_text(d.fitting.worn_in(tab).size(), tab.items.size());
}

// "5 из 6" and the green dot of the set that is in the game.
void worn_line(const Dressing& d, const Tab& tab, ImVec2 p) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    std::string sub = worn_text(d, tab);
    st::text(dl, f.small, p, st::kTextDim, sub);
    if (!d.modified && !d.game.worn.empty() && d.game.tab == tab.id)
        dl->AddCircleFilled(p + ImVec2(st::text_size(f.small, sub).x + u(11), f.small->FontSize * 0.5f), u(4), col(st::kOk));
}

void draw_tabs(Dressing& d, const Grid& g) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    size_t n = d.costume.tabs.size();
    for (size_t i = 0; i < n; ++i) {
        const Tab& tab = d.costume.tabs[i];
        ImGui::PushID(static_cast<int>(i));
        Button r = button("tab", g.at(i), g.cell, g.row(i, n), hints::Under::Tab);
        ImGui::PopID();
        dl->AddRectFilled(r.a, r.b, col(st::kRaised), u(kRound));
        frame(r, tab.id == d.fitting.chosen().tab);
        float pad = u(10);
        st::text(dl, f.body, r.a + ImVec2(pad, u(6)), st::kText, st::fit_text(f.body, tab.title, g.cell.x - 2 * pad));
        worn_line(d, tab, r.a + ImVec2(pad, u(7) + f.body->FontSize));
        if (r.clicked) d.fitting.take_tab(tab);
    }
}

// The line above the cards: the set's name and how much of it is worn, or with several sets a heading under their
// tabs; and the buttons that put on or take off all of it.
void draw_set_line(Dressing& d, const Tab& tab, ImVec2 a, float w, bool tabs) {
    const st::Fonts& f = st::fonts();
    float h = u(24), right = a.x + w;
    if (!tab.whole) {
        // Both stay in place whatever is worn: the gamepad's focus would be lost with a button that goes away.
        size_t n = d.fitting.chosen().worn.size();
        ImVec2 off = small_size("Снять всё"), on = small_size("Надеть всё");
        right -= off.x + u(8) + on.x;
        const Row first{true, false}, last{false, true};
        if (small_button("Надеть всё", ImVec2(right, a.y), on, n == tab.items.size(), &first)) d.fitting.take_all(tab, true);
        if (small_button("Снять всё", ImVec2(right + on.x + u(8), a.y), off, n == 0, &last)) d.fitting.take_all(tab, false);
        right -= u(12);
    }
    if (tabs) {
        label(ImVec2(a.x, a.y + std::floor((h - f.small->FontSize) * 0.5f)), tab.whole ? "СКИН" : "ПРЕДМЕТЫ НАБОРА");
        return;
    }
    float y = a.y + std::floor((h - f.body->FontSize) * 0.5f), gap = u(10);
    std::string title = st::fit_text(f.body, tab.title, right - a.x - gap - st::text_size(f.small, worn_text(d, tab)).x - u(16));
    st::text(ImGui::GetWindowDrawList(), f.body, ImVec2(a.x, y), st::kText, title);
    worn_line(d, tab, ImVec2(a.x + st::text_size(f.body, title).x + gap, y + f.body->FontSize - f.small->FontSize - u(1)));
}

// The shot of the format 1 skin that stands in the tab with this palette.
fs::path shot_of(const Dressing& d, const Tab& tab, const std::string& palette) {
    Outfit whole{tab.id, palette, {tab.items.front().id}};
    const Skin* s = skin_by_id(d.catalog, wardrobe::skin_of(d.catalog.skins, d.costume, whole).value_or(""));
    return !s ? fs::path() : s->preview_both.empty() ? s->preview : s->preview_both;
}

fs::path icon_of(const Dressing& d, const Tab& tab, const KitItem& item) {
    if (tab.whole) return shot_of(d, tab, wardrobe::shown_palette(tab, d.fitting.chosen()).id);
    const ItemArt* a = d.costume.kit->art_of(d.fitting.chosen().palette, tab.id, item.id);
    return a ? a->icon : fs::path();
}

float name_width(const Grid& g) { return g.cell.x - u(18); }

void check(ImDrawList* dl, ImVec2 a, bool on) {
    ImVec2 b = a + ImVec2(u(20), u(20));
    dl->AddRectFilled(a, b, col(on ? st::kAccent : IM_COL32(0x0f, 0x11, 0x15, 0xcc)), u(5));
    if (!on) {
        dl->AddRect(a, b, col(st::kLabel), u(5), 0, std::max(1.0f, u(1.5f)));
        return;
    }
    const ImVec2 mark[] = {a + ImVec2(u(5), u(10)), a + ImVec2(u(8.5f), u(13.5f)), a + ImVec2(u(15), u(6))};
    dl->AddPolyline(mark, 3, col(IM_COL32_WHITE), 0, std::max(1.5f, u(2)));
}

// two: the names take two lines, see draw_items().
void draw_card(Dressing& d, Session& session, const Tab& tab, size_t i, const Grid& g, bool two) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const KitItem& item = tab.items[i];
    ImGui::PushID(static_cast<int>(i));
    Button r = button("item", g.at(i), g.cell, g.row(i, tab.items.size()), hints::Under::Item);
    ImGui::PopID();
    if (r.clicked) d.fitting.take_item(tab, item.id);
    if (r.hovered || r.focused) session.pointed = item.id;
    bool on = d.fitting.chosen().worn.count(item.id) > 0;

    dl->AddRectFilled(r.a, r.b, col(st::kRaised), u(kRound));
    float text_w = name_width(g);
    std::string title = two ? two_lines(f.small, item.title, text_w) : st::fit_text(f.small, item.title, text_w);
    ImVec2 ts = st::text_size(f.small, title, two ? text_w : 0);
    float name_h = two ? 2 * f.small->FontSize + u(13) : f.small->FontSize + u(10);
    ImVec2 pic(r.b.x, r.b.y - name_h);
    if (const Texture* t = pictures::find(icon_of(d, tab, item), on ? pictures::kThumb : pictures::kGray))
        st::picture(dl, *t, r.a, pic, u(kRound), 0, IM_COL32_WHITE, ImDrawFlags_RoundCornersTop);
    else
        no_picture(dl, r.a, pic);
    st::text(dl, f.small, ImVec2(r.a.x + u(9), pic.y + std::floor((name_h - ts.y) * 0.5f)), on ? st::kText : st::kTextDim, title, two ? text_w : 0);
    check(dl, ImVec2(r.b.x - u(26), r.a.y + u(6)), on);
    if (!d.modified && wardrobe::item_changed(d.fitting.chosen(), d.game, item.id)) {
        ImVec2 c = r.a + ImVec2(u(12.5f), u(12.5f));
        dl->AddCircleFilled(c, u(6), col(st::kCostumes));
        dl->AddCircleFilled(c, u(4.5f), col(st::kBannerText));
    }
    bool pointed = session.pointed == item.id;
    dl->AddRect(r.a, r.b, col(pointed ? st::kFocus : st::kBorder), u(kRound), 0, pointed ? u(2) : 1.0f);
    if (r.focused) st::focus_ring(dl, r.a, r.b, u(kRound), overlay_scale());
}

// The cards three in a row, as tall as the room under them allows within kCardMin..kCardMax. More than nine scroll.
// In two rows with room to spare the cards are tall enough for names of two lines, which they all get as soon as one
// name needs them.
void draw_items(Dressing& d, Session& session, const Tab& tab, ImVec2 a, float width, float room) {
    const int columns = 3;
    float gap = u(9);
    size_t n = tab.items.size();
    bool scroll = n > 9;
    int rows = std::clamp(Grid::rows(n, columns), 2, 3);
    float h = std::clamp(std::floor((room - gap * (rows - 1)) / rows), u(kCardMin), u(kCardMax));
    ImVec2 size(width, rows * (h + gap) - gap);
    auto grid = [&](ImVec2 origin, float w) { return Grid{origin, ImVec2(std::floor((w - gap * (columns - 1)) / columns), h), gap, columns}; };
    float name_w = name_width(grid(a, size.x));
    bool two = rows == 2 && h > u(kCardMin) && std::any_of(tab.items.begin(), tab.items.end(), [&](const KitItem& i) { return st::text_size(st::fonts().small, i.title).x > name_w; });
    std::string was = session.pointed;
    session.pointed.clear();
    if (scroll) {
        ImGui::SetCursorScreenPos(a);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        // Flattened: up and down go on from the cards to the buttons above them.
        ImGui::BeginChild("items", size, ImGuiChildFlags_NavFlattened);
        ImGui::PopStyleVar();
        Grid g = grid(ImGui::GetCursorScreenPos(), size.x - ImGui::GetStyle().ScrollbarSize - u(3));
        for (size_t i = 0; i < n; ++i) draw_card(d, session, tab, i, g, two);
        ImGui::EndChild();
    } else {
        Grid g = grid(a, size.x);
        for (size_t i = 0; i < n; ++i) draw_card(d, session, tab, i, g, two);
    }
    // Between two cards the fighter does not turn back and forth.
    if (session.pointed.empty() && !overlay_gamepad_active() && ImGui::IsMouseHoveringRect(a, a + size)) session.pointed = was;
}

void swatch(ImDrawList* dl, ImVec2 center, float radius, const std::array<uint32_t, 3>& colors) {
    const float parts[] = {0, 0.5f, 0.8f, 1};
    auto rgb = [](uint32_t c) { return IM_COL32(c >> 16 & 0xff, c >> 8 & 0xff, c & 0xff, 0xff); };
    dl->AddCircleFilled(center, radius + u(2), col(st::kCostumes));
    for (int i = 0; i < 3; ++i) {
        dl->PathLineTo(center);
        dl->PathArcTo(center, radius, (parts[i] * 2 - 0.5f) * IM_PI, (parts[i + 1] * 2 - 0.5f) * IM_PI);
        dl->PathFillConvex(col(rgb(colors[i])));
    }
}

// Where the fighter stands: the canvas of the kit's pictures fitted into a box. variant and factor tell which of the
// pictures it is drawn with, see pictures::kSmall.
struct Stage {
    ImVec2 origin;
    float scale;
    const char* variant = "";
    int factor = 1;
    ImVec2 at(float x, float y) const { return origin + ImVec2(x, y) * scale; }
};

void draw_layer(const Stage& stage, const Layer& l) {
    if (const Texture* t = pictures::find(l.file, stage.variant)) {
        ImVec2 size(static_cast<float>(t->width * stage.factor), static_cast<float>(t->height * stage.factor));
        ImGui::GetWindowDrawList()->AddImage(t->id, stage.at(l.x, l.y), stage.at(l.x + size.x, l.y + size.y), ImVec2(0, 0), ImVec2(1, 1), col(IM_COL32_WHITE));
    }
}

void draw_outline(const Stage& stage, const Layer& l) {
    const float pad = pictures::kOutlinePad;
    if (const Texture* t = pictures::find(l.file, pictures::kOutline)) {
        ImVec2 a = stage.at(l.x - pad, l.y - pad), b = a + ImVec2(static_cast<float>(t->width), static_cast<float>(t->height)) * stage.scale;
        ImGui::GetWindowDrawList()->AddImage(t->id, a, b, ImVec2(0, 0), ImVec2(1, 1), col(st::kFocus));
    }
}

// The kit's fighter in a palette and the items worn of the tab's set.
void draw_doll(const Kit& kit, const std::string& palette, const Tab& tab, const std::set<std::string>& worn, const Stage& stage, Side side) {
    auto doll = kit.dolls.find(palette);
    if (doll == kit.dolls.end()) return;
    draw_layer(stage, doll->second[side]);
    for (const KitItem& item : tab.items)
        if (const ItemArt* a = worn.count(item.id) ? kit.art_of(palette, tab.id, item.id) : nullptr) draw_layer(stage, a->sides[side]);
}

// The palette's look: the kit's fighter in it and in the items it would be worn with, or the shot of a format 1 skin.
void palette_card(const Dressing& d, const Tab& tab, const KitPalette& p, const Button& r) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    float name_h = 2 * f.small->FontSize + u(12);
    ImVec2 pic(r.b.x, r.b.y - name_h);
    dl->AddRectFilled(r.a, r.b, col(st::kRaised), u(kRound));
    if (!tab.whole) {
        if (const Texture* t = pictures::backdrop())
            dl->AddImageRounded(t->id, r.a, pic, ImVec2(0, 0), ImVec2(1, 1), col(IM_COL32_WHITE), u(kRound), ImDrawFlags_RoundCornersTop);
        const Kit& kit = *d.costume.kit;
        ImVec2 a = r.a + ImVec2(0, u(6)), b = pic - ImVec2(0, u(2));
        float scale = std::min((b.x - a.x) / kit.canvas_w, (b.y - a.y) / kit.canvas_h);
        Stage stage{ImVec2(std::floor((a.x + b.x - kit.canvas_w * scale) * 0.5f), b.y - kit.canvas_h * scale), scale, pictures::kSmall,
                    pictures::small_factor(kit, overlay_scale())};
        draw_doll(kit, p.id, tab, d.fitting.worn_in(tab, p.id), stage, kFront);
    } else if (const Texture* t = pictures::find(shot_of(d, tab, p.id), pictures::kThumb)) {
        st::picture(dl, *t, r.a, pic, u(kRound), 0, IM_COL32_WHITE, ImDrawFlags_RoundCornersTop);
    } else {
        no_picture(dl, r.a, pic);
    }
    float text_w = r.b.x - r.a.x - u(15);
    std::string title = two_lines(f.small, p.title, text_w);
    ImVec2 ts = st::text_size(f.small, title, text_w);
    st::text(dl, f.small, ImVec2(r.a.x + u(9), pic.y + std::floor((name_h - ts.y) * 0.5f)), st::kText, title, text_w);
}

// Without pictures: the palette's colours and its name.
void palette_plate(const KitPalette& p, const Button& r) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(r.a, r.b, col(st::kRaised), u(kRound));
    float x = u(9);
    if (p.colors != std::array<uint32_t, 3>{}) {
        swatch(dl, ImVec2(r.a.x + u(19), (r.a.y + r.b.y) * 0.5f), u(10), p.colors);
        x = u(37);
    }
    float text_w = r.b.x - r.a.x - x - u(5);
    std::string title = p.title;
    if (st::text_size(f.small, title, text_w).y > 3 * f.small->FontSize + 1) title = st::fit_text(f.small, title, text_w);
    ImVec2 ts = st::text_size(f.small, title, text_w);
    st::text(dl, f.small, ImVec2(r.a.x + x, r.a.y + std::floor((r.b.y - r.a.y - ts.y) * 0.5f)), st::kText, title, text_w);
}

// Cards when the tab has pictures for them: the kit's fighter, or a shot of at least one of its format 1 skins.
bool pictured(const Dressing& d, const Tab& tab) {
    if (!tab.whole) return d.costume.kit && !d.costume.kit->dolls.empty();
    return std::any_of(tab.palettes.begin(), tab.palettes.end(), [&](const KitPalette& p) { return !shot_of(d, tab, p.id).empty(); });
}

void draw_palettes(Dressing& d, const Tab& tab, const Grid& g, bool cards) {
    const Outfit& chosen = d.fitting.chosen();
    size_t n = tab.palettes.size();
    for (size_t i = 0; i < n; ++i) {
        const KitPalette& p = tab.palettes[i];
        ImGui::PushID(static_cast<int>(i));
        Button r = button("palette", g.at(i), g.cell, g.row(i, n), hints::Under::Palette, i == 0);
        ImGui::PopID();
        if (cards)
            palette_card(d, tab, p, r);
        else
            palette_plate(p, r);
        frame(r, p.id == chosen.palette && !(tab.whole && chosen.worn.empty()));
        if (r.clicked) d.fitting.take_palette(tab, p.id);
    }
}

void draw_shots(const Skin& s, ImVec2 a, float width) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    std::vector<fs::path> files{s.preview_both};
    if (s.preview_both.empty()) files = {s.preview, s.preview_option};
    if (files.size() == 2 && files[1].empty()) files.pop_back();
    float gap = u(10), w = std::floor((width - gap * (files.size() - 1)) / files.size()), h = files.size() == 2 ? std::floor(w * 1.34f) : u(kShot.y);
    for (size_t i = 0; i < files.size(); ++i) {
        ImVec2 p = a + ImVec2(i * (w + gap), 0), b = p + ImVec2(w, h);
        if (const Texture* t = pictures::find(files[i])) {
            st::picture(dl, *t, p, b, u(kRound), 0.7f, IM_COL32_WHITE);
        } else {
            dl->AddRectFilled(p, b, col(st::kRaised), u(kRound));
            const char* text = "Нет картинки";
            st::text(dl, f.small, ImFloor((p + b - st::text_size(f.small, text)) * 0.5f), st::kLabel, text);
        }
    }
}

// Lines of text one under another; returns where the next one goes.
float caption_line(ImFont* font, ImVec2 p, float width, ImU32 color, const std::string& text) {
    if (text.empty()) return p.y;
    st::text(ImGui::GetWindowDrawList(), font, p, color, text, width);
    return p.y + st::text_size(font, text, width).y + u(5);
}

// A skin is seen only on its costume, so which one to choose in the game stays in sight.
// The hero as the kit of this costume draws them in the game's own colours; null without a kit or its pictures.
const Texture* hero_portrait(const Costume& c) {
    if (!c.kit) return nullptr;
    auto doll = c.kit->dolls.find(kDefaultPalette);
    return doll == c.kit->dolls.end() ? nullptr : pictures::find(doll->second[kFront].file, pictures::kPortrait);
}

void costume_hint(ImVec2 a, ImVec2 b, const std::string& costume) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImFont* font = st::fonts().small;
    dl->AddRectFilled(a, b, st::kRaised, u(6));
    dl->AddRectFilled(ImVec2(a.x, a.y + u(7)), ImVec2(a.x + u(3), b.y - u(7)), st::kAccent, u(2));
    std::string text = st::fit_text(font, "В игре выберите костюм «" + costume + "»", b.x - a.x - u(26));
    st::text(dl, font, ImVec2(a.x + u(14), a.y + std::floor((b.y - a.y - font->FontSize) * 0.5f)), st::kText, text);
}

}  // namespace

Dressing dressing(const Catalog& catalog, const HeroStates& heroes, const Costume& costume, Session& session, bool locked) {
    HeroState state = state_of(costume, catalog, heroes);
    const Skin* skin = state.kind == HeroStateKind::Skin ? skin_by_id(catalog, state.skin_id) : nullptr;
    Dressing d{catalog, costume, session.fittings[key(costume)], wardrobe::outfit_of(costume, skin), skin ? skin->id : "",
               state.kind == HeroStateKind::Modified, locked};
    d.fitting.follow(costume, d.game);
    return d;
}

void draw_costumes(const Catalog& catalog, const HeroStates& heroes, Session& session) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    label(ImGui::GetCursorScreenPos() + ImVec2(u(9), 0), "ГЕРОЙ И КОСТЮМ");
    ImGui::Dummy(ImVec2(1, f.small->FontSize + u(5)));
    std::string hero;
    for (const Costume& c : catalog.costumes) {
        float width = ImGui::GetContentRegionAvail().x;
        if (c.hero_id != hero) {
            hero = c.hero_id;
            ImVec2 p = ImGui::GetCursorScreenPos();
            float side = u(kPortrait), x = u(9);
            ImGui::Dummy(ImVec2(width, side + u(8)));
            if (const Texture* t = hero_portrait(c)) {
                ImVec2 a = p + ImVec2(x, u(5));
                dl->AddCircleFilled(a + ImVec2(side, side) * 0.5f, side * 0.5f, st::kRaised);
                dl->AddImageRounded(t->id, a, a + ImVec2(side, side), ImVec2(0, 0), ImVec2(1, 1), IM_COL32_WHITE, side * 0.5f);
                x += side + u(8);
            }
            st::text(dl, f.body, p + ImVec2(x, u(5) + std::floor((side - f.body->FontSize) * 0.5f)), st::kTextSoft,
                     st::fit_text(f.body, c.hero_title, width - x - u(3)));
        }
        HeroState state = state_of(c, catalog, heroes);
        std::string palette = "Без скина", set;
        if (state.kind == HeroStateKind::Modified) palette = "изменён вручную";
        if (const Skin* s = state.kind == HeroStateKind::Skin ? skin_by_id(catalog, state.skin_id) : nullptr) {
            palette = s->palette_title;
            const Tab* tab = wardrobe::tab_of(c, wardrobe::outfit_of(c, s).tab);
            set = s->set.empty() ? s->kit.empty() ? "" : "Без предметов" : s->set_title;
            if (tab && !tab->whole && !s->items.empty() && s->items.size() < tab->items.size())
                set += ", " + count_text(s->items.size(), tab->items.size());
        }

        float indent = u(7), pad = u(11);
        ImVec2 p = ImGui::GetCursorScreenPos() + ImVec2(indent, 0);
        ImVec2 size(width - indent, f.body->FontSize + 2 * f.small->FontSize + u(18));
        ImGui::SetCursorScreenPos(p);
        std::string id = key(c);
        bool clicked = ImGui::InvisibleButton(id.c_str(), size, ImGuiButtonFlags_EnableNav);
        bool focused = focused_item();
        if (focused) g_controls.under = hints::Under::Costume;
        if (clicked || focused) session.costume = id;
        bool selected = session.costume == id;
        if (selected) nav::after_selected_costume();
        if (selected) {
            dl->AddRectFilled(p, p + size, st::kRaised, u(kRound));
            dl->AddRectFilled(p + ImVec2(0, u(9)), p + ImVec2(u(3), size.y - u(9)), st::kAccent, u(2));
        } else if (ImGui::IsItemHovered()) {
            dl->AddRectFilled(p, p + size, st::kHover, u(kRound));
        }
        // The row keeps its height: otherwise the list would jump when a set is put on.
        float text_w = size.x - pad - u(6), y = u(6) + (set.empty() ? std::round((f.small->FontSize + u(2)) / 2) : 0);
        st::text(dl, f.body, p + ImVec2(pad, y), st::kText, st::fit_text(f.body, c.title, text_w));
        st::text(dl, f.small, p + ImVec2(pad, y + f.body->FontSize + u(2)), st::kTextDim, st::fit_text(f.small, palette, text_w));
        st::text(dl, f.small, p + ImVec2(pad, y + f.body->FontSize + f.small->FontSize + u(4)), st::kTextDim, st::fit_text(f.small, set, text_w));
        if (focused) st::focus_ring(dl, p, p + size, u(kRound), overlay_scale());
    }
}

void draw_wardrobe(Dressing& d, Session& session) {
    const st::Fonts& f = st::fonts();
    const std::vector<Tab>& tabs = d.costume.tabs;
    ImGui::BeginDisabled(d.locked);
    int step = ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) - ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false);
    if (step && !d.locked) {
        size_t i = wardrobe::tab_of(d.costume, d.fitting.chosen().tab) - tabs.data();
        d.fitting.take_tab(tabs[(i + tabs.size() + step) % tabs.size()]);
    }

    ImVec2 o = ImGui::GetCursorScreenPos(), avail = ImGui::GetContentRegionAvail();
    float w = avail.x, line = f.small->FontSize, y = o.y;
    const Tab& tab = *wardrobe::tab_of(d.costume, d.fitting.chosen().tab);

    label(ImVec2(o.x, y), "РАСЦВЕТКА КОСТЮМА");
    if (!tab.whole) {
        const char* any = "для любого набора";
        label(ImVec2(o.x + w - st::text_size(f.small, any).x, y), any);
    }
    y += line + u(7);
    // Four palettes stand in one row, any other number in rows of three: four in a row are too narrow for names and
    // for the scroll bar of a column that has more.
    int across = tab.palettes.size() == 4 ? 4 : 3;
    bool cards = pictured(d, tab);
    Grid palettes{ImVec2(o.x, y), ImVec2(std::floor((w - u(9) * (across - 1)) / across), u(cards ? kPaletteCard : kPalettePlate)), u(9), across};
    draw_palettes(d, tab, palettes, cards);
    y += palettes.height(tab.palettes.size()) + u(13);

    if (tabs.size() > 1) {
        label(ImVec2(o.x, y), "НАБОР");
        y += line + u(7);
        across = std::min<int>(3, static_cast<int>(tabs.size()));
        Grid tab_grid{ImVec2(o.x, y), ImVec2(std::floor((w - u(8) * (across - 1)) / across), f.body->FontSize + line + u(15)), u(8), across};
        draw_tabs(d, tab_grid);
        y += tab_grid.height(tabs.size()) + u(13);
    }
    draw_set_line(d, tab, ImVec2(o.x, y), w, tabs.size() > 1);
    y += u(24) + u(8);
    // With many sets or palettes the cards keep a usable height and the column scrolls.
    draw_items(d, session, tab, ImVec2(o.x, y), w, o.y + avail.y - y);
    ImGui::EndDisabled();
}

bool draw_fighter(Dressing& d, Session& session) {
    const st::Fonts& f = st::fonts();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImVec2 o = ImGui::GetWindowPos(), size = ImGui::GetWindowSize(), end = o + size;
    if (const Texture* t = pictures::backdrop()) dl->AddImage(t->id, o, end);
    dl->AddLine(o, ImVec2(o.x, end.y), st::kHairline);

    const Tab& tab = *wardrobe::tab_of(d.costume, d.fitting.chosen().tab);
    const Outfit& chosen = d.fitting.chosen();
    const KitPalette& palette = wardrobe::shown_palette(tab, chosen);
    const KitItem* item = nullptr;
    for (const KitItem& i : tab.items)
        if (!tab.whole && i.id == session.pointed) item = &i;
    float pad = u(16), left = o.x + pad, cap_w = u(126);
    // From the bottom up: the button, the costume to choose in the game, the fighter.
    ImVec2 bs(u(150), u(40)), bp(end.x - pad - bs.x, end.y - u(14) - bs.y);
    float hint_y = bp.y - u(10) - u(30), bottom = hint_y - u(6);

    if (tab.whole) {
        float y = caption_line(f.body, ImVec2(left, o.y + u(15)), size.x - 2 * pad, st::kText, tab.title);
        y = caption_line(f.small, ImVec2(left, y), size.x - 2 * pad, st::kTextSoft, chosen.worn.empty() ? "Снят" : palette.title == tab.title ? "" : palette.title);
        Outfit shown{tab.id, palette.id, {tab.items.front().id}};
        if (const Skin* s = skin_by_id(d.catalog, wardrobe::skin_of(d.catalog.skins, d.costume, shown).value_or("")))
            draw_shots(*s, ImVec2(left, y + u(8)), size.x - 2 * pad);
    } else {
        const Kit& kit = *d.costume.kit;
        Side side = session.side;
        const ItemArt* art = item ? kit.art_of(chosen.palette, tab.id, item->id) : nullptr;
        if (art) {
            Side other = side == kFront ? kBack : kFront;
            if (art->sides[side].file.empty() && !art->sides[other].file.empty()) side = other;
        }
        float x = o.x + u(74), top = o.y + u(10);
        if (kit.canvas_w > 0 && kit.canvas_h > 0) {
            Stage stage{ImVec2(x, top), std::min((end.x - u(10) - x) / kit.canvas_w, (bottom - top) / kit.canvas_h)};
            draw_doll(kit, chosen.palette, tab, chosen.worn, stage, side);
            // A worn item is outlined over itself, one taken off is only its outline.
            if (art) draw_outline(stage, art->sides[side]);
        }

        bool on = item && chosen.worn.count(item->id);
        float y = caption_line(f.body, ImVec2(left, o.y + u(15)), cap_w, st::kText, item ? item->title : d.costume.hero_title);
        y = caption_line(f.small, ImVec2(left, y), cap_w, st::kTextSoft, item ? item->note : chosen.worn.empty() ? "Без предметов" : tab.title);
        caption_line(f.small, ImVec2(left, y), cap_w, on ? st::kOk : item ? st::kTextDim : st::kTextSoft, item ? on ? "Надето" : "Снято" : palette.title);

        ImVec2 back = small_size("Сзади"), front = small_size("Спереди");
        ImVec2 p(left, bottom - 2 * u(24) - u(6));
        for (Side s : {kFront, kBack}) {
            ImVec2 sz(std::max(front.x, back.x), u(24));
            if (small_button(s == kFront ? "Спереди" : "Сзади", p, sz, false, nullptr)) session.side = s;
            if (s == side) dl->AddRect(p, p + sz, st::kTextSoft, u(6), 0, std::max(1.0f, u(1.5f)));
            p.y += u(30);
        }
    }
    // A format 1 skin whose costume is not known has no name for it.
    if (!d.costume.id.empty()) costume_hint(ImVec2(left, hint_y), ImVec2(end.x - pad, hint_y + u(30)), d.costume.title);

    std::optional<std::string> skin = wardrobe::skin_of(d.catalog.skins, d.costume, chosen);
    bool same = skin && !d.modified && *skin == d.game_skin;
    std::string text = d.modified       ? "Файлы героя изменены не через переключатель"
                       : !d.fitting.note().empty() ? d.fitting.note()
                       : !skin          ? "Такого сочетания в папке скина нет"
                       : same           ? "Сейчас в игре"
                                        : wardrobe::changes_text(tab, chosen, d.game);
    float text_w = bp.x - left - u(12);
    if (st::text_size(f.small, text, text_w).y > 3 * f.small->FontSize + 1) text = st::fit_text(f.small, text, 2.5f * text_w);
    ImVec2 ts = st::text_size(f.small, text, text_w);
    st::text(dl, f.small, ImVec2(left, bp.y + std::floor((bs.y - ts.y) * 0.5f)), same && d.fitting.note().empty() ? st::kTextDim : st::kBannerText, text, text_w);

    bool ready = skin && !same && !d.locked;
    ImGui::SetCursorScreenPos(bp);
    ImGui::BeginDisabled(!ready);
    bool clicked = ImGui::InvisibleButton("apply", bs, ImGuiButtonFlags_EnableNav);
    nav::after_apply(ready);
    bool hovered = ImGui::IsItemHovered() && !overlay_gamepad_active(), focused = focused_item();
    ImGui::EndDisabled();
    const char* caption = same ? "Уже в игре" : "Применить";
    dl->AddRectFilled(bp, bp + bs, !ready ? st::kRaised : hovered ? st::kAccentHover : st::kAccent, u(kRound));
    st::text(dl, f.body, ImFloor(bp + (bs - st::text_size(f.body, caption)) * 0.5f), ready ? IM_COL32_WHITE : st::kTextDim, caption);
    if (focused) st::focus_ring(dl, bp, bp + bs, u(kRound), overlay_scale());
    if (focused) g_controls.under = hints::Under::Apply;
    g_controls.ready = ready;
    return ready && (clicked || ImGui::IsKeyPressed(kPadApply, false));
}

Controls take_controls() { return std::exchange(g_controls, Controls()); }

}  // namespace panels
