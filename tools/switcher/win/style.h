#pragma once

#include <string>
#include <vector>

#include "imgui.h"
#include "textures.h"

// The look of the switcher window: palette, fonts and the few shapes ImGui has no widget for.
namespace style {

constexpr ImU32 kWindow = IM_COL32(0x15, 0x17, 0x1c, 0xff);
constexpr ImU32 kHeader = IM_COL32(0x13, 0x15, 0x1a, 0xff);
constexpr ImU32 kCostumes = IM_COL32(0x0f, 0x11, 0x15, 0xff);
constexpr ImU32 kSkins = IM_COL32(0x12, 0x14, 0x19, 0xff);
constexpr ImU32 kFooter = kCostumes;
constexpr ImU32 kHairline = IM_COL32(0x23, 0x26, 0x2f, 0xff);
constexpr ImU32 kBorder = IM_COL32(0x2a, 0x2e, 0x38, 0xff);
constexpr ImU32 kRaised = IM_COL32(0x1f, 0x22, 0x2a, 0xff);  // selected line, picture placeholder
constexpr ImU32 kHover = IM_COL32(0x19, 0x1c, 0x23, 0xff);
constexpr ImU32 kText = IM_COL32(0xec, 0xee, 0xf2, 0xff);
constexpr ImU32 kTextSoft = IM_COL32(0xc9, 0xcd, 0xd6, 0xff);
constexpr ImU32 kTextDim = IM_COL32(0x8a, 0x91, 0xa1, 0xff);
constexpr ImU32 kLabel = IM_COL32(0x6f, 0x76, 0x86, 0xff);
constexpr ImU32 kAccent = IM_COL32(0xe0, 0x42, 0x4c, 0xff);
constexpr ImU32 kAccentHover = IM_COL32(0xea, 0x5a, 0x63, 0xff);
constexpr ImU32 kAccentText = IM_COL32(0xf0, 0x62, 0x6b, 0xff);
constexpr ImU32 kFocus = IM_COL32(0xff, 0xff, 0xff, 0xff);
constexpr ImU32 kOk = IM_COL32(0x5f, 0xce, 0x7b, 0xff);
constexpr ImU32 kError = IM_COL32(0xff, 0x8c, 0x59, 0xff);
constexpr ImU32 kBannerBg = IM_COL32(0x3a, 0x2a, 0x10, 0xff);
constexpr ImU32 kBannerBorder = IM_COL32(0x6b, 0x4a, 0x14, 0xff);
constexpr ImU32 kBannerText = IM_COL32(0xf3, 0xc0, 0x63, 0xff);
constexpr ImU32 kKeyBg = IM_COL32(0x20, 0x23, 0x2b, 0xff);
constexpr ImU32 kKeyBorder = IM_COL32(0x3a, 0x3f, 0x4b, 0xff);

struct Fonts {
    ImFont *body = nullptr, *small = nullptr, *title = nullptr;
};
const Fonts& fonts();

// Returns the font's name for the log.
std::string load_fonts(ImGuiIO& io, float scale);
void apply(float scale);

ImVec2 text_size(ImFont* font, const std::string& text, float wrap_width = 0);
void text(ImDrawList* dl, ImFont* font, ImVec2 pos, ImU32 color, const std::string& text, float wrap_width = 0);
// Cut to one line of max_width, with an ellipsis when something was cut.
std::string fit_text(ImFont* font, const std::string& text, float max_width);

// The picture fills the box and is cropped around the fighter. When that would cut off more than 1 - min_kept of
// it (a wide sheet in a tall box), the whole picture is shown on black instead.
void picture(ImDrawList* dl, const Texture& t, ImVec2 a, ImVec2 b, float rounding, float min_kept, ImU32 tint,
             ImDrawFlags corners = 0);

void focus_ring(ImDrawList* dl, ImVec2 a, ImVec2 b, float rounding, float scale);
void cross(ImDrawList* dl, ImVec2 center, float half, ImU32 color, float thickness);
void warning(ImDrawList* dl, ImVec2 top_left, float size, ImU32 color);

// A key cap, the gamepad's face buttons with one of them lit (they are named differently on Xbox and PlayStation
// pads, their places are the same), or a plain word.
struct Hint {
    enum Kind { Key, PadDown, PadRight, PadLeft, Word } kind;
    std::string text;
};
float hints_width(const std::vector<Hint>& hints, float scale);
void draw_hints(ImDrawList* dl, ImVec2 left_center, const std::vector<Hint>& hints, float scale);

}  // namespace style
