#define IMGUI_DEFINE_MATH_OPERATORS
#include "style.h"

#include <algorithm>
#include <cmath>

#include "font_roboto.h"
#include "imgui_internal.h"

namespace style {

namespace {

Fonts g_fonts;

// Latin, Cyrillic and punctuation such as — … « ». Anything else in a skin's title is drawn as "?": Roboto has
// no geometric shapes or arrows, so marks like dots and crosses are drawn as shapes, not typed.
const ImWchar kGlyphs[] = {0x0020, 0x00FF, 0x0400, 0x052F, 0x2000, 0x206F, 0};

ImVec2 pad_of_key(float scale) { return ImVec2(std::round(6 * scale), std::round(2 * scale)); }
float pad_icon(float scale) { return std::round(18 * scale); }

float hint_width(const Hint& h, float scale) {
    switch (h.kind) {
        case Hint::Key: return text_size(g_fonts.small, h.text).x + 2 * pad_of_key(scale).x;
        case Hint::Word: return text_size(g_fonts.small, h.text).x;
        default: return pad_icon(scale);
    }
}

// The gap after a hint: key caps of one action sit close together, a word ends its action.
float hint_gap(const Hint& h, float scale) { return std::round((h.kind == Hint::Word ? 14 : 6) * scale); }

}  // namespace

const Fonts& fonts() { return g_fonts; }

std::string load_fonts(ImGuiIO& io, float scale) {
    // Glyphs sit on whole pixels and are rasterized once: ImGui's default, twice as wide and placed between
    // pixels, comes out soft, and the game's frame is stretched to the screen on top of that.
    ImFontConfig cfg;
    cfg.OversampleH = cfg.OversampleV = 1;
    cfg.PixelSnapH = true;
    auto add = [&](float size) {
        return io.Fonts->AddFontFromMemoryCompressedTTF(roboto_medium_compressed_data, roboto_medium_compressed_size,
                                                        std::round(size * scale), &cfg, kGlyphs);
    };
    g_fonts.body = add(17.0f);
    g_fonts.small = add(14.5f);
    g_fonts.title = add(22.5f);
    return "Roboto Medium (built in)";
}

void apply(float scale) {
    ImGui::StyleColorsDark();
    ImGuiStyle& st = ImGui::GetStyle();
    st.WindowRounding = 13;
    st.WindowBorderSize = 1;
    st.ChildRounding = 0;
    st.ChildBorderSize = 0;
    st.PopupRounding = 9;
    st.ScrollbarSize = 9;
    st.ScrollbarRounding = 5;
    st.ItemSpacing = ImVec2(8, 4);
    st.ScaleAllSizes(scale);
    ImVec4* c = st.Colors;
    c[ImGuiCol_Text] = ImGui::ColorConvertU32ToFloat4(kText);
    c[ImGuiCol_TextDisabled] = ImGui::ColorConvertU32ToFloat4(kTextDim);
    c[ImGuiCol_WindowBg] = ImGui::ColorConvertU32ToFloat4(kWindow);
    c[ImGuiCol_PopupBg] = ImGui::ColorConvertU32ToFloat4(kRaised);
    c[ImGuiCol_Border] = ImGui::ColorConvertU32ToFloat4(kBorder);
    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = ImGui::ColorConvertU32ToFloat4(IM_COL32(0x2f, 0x34, 0x40, 0xff));
    c[ImGuiCol_ScrollbarGrabHovered] = ImGui::ColorConvertU32ToFloat4(IM_COL32(0x3d, 0x43, 0x52, 0xff));
    c[ImGuiCol_ScrollbarGrabActive] = c[ImGuiCol_ScrollbarGrabHovered];
    // The window draws its own focus frame, see focus_ring().
    c[ImGuiCol_NavCursor] = ImVec4(0, 0, 0, 0);
}

ImVec2 text_size(ImFont* font, const std::string& text, float wrap_width) {
    return font->CalcTextSizeA(font->FontSize, FLT_MAX, wrap_width, text.c_str(), text.c_str() + text.size());
}

void text(ImDrawList* dl, ImFont* font, ImVec2 pos, ImU32 color, const std::string& text, float wrap_width) {
    dl->AddText(font, font->FontSize, pos, ImGui::GetColorU32(color), text.c_str(), text.c_str() + text.size(), wrap_width);
}

std::string fit_text(ImFont* font, const std::string& text, float max_width) {
    if (text_size(font, text).x <= max_width) return text;
    const std::string dots = "…";
    size_t n = text.size();
    while (n > 0) {
        do --n;
        while (n > 0 && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80);  // step back over a whole UTF-8 character
        size_t end = n;
        while (end > 0 && text[end - 1] == ' ') --end;
        std::string cut = text.substr(0, end) + dots;
        if (text_size(font, cut).x <= max_width) return cut;
    }
    return dots;
}

void picture(ImDrawList* dl, const Texture& t, ImVec2 a, ImVec2 b, float rounding, float min_kept, ImU32 tint,
             ImDrawFlags corners) {
    ImVec2 box = b - a;
    float box_ratio = box.x / box.y, ratio = static_cast<float>(t.width) / static_cast<float>(t.height);
    float kept = std::min(box_ratio / ratio, ratio / box_ratio);
    ImU32 col = ImGui::GetColorU32(tint);
    if (kept >= min_kept) {
        ImVec2 uv0(0, 0), uv1(1, 1);
        if (ratio > box_ratio) {
            uv0.x = (1 - kept) * 0.5f;
            uv1.x = uv0.x + kept;
        } else {
            // Previews show a standing fighter: the head matters more than the floor.
            uv0.y = (1 - kept) * 0.3f;
            uv1.y = uv0.y + kept;
        }
        dl->AddImageRounded(t.id, a, b, uv0, uv1, col, rounding, corners);
        return;
    }
    dl->AddRectFilled(a, b, ImGui::GetColorU32(IM_COL32(0, 0, 0, 255)), rounding, corners);
    float k = std::min(box.x / t.width, box.y / t.height);
    ImVec2 size(std::floor(t.width * k), std::floor(t.height * k));
    ImVec2 o = a + ImFloor((box - size) * 0.5f);
    dl->AddImageRounded(t.id, o, o + size, ImVec2(0, 0), ImVec2(1, 1), col, rounding, corners);
}

void focus_ring(ImDrawList* dl, ImVec2 a, ImVec2 b, float rounding, float scale) {
    float out = std::round(2 * scale);
    dl->AddRect(a - ImVec2(out, out), b + ImVec2(out, out), kFocus, rounding + out, 0, std::max(2.0f, 2.5f * scale));
}

void cross(ImDrawList* dl, ImVec2 center, float half, ImU32 color, float thickness) {
    dl->AddLine(center - ImVec2(half, half), center + ImVec2(half, half), color, thickness);
    dl->AddLine(center + ImVec2(-half, half), center + ImVec2(half, -half), color, thickness);
}

void warning(ImDrawList* dl, ImVec2 top_left, float size, ImU32 color) {
    ImVec2 top = top_left + ImVec2(size * 0.5f, 0), left = top_left + ImVec2(0, size * 0.9f), right = top_left + ImVec2(size, size * 0.9f);
    dl->AddTriangleFilled(top, left, right, color);
    ImU32 ink = kBannerBg;
    float cx = top.x, w = std::max(1.5f, size * 0.11f);
    dl->AddLine(ImVec2(cx, top_left.y + size * 0.36f), ImVec2(cx, top_left.y + size * 0.62f), ink, w);
    dl->AddCircleFilled(ImVec2(cx, top_left.y + size * 0.76f), w * 0.6f, ink);
}

float hints_width(const std::vector<Hint>& hints, float scale) {
    float w = 0;
    for (size_t i = 0; i < hints.size(); ++i) w += hint_width(hints[i], scale) + (i + 1 < hints.size() ? hint_gap(hints[i], scale) : 0);
    return w;
}

// A face button the way it is printed on the pad: a row of dots lit by place reads as the d-pad.
static void face_button(ImDrawList* dl, ImVec2 c, float r, Hint::Kind kind, float scale, bool sony) {
    const ImU32 kCross = IM_COL32(0x8f, 0xb4, 0xf0, 0xff), kSquare = IM_COL32(0xe0, 0x9c, 0xcb, 0xff);
    const ImU32 kCircle = IM_COL32(0xf0, 0x7f, 0x7a, 0xff), kGreen = IM_COL32(0x8f, 0xd1, 0x6a, 0xff);
    dl->AddCircleFilled(c, r, kKeyBorder);
    dl->AddCircleFilled(c, r - 1, kKeyBg);
    float half = std::round(r * 0.42f), w = std::max(1.5f, 1.6f * scale);
    if (!sony) {
        const char* letter = kind == Hint::PadDown ? "A" : kind == Hint::PadLeft ? "X" : "B";
        ImFont* font = g_fonts.small;
        ImVec2 size = text_size(font, letter);
        text(dl, font, ImFloor(c - size * 0.5f), kind == Hint::PadDown ? kGreen : kind == Hint::PadLeft ? kCross : kCircle, letter);
    } else if (kind == Hint::PadDown) {
        cross(dl, c, half, kCross, w);
    } else if (kind == Hint::PadLeft) {
        dl->AddRect(c - ImVec2(half, half), c + ImVec2(half, half), kSquare, 0, 0, w);
    } else {
        dl->AddCircle(c, half + 0.5f * scale, kCircle, 0, w);
    }
}

void draw_hints(ImDrawList* dl, ImVec2 left_center, const std::vector<Hint>& hints, float scale, bool sony) {
    ImFont* font = g_fonts.small;
    float x = std::floor(left_center.x), cy = std::floor(left_center.y), line = font->FontSize;
    for (const Hint& h : hints) {
        float w = hint_width(h, scale);
        if (h.kind == Hint::Key) {
            ImVec2 pad = pad_of_key(scale);
            ImVec2 a(x, cy - std::floor(line * 0.5f) - pad.y), b(x + w, a.y + line + 2 * pad.y);
            dl->AddRectFilled(a, b + ImVec2(0, scale), kKeyBorder, 5 * scale);
            dl->AddRectFilled(a + ImVec2(1, 1), b - ImVec2(1, 1), kKeyBg, 4 * scale);
            text(dl, font, ImVec2(x + pad.x, a.y + pad.y), kTextSoft, h.text);
        } else if (h.kind == Hint::Word) {
            text(dl, font, ImVec2(x, cy - line * 0.5f), kTextDim, h.text);
        } else {
            face_button(dl, ImVec2(x + w * 0.5f, cy), w * 0.5f, h.kind, scale, sony);
        }
        x += w + hint_gap(h, scale);
    }
}

}  // namespace style
