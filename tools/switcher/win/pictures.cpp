#include "pictures.h"

#include <algorithm>
#include <cmath>
#include <set>

#include "file_stamps.h"
#include "log.h"
#include "overlay.h"
#include "panels.h"

namespace fs = std::filesystem;

namespace pictures {

const char* const kThumb = "|thumb";
const char* const kGray = "|gray";
const char* const kOutline = "|outline";
const char* const kSmall = "|small";
const char* const kPortrait = "|portrait";

namespace {

const char* const kBackdrop = "|backdrop";

// Worker thread only.
FileStamps g_stamps;
float g_scale = 0;

// Render thread only.
std::map<std::string, Texture> g_textures;

Image gray(Image image) {
    for (size_t i = 0; i + 3 < image.rgba.size(); i += 4) {
        uint8_t* p = &image.rgba[i];
        p[0] = p[1] = p[2] = static_cast<uint8_t>((p[0] * 54 + p[1] * 183 + p[2] * 19) * 72 / 25600);
    }
    return image;
}

// The band of pixels around the opaque ones.
Image outline(const Image& image) {
    const float radius = 3.2f;
    const int reach = static_cast<int>(std::ceil(radius));
    Image out;
    out.width = image.width + 2 * kOutlinePad;
    out.height = image.height + 2 * kOutlinePad;
    out.rgba.assign(static_cast<size_t>(out.width) * out.height * 4, 255);
    auto solid = [&](int x, int y) {
        return x >= 0 && y >= 0 && x < image.width && y < image.height &&
               image.rgba[(static_cast<size_t>(y) * image.width + x) * 4 + 3] >= 128;
    };
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x) {
            int sx = x - kOutlinePad, sy = y - kOutlinePad;
            float nearest = radius + 1;
            if (!solid(sx, sy))
                for (int dy = -reach; dy <= reach; ++dy)
                    for (int dx = -reach; dx <= reach; ++dx)
                        if (solid(sx + dx, sy + dy)) nearest = std::min(nearest, std::sqrt(static_cast<float>(dx * dx + dy * dy)));
            float a = std::clamp(radius + 0.5f - nearest, 0.0f, 1.0f);
            out.rgba[(static_cast<size_t>(y) * out.width + x) * 4 + 3] = solid(sx, sy) ? 0 : static_cast<uint8_t>(a * 255);
        }
    return out;
}

// The layer has no empty margins, so the head is at its top; it stands over the middle of what is opaque there. The
// kits have no picture of the hero alone, and the window is not worth a rebuild of them.
Image portrait(const Image& doll) {
    Image out;
    int side = std::min(doll.width, doll.height * 18 / 100);
    if (side <= 0) return out;
    auto alpha = [&](int x, int y) { return doll.rgba[(static_cast<size_t>(y) * doll.width + x) * 4 + 3]; };
    double sum = 0, weight = 0;
    for (int y = 0; y < side * 6 / 10; ++y)
        for (int x = 0; x < doll.width; ++x) {
            sum += static_cast<double>(alpha(x, y)) * x;
            weight += alpha(x, y);
        }
    int middle = weight > 0 ? static_cast<int>(sum / weight) : doll.width / 2;
    int left = std::clamp(middle - side / 2, 0, doll.width - side);
    out.width = out.height = side;
    for (int y = 0; y < side; ++y) {
        const uint8_t* row = &doll.rgba[(static_cast<size_t>(y) * doll.width + left) * 4];
        out.rgba.insert(out.rgba.end(), row, row + static_cast<size_t>(side) * 4);
    }
    return out;
}

Image make_backdrop() {
    Image out;
    out.width = 91;
    out.height = 138;
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x) {
            float dx = (x / static_cast<float>(out.width) - 0.56f) * 362 / 250, dy = (y / static_cast<float>(out.height) - 0.42f) * 549 / 300;
            float t = std::min(1.0f, std::sqrt(dx * dx + dy * dy));
            auto mix = [&](int a, int b) { return static_cast<uint8_t>(a + (b - a) * t + 0.5f); };
            out.rgba.insert(out.rgba.end(), {mix(0x24, 0x12), mix(0x28, 0x14), mix(0x33, 0x19), 255});
        }
    return out;
}

}  // namespace

int small_factor(const Kit& kit, float scale) {
    if (kit.canvas_w <= 0 || kit.canvas_h <= 0) return 1;
    float drawn = std::min(panels::kPaletteFighter.x / kit.canvas_w, panels::kPaletteFighter.y / kit.canvas_h) * scale;
    int f = 1;
    while (drawn * f * 2 <= 1) f *= 2;
    return f;
}

std::map<std::string, Image> read(const Catalog& catalog, float scale) {
    std::map<std::string, Image> out;
    if (scale != g_scale) {
        g_stamps = FileStamps();
        g_scale = scale;
        out[kBackdrop] = make_backdrop();
    }
    auto open = [&](const fs::path& file, Image* image) {
        if (file.empty() || !g_stamps.changed(file)) return false;
        if (decode_image(file, image)) return true;
        log_line("picture not readable: " + file.u8string());
        return false;
    };
    auto fit = [&](Image* image, ImVec2 box) { shrink(image, static_cast<int>(box.x * scale), static_cast<int>(box.y * scale)); };
    auto card = [&](const fs::path& file, Image image) {
        fit(&image, panels::kCardPicture);
        out[file.u8string() + kGray] = gray(image);
        out[file.u8string() + kThumb] = std::move(image);
    };

    for (const Skin& s : catalog.skins) {
        if (!s.kit.empty()) continue;
        for (const fs::path& file : {s.preview, s.preview_option, s.preview_both}) {
            Image img;
            if (!open(file, &img)) continue;
            Image thumb = img;
            if (file == s.preview_both) keep_left_half(&thumb);  // the middle of it is the empty arena between the fighters
            card(file, std::move(thumb));
            fit(&img, panels::kShot);
            out[file.u8string()] = std::move(img);
        }
    }
    for (const Kit& k : catalog.kits) {
        int factor = small_factor(k, scale);
        auto small = [&](const Layer& l, Image image) {
            for (int f = 1; f < factor; f *= 2) halve(&image);
            out[l.file.u8string() + kSmall] = std::move(image);
        };
        for (const auto& [palette, sides] : k.dolls)
            for (const Layer& l : sides) {
                Image img;
                if (!open(l.file, &img)) continue;
                if (&l == &sides[kFront]) small(l, img);
                if (&l == &sides[kFront] && palette == kDefaultPalette) {
                    Image face = portrait(img);
                    fit(&face, ImVec2(panels::kPortrait, panels::kPortrait));
                    out[l.file.u8string() + kPortrait] = std::move(face);
                }
                out[l.file.u8string()] = std::move(img);
            }
        for (const auto& [palette, sets] : k.art)
            for (const auto& [set, items] : sets)
                for (const auto& [item, art] : items) {
                    Image img;
                    if (open(art.icon, &img)) card(art.icon, std::move(img));
                    for (const Layer& l : art.sides) {
                        if (!open(l.file, &img)) continue;
                        if (&l == &art.sides[kFront]) small(l, img);
                        out[l.file.u8string() + kOutline] = outline(img);
                        out[l.file.u8string()] = std::move(img);
                    }
                }
    }
    return out;
}

void keep(const std::map<std::string, Image>& prepared) {
    for (const auto& [key, img] : prepared) {
        Texture& t = g_textures[key];
        if (t.id) ((ID3D11ShaderResourceView*)(uintptr_t)t.id)->Release();
        t = upload_texture(overlay_device(), img);
    }
}

const Texture* find(const fs::path& file, const char* variant) {
    if (file.empty()) return nullptr;
    auto it = g_textures.find(file.u8string() + variant);
    return it != g_textures.end() && it->second.id ? &it->second : nullptr;
}

const Texture* backdrop() {
    auto it = g_textures.find(kBackdrop);
    return it != g_textures.end() && it->second.id ? &it->second : nullptr;
}

}  // namespace pictures
