#include "textures.h"

#include <algorithm>

#include "fsutil.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stb/stb_image.h"
#pragma GCC diagnostic pop

bool decode_image(const std::filesystem::path& file, Image* out) {
    std::vector<uint8_t> data;
    std::string error;
    if (!read_file(file, &data, &error) || data.empty()) return false;
    int w = 0, h = 0, channels = 0;
    unsigned char* pixels = stbi_load_from_memory(data.data(), static_cast<int>(data.size()), &w, &h, &channels, 4);
    if (!pixels) return false;
    bool ok = w > 0 && h > 0 && w <= 8192 && h <= 8192;
    if (ok) {
        out->width = w;
        out->height = h;
        out->rgba.assign(pixels, pixels + static_cast<size_t>(w) * h * 4);
    }
    stbi_image_free(pixels);
    return ok;
}

void shrink(Image* image, int width, int height) {
    while (image->width / 2 >= width && image->height / 2 >= height) {
        int w = image->width / 2, h = image->height / 2;
        std::vector<uint8_t> out(static_cast<size_t>(w) * h * 4);
        const uint8_t* src = image->rgba.data();
        size_t stride = static_cast<size_t>(image->width) * 4;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < 4; ++c) {
                    const uint8_t* p = src + (2 * y) * stride + (2 * x) * 4 + c;
                    out[(static_cast<size_t>(y) * w + x) * 4 + c] = static_cast<uint8_t>((p[0] + p[4] + p[stride] + p[stride + 4] + 2) / 4);
                }
        image->width = w;
        image->height = h;
        image->rgba = std::move(out);
    }
}

void keep_left_half(Image* image) {
    int w = image->width / 2;
    if (w == 0) return;
    size_t row = static_cast<size_t>(w) * 4, stride = static_cast<size_t>(image->width) * 4;
    for (int y = 1; y < image->height; ++y)
        std::copy_n(image->rgba.begin() + y * stride, row, image->rgba.begin() + y * row);
    image->width = w;
    image->rgba.resize(row * image->height);
}

Texture upload_texture(ID3D11Device* device, const Image& image) {
    Texture t;
    if (!device || image.rgba.empty()) return t;
    D3D11_TEXTURE2D_DESC desc = {};
    desc.Width = image.width;
    desc.Height = image.height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init = {image.rgba.data(), static_cast<UINT>(image.width * 4), 0};
    ID3D11Texture2D* tex = nullptr;
    if (FAILED(device->CreateTexture2D(&desc, &init, &tex))) return t;
    ID3D11ShaderResourceView* srv = nullptr;
    HRESULT hr = device->CreateShaderResourceView(tex, nullptr, &srv);
    tex->Release();
    if (FAILED(hr)) return t;
    t.id = (ImTextureID)(uintptr_t)srv;
    t.width = image.width;
    t.height = image.height;
    return t;
}
