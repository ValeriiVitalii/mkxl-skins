#pragma once

#include <d3d11.h>

#include <cstdint>
#include <filesystem>
#include <vector>

#include "imgui.h"

struct Image {
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;
};

// Decoding is slow enough to stall a frame, so it runs on the worker thread; only the upload needs the device.
bool decode_image(const std::filesystem::path& file, Image* out);

// Halves the picture while it stays at least width x height. The overlay's sampler has no mipmaps, and a picture
// drawn several times smaller than its texture shimmers.
void shrink(Image* image, int width, int height);
// One step of shrink(). An odd last row or column is dropped, so every pixel left covers exactly two by two of the
// picture's own, counted from its top left corner.
void halve(Image* image);

void keep_left_half(Image* image);

struct Texture {
    ImTextureID id = 0;  // ID3D11ShaderResourceView*, what the ImGui DX11 backend expects
    int width = 0, height = 0;
};

Texture upload_texture(ID3D11Device* device, const Image& image);
