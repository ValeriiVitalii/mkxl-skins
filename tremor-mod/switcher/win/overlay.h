#pragma once

#include <d3d11.h>
#include <dxgi.h>

#include <string>

void overlay_set_draw(void (*draw)());
void overlay_set_hotkey(int vk);
bool overlay_visible();
void overlay_set_visible(bool visible);
std::string overlay_font();
float overlay_scale();
// Valid once the window has been drawn at least once; ui_draw runs only after that.
ID3D11Device* overlay_device();
// True after gamepad or keyboard navigation, false again after the mouse moves: the window shows matching hints.
bool overlay_gamepad_active();
// Of the two, the keyboard (WASD, Enter) was used last.
bool overlay_keyboard_nav();

// Grows on every opening. ImGui frames stop while the window is hidden, so ImGui itself never sees it reappear.
int overlay_show_count();

HRESULT overlay_present(IDXGISwapChain* swapchain);
void overlay_before_resize();
