#pragma once

#include <d3d11.h>
#include <dxgi.h>

#include <string>

#include "imgui.h"

void overlay_set_draw(void (*draw)());
void overlay_set_hotkey(int vk);
bool overlay_visible();
void overlay_set_visible(bool visible);
std::string overlay_font();
float overlay_scale();
// For worker threads: returns once the window can be shown, or never will be.
void overlay_wait_ready();
// Valid once the window has been drawn at least once; ui_draw runs only after that.
ID3D11Device* overlay_device();
// True after gamepad or keyboard navigation, false again after the mouse moves: the window shows matching hints.
bool overlay_gamepad_active();
// Of the two, the keyboard (WASD, Enter) was used last.
bool overlay_keyboard_nav();
// The gamepad used last is a PlayStation one: its shoulder buttons go by other names.
bool overlay_sony_pad();

// The gamepad's X or Square, or Space. ImGui opens its own window list on ImGuiKey_GamepadFaceLeft and that cannot be
// turned off, so the press comes under a key no keyboard has.
constexpr ImGuiKey kPadApply = ImGuiKey_F24;

// Grows on every opening. ImGui frames stop while the window is hidden, so ImGui itself never sees it reappear.
int overlay_show_count();

HRESULT overlay_present(IDXGISwapChain* swapchain);
void overlay_before_resize();
