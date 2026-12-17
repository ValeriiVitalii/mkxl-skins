#include "overlay.h"

#include <d3d11.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"
#include "dinput_pad.h"
#include "frame_watch.h"
#include "game_keys.h"
#include "log.h"
#include "pad.h"
#include "style.h"
#include "xinput_hook.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

static void (*g_draw)() = nullptr;
static std::atomic<int> g_hotkey{VK_F7};
static std::atomic<bool> g_visible{false};
static bool g_key_down = false;
static bool g_inited = false;
static bool g_failed = false;
static bool g_rtv_failed = false;
static std::string g_font = "none";
static PadToggle g_pad_toggle;
static bool g_pad_active = false;
static bool g_sony_pad = false;
static bool g_keyboard_nav = false;  // the window is driven by WASD and Enter rather than a gamepad
static std::atomic<bool> g_mouse_moved{false};
static std::atomic<int> g_show_count{0};
static int g_key_msg_logs = 0, g_nav_logs = 0, g_logged_show = -1;
static FrameWatch g_frame_watch;
static uint16_t g_nav_last = 0xFFFF;
static std::atomic<float> g_scale{1.0f};
static std::atomic<bool> g_ready{false};

static ID3D11Device* g_device = nullptr;
static ID3D11DeviceContext* g_context = nullptr;
static ID3D11RenderTargetView* g_rtv = nullptr;
static HWND g_hwnd = nullptr;
static WNDPROC g_game_wndproc = nullptr;

// The window procedure runs on the game thread and Present on the render thread; Dear ImGui is not thread-safe,
// so mouse messages are queued here and replayed into ImGui from Present.
struct QueuedMsg {
    HWND hwnd;
    UINT msg;
    WPARAM wparam;
    LPARAM lparam;
};
static std::mutex g_queue_mutex;
static std::vector<QueuedMsg> g_queue;

void overlay_set_draw(void (*draw)()) { g_draw = draw; }
void overlay_set_hotkey(int vk) { g_hotkey = vk; }
bool overlay_visible() { return g_visible; }
std::string overlay_font() { return g_font; }
float overlay_scale() { return g_scale; }
void overlay_wait_ready() {
    while (!g_ready) Sleep(50);
}
ID3D11Device* overlay_device() { return g_device; }
bool overlay_gamepad_active() { return g_pad_active; }
bool overlay_sony_pad() { return g_sony_pad; }
bool overlay_keyboard_nav() { return g_keyboard_nav; }
int overlay_show_count() { return g_show_count; }

void overlay_set_visible(bool visible) {
    if (g_visible.exchange(visible) == visible) return;
    if (visible) ++g_show_count;
    log_line(visible ? "window shown" : "window hidden");
    dinput_log_stats(visible ? "show" : "hide");
}

static bool is_mouse_msg(UINT msg) { return (msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST) || msg == WM_MOUSELEAVE; }

static LRESULT CALLBACK wndproc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (msg == WM_DEVICECHANGE) {
        dinput_devices_changed();
        xinput_devices_changed();
    }
    if (keys_hide_message(msg, wparam)) return 0;
    if (g_visible) {
        if ((msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN) && g_key_msg_logs < 40) {
            ++g_key_msg_logs;
            char line[64];
            std::snprintf(line, sizeof line, "gamepad: key message while open, vk %02x", static_cast<unsigned>(wparam));
            log_line(line);
        }
        if (is_mouse_msg(msg)) {
            if (msg == WM_MOUSEMOVE) g_mouse_moved = true;
            std::lock_guard<std::mutex> lock(g_queue_mutex);
            g_queue.push_back({hwnd, msg, wparam, lparam});
            return 0;
        }
        if (msg == WM_SETCURSOR) return TRUE;
    }
    return CallWindowProcW(g_game_wndproc, hwnd, msg, wparam, lparam);
}

static bool init(IDXGISwapChain* swapchain) {
    if (FAILED(swapchain->GetDevice(__uuidof(ID3D11Device), reinterpret_cast<void**>(&g_device)))) {
        log_line("swapchain has no D3D11 device");
        return false;
    }
    g_device->GetImmediateContext(&g_context);
    DXGI_SWAP_CHAIN_DESC desc;
    swapchain->GetDesc(&desc);
    g_hwnd = desc.OutputWindow;
    char line[160];
    std::snprintf(line, sizeof line, "first Present %ux%u format=%d hwnd=%p", desc.BufferDesc.Width,
                  desc.BufferDesc.Height, static_cast<int>(desc.BufferDesc.Format), static_cast<void*>(g_hwnd));
    log_line(line);

    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.MouseDrawCursor = true;
    // Keyboard navigation stays off: the game reads the keyboard too, arrows would move its menu as well.
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
    g_scale = std::max(1.0f, desc.BufferDesc.Height / 1080.0f);
    g_font = style::load_fonts(io, g_scale);
    style::apply(g_scale);
    if (!ImGui_ImplWin32_Init(g_hwnd)) {
        log_line("ImGui_ImplWin32_Init failed");
        return false;
    }
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    if (!ImGui_ImplDX11_Init(g_device, g_context)) {
        log_line("ImGui_ImplDX11_Init failed");
        return false;
    }
    if (!ImGui_ImplDX11_CreateDeviceObjects()) {
        log_line("ImGui_ImplDX11_CreateDeviceObjects failed (shader compiler?)");
        return false;
    }
    g_game_wndproc = reinterpret_cast<WNDPROC>(
        SetWindowLongPtrW(g_hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&wndproc)));
    std::snprintf(line, sizeof line, "overlay ready scale=%.2f wndproc=%s", overlay_scale(), g_game_wndproc ? "hooked" : "FAILED");
    log_line(line + std::string(" font=") + g_font);
    start_dinput_search(g_hwnd);
    return true;
}

static DXGI_FORMAT view_format(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_R8G8B8A8_TYPELESS: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_TYPELESS: return DXGI_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R10G10B10A2_TYPELESS: return DXGI_FORMAT_R10G10B10A2_UNORM;
        default: return f;
    }
}

static bool create_rtv(IDXGISwapChain* swapchain) {
    ID3D11Texture2D* back = nullptr;
    if (FAILED(swapchain->GetBuffer(0, __uuidof(ID3D11Texture2D), reinterpret_cast<void**>(&back)))) return false;
    D3D11_TEXTURE2D_DESC td;
    back->GetDesc(&td);
    D3D11_RENDER_TARGET_VIEW_DESC rd = {};
    rd.Format = view_format(td.Format);
    rd.ViewDimension = td.SampleDesc.Count > 1 ? D3D11_RTV_DIMENSION_TEXTURE2DMS : D3D11_RTV_DIMENSION_TEXTURE2D;
    HRESULT hr = g_device->CreateRenderTargetView(back, &rd, &g_rtv);
    back->Release();
    if (FAILED(hr) && !g_rtv_failed) {
        g_rtv_failed = true;
        char line[96];
        std::snprintf(line, sizeof line, "CreateRenderTargetView failed hr=0x%08lx format=%d", static_cast<unsigned long>(hr),
                      static_cast<int>(td.Format));
        log_line(line);
    }
    return SUCCEEDED(hr);
}

static void feed_gamepad(const PadFrame& p) {
    ImGuiIO& io = ImGui::GetIO();
    const std::pair<ImGuiKey, uint16_t> buttons[] = {
        {ImGuiKey_GamepadStart, pad::kStart},       {ImGuiKey_GamepadBack, pad::kBack},
        {ImGuiKey_GamepadFaceDown, pad::kA},        {ImGuiKey_GamepadFaceRight, pad::kB},
        {kPadApply, pad::kX},        {ImGuiKey_GamepadFaceUp, pad::kY},
        {ImGuiKey_GamepadDpadUp, pad::kDpadUp},     {ImGuiKey_GamepadDpadDown, pad::kDpadDown},
        {ImGuiKey_GamepadDpadLeft, pad::kDpadLeft}, {ImGuiKey_GamepadDpadRight, pad::kDpadRight},
        {ImGuiKey_GamepadL1, pad::kL1},             {ImGuiKey_GamepadR1, pad::kR1},
        {ImGuiKey_GamepadL3, pad::kL3},             {ImGuiKey_GamepadR3, pad::kR3}};
    for (const auto& [key, mask] : buttons) io.AddKeyEvent(key, (p.buttons & mask) != 0);
    auto analog = [&](ImGuiKey key, int value, int dead_zone, int max) {
        float v = static_cast<float>(value - dead_zone) / static_cast<float>(max - dead_zone);
        v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        io.AddKeyAnalogEvent(key, value > dead_zone, v);
    };
    analog(ImGuiKey_GamepadL2, p.left_trigger, pad::kTriggerThreshold, 255);
    analog(ImGuiKey_GamepadR2, p.right_trigger, pad::kTriggerThreshold, 255);
    analog(ImGuiKey_GamepadLStickLeft, -p.lx, pad::kLeftDeadZone, 32768);
    analog(ImGuiKey_GamepadLStickRight, p.lx, pad::kLeftDeadZone, 32767);
    analog(ImGuiKey_GamepadLStickUp, p.ly, pad::kLeftDeadZone, 32767);
    analog(ImGuiKey_GamepadLStickDown, -p.ly, pad::kLeftDeadZone, 32768);
    analog(ImGuiKey_GamepadRStickLeft, -p.rx, pad::kRightDeadZone, 32768);
    analog(ImGuiKey_GamepadRStickRight, p.rx, pad::kRightDeadZone, 32767);
    analog(ImGuiKey_GamepadRStickUp, p.ry, pad::kRightDeadZone, 32767);
    analog(ImGuiKey_GamepadRStickDown, -p.ry, pad::kRightDeadZone, 32768);
}

void overlay_before_resize() {
    if (g_rtv) {
        g_rtv->Release();
        g_rtv = nullptr;
    }
}

static double now_ms() {
    static const double ticks_per_ms = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return static_cast<double>(f.QuadPart) / 1000.0;
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) / ticks_per_ms;
}

static HRESULT present_frame(IDXGISwapChain* swapchain) {
    if (g_failed) return S_OK;
    if (!g_inited) {
        g_inited = true;
        g_failed = !init(swapchain);
        g_ready = true;
        if (g_failed) return S_OK;
    }
    bool down = (GetAsyncKeyState(g_hotkey) & 0x8000) != 0;
    if (down && !g_key_down) overlay_set_visible(!g_visible);
    g_key_down = down;
    if (keys_take_close()) overlay_set_visible(false);
    std::vector<PadFrame> pads = read_pads();
    std::vector<PadFrame> sony = read_dinput_pads();
    pads.insert(pads.end(), sony.begin(), sony.end());
    PadFrame pad = merge_pads(pads);
    PadToggle::Result pr = g_pad_toggle.update(pad, g_visible);
    overlay_set_visible(pr.visible);
    set_game_pad_blocked(pr.block_game);
    set_dinput_blocked(pr.block_game, pad_neutral(pad));
    if (!pad_neutral(pad)) g_sony_pad = std::any_of(sony.begin(), sony.end(), [](const PadFrame& p) { return !pad_neutral(p); });
    uint16_t keys = keys_nav_buttons();
    if (!pad_neutral(pad) || keys) {
        g_pad_active = true;
        g_keyboard_nav = keys != 0;
    }
    if (g_mouse_moved.exchange(false)) g_pad_active = false;

    std::vector<QueuedMsg> msgs;
    {
        std::lock_guard<std::mutex> lock(g_queue_mutex);
        msgs.swap(g_queue);
    }
    if (!g_visible || !g_draw) return S_OK;
    if (!g_rtv && !create_rtv(swapchain)) return S_OK;
    for (const auto& m : msgs) ImGui_ImplWin32_WndProcHandler(m.hwnd, m.msg, m.wparam, m.lparam);
    PadFrame nav = pad_for_nav(pad);
    nav.buttons |= keys;
    feed_gamepad(nav);
    ImGui::GetIO().MouseDrawCursor = !g_pad_active;

    ImGui_ImplDX11_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    bool new_show = g_logged_show != g_show_count;
    if (new_show) {
        g_logged_show = g_show_count;
        g_nav_logs = 0;
        g_nav_last = 0xFFFF;
        char line[128];
        std::snprintf(line, sizeof line, "nav: opening %d, pad active %d, first frame delta %.0f ms", g_logged_show,
                      g_pad_active ? 1 : 0, ImGui::GetIO().DeltaTime * 1000.0f);
        log_line(line);
    }
    g_draw();
    if (nav.buttons != g_nav_last && g_nav_logs < 16) {
        ++g_nav_logs;
        g_nav_last = nav.buttons;
        ImGuiContext& g = *GImGui;
        char line[192];
        std::snprintf(line, sizeof line, "nav: buttons %04x lx %d ly %d window %s id %08x cursor %d", nav.buttons, pad.lx,
                      pad.ly, g.NavWindow ? g.NavWindow->Name : "-", g.NavId, g.NavCursorVisible ? 1 : 0);
        log_line(line);
    }
    ImGui::Render();

    ID3D11RenderTargetView* saved_rtv[D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT] = {};
    ID3D11DepthStencilView* saved_dsv = nullptr;
    g_context->OMGetRenderTargets(D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT, saved_rtv, &saved_dsv);
    g_context->OMSetRenderTargets(1, &g_rtv, nullptr);
    ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    g_context->OMSetRenderTargets(D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT, saved_rtv, saved_dsv);
    for (auto* v : saved_rtv)
        if (v) v->Release();
    if (saved_dsv) saved_dsv->Release();
    return S_OK;
}

// By process rather than by window: Wine on the Mac hands the focus to its desktop window when another app comes
// in front, and the swapchain's window need not be the top-level one GetForegroundWindow returns.
static bool game_in_front() {
    DWORD pid = 0;
    HWND front = GetForegroundWindow();
    return front && GetWindowThreadProcessId(front, &pid) && pid == GetCurrentProcessId();
}

HRESULT overlay_present(IDXGISwapChain* swapchain) {
    double start = now_ms();
    for (const std::string& line : g_frame_watch.present_started(start, game_in_front())) log_line(line);
    HRESULT hr = present_frame(swapchain);
    g_frame_watch.present_finished(now_ms());
    return hr;
}
