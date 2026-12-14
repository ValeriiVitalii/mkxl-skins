#include "hook.h"

#include <d3d11.h>
#include <windows.h>

#include <cstdio>

#include "MinHook.h"
#include "log.h"
#include "overlay.h"

using PresentFn = HRESULT(WINAPI*)(IDXGISwapChain*, UINT, UINT);
using ResizeBuffersFn = HRESULT(WINAPI*)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT);

static PresentFn g_present;
static ResizeBuffersFn g_resize_buffers;

static HRESULT WINAPI present_detour(IDXGISwapChain* swapchain, UINT sync, UINT flags) {
    overlay_present(swapchain);
    return g_present(swapchain, sync, flags);
}

static HRESULT WINAPI resize_buffers_detour(IDXGISwapChain* swapchain, UINT count, UINT w, UINT h, DXGI_FORMAT format,
                                            UINT flags) {
    overlay_before_resize();
    return g_resize_buffers(swapchain, count, w, h, format, flags);
}

static std::string hex(long v) {
    char buf[16];
    std::snprintf(buf, sizeof buf, "0x%08lx", static_cast<unsigned long>(v));
    return buf;
}

bool install_d3d11_hooks() {
    // A throwaway device and swapchain give the addresses of Present and ResizeBuffers: every swapchain of the
    // same D3D11 implementation (DXMT under the port, the system one on Windows) shares that method table.
    WNDCLASSEXW wc = {sizeof wc};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"MKXSkinsDummy";
    RegisterClassExW(&wc);
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, L"", WS_OVERLAPPEDWINDOW, 0, 0, 64, 64, nullptr, nullptr,
                                wc.hInstance, nullptr);
    if (!hwnd) {
        log_line("dummy window failed, error " + std::to_string(GetLastError()));
        return false;
    }
    DXGI_SWAP_CHAIN_DESC desc = {};
    desc.BufferCount = 1;
    desc.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.BufferDesc.Width = 64;
    desc.BufferDesc.Height = 64;
    desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.OutputWindow = hwnd;
    desc.SampleDesc.Count = 1;
    desc.Windowed = TRUE;
    desc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
    IDXGISwapChain* swapchain = nullptr;
    ID3D11Device* device = nullptr;
    ID3D11DeviceContext* context = nullptr;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, nullptr, 0,
                                               D3D11_SDK_VERSION, &desc, &swapchain, &device, nullptr, &context);
    if (FAILED(hr)) {
        log_line("dummy D3D11 device failed, hr " + hex(hr));
        DestroyWindow(hwnd);
        return false;
    }
    void** vtable = *reinterpret_cast<void***>(swapchain);
    void* present = vtable[8];
    void* resize = vtable[13];
    swapchain->Release();
    context->Release();
    device->Release();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);

    MH_STATUS st = MH_Initialize();
    if (st != MH_OK && st != MH_ERROR_ALREADY_INITIALIZED) {
        log_line(std::string("MH_Initialize: ") + MH_StatusToString(st));
        return false;
    }
    st = MH_CreateHook(present, reinterpret_cast<void*>(&present_detour), reinterpret_cast<void**>(&g_present));
    if (st == MH_OK)
        st = MH_CreateHook(resize, reinterpret_cast<void*>(&resize_buffers_detour),
                           reinterpret_cast<void**>(&g_resize_buffers));
    if (st == MH_OK) st = MH_EnableHook(MH_ALL_HOOKS);
    if (st != MH_OK) {
        log_line(std::string("MinHook: ") + MH_StatusToString(st));
        return false;
    }
    return true;
}
