#include "xinput_hook.h"

#include <windows.h>
#include <dinput.h>
#include <xinput.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

#include "device_probe.h"
#include "iat.h"
#include "log.h"

using GetStateFn = DWORD(WINAPI*)(DWORD, XINPUT_STATE*);

static GetStateFn* g_slot = nullptr;       // the game's import entry
static std::atomic<GetStateFn> g_next{nullptr};  // what the entry pointed to before us
static GetStateFn g_direct = nullptr;      // fallback when the entry is not found
static std::atomic<bool> g_blocked{false};
static std::atomic<long> g_game_calls{0}, g_game_ok{0};
static thread_local bool t_own_read = false;
// Empty slots are read only at start and after device changes (DeviceProbe). A slot the game itself read
// successfully is read too: the game may have noticed a pad that the window's device changes missed.
static std::mutex g_probe_mutex;
static DeviceProbe g_probe;
static std::atomic<unsigned> g_game_found{0};  // a bit per slot
static bool g_connected[XUSER_MAX_COUNT] = {};
static int g_frames = 0;

static std::string module_of(const void* addr) {
    HMODULE m = nullptr;
    if (!addr || !GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                     static_cast<LPCWSTR>(addr), &m))
        return "?";
    wchar_t name[MAX_PATH];
    DWORD n = GetModuleFileNameW(m, name, MAX_PATH);
    return std::filesystem::path(std::wstring(name, n)).filename().u8string();
}

// Where a hooked function's first instruction jumps, if it is a jump: shows who patched it.
static const void* jump_target(const void* fn) {
    const uint8_t* p = static_cast<const uint8_t*>(fn);
    if (!p) return nullptr;
    int32_t rel;
    if (p[0] == 0xE9) {
        std::memcpy(&rel, p + 1, 4);
        return p + 5 + rel;
    }
    if (p[0] == 0xFF && p[1] == 0x25) {
        std::memcpy(&rel, p + 2, 4);
        const void* target;
        std::memcpy(&target, p + 6 + rel, sizeof target);
        return target;
    }
    return nullptr;
}

static std::string describe_fn(const void* fn) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%p", fn);
    std::string s = std::string(buf) + " in " + module_of(fn);
    if (const void* t = jump_target(fn)) s += ", jumps to " + module_of(t);
    return s;
}

static DWORD WINAPI game_get_state(DWORD index, XINPUT_STATE* state) {
    GetStateFn next = g_next.load();
    DWORD r = next ? next(index, state) : ERROR_DEVICE_NOT_CONNECTED;
    if (t_own_read) return r;
    g_game_calls++;
    if (r == ERROR_SUCCESS) {
        g_game_ok++;
        if (index < XUSER_MAX_COUNT) g_game_found.fetch_or(1u << index);
    }
    if (r == ERROR_SUCCESS && state && g_blocked) std::memset(&state->Gamepad, 0, sizeof state->Gamepad);
    return r;
}

bool install_xinput_hook() {
    HMODULE xinput = GetModuleHandleW(L"xinput9_1_0.dll");
    g_direct = xinput ? reinterpret_cast<GetStateFn>(GetProcAddress(xinput, "XInputGetState")) : nullptr;
    g_slot = reinterpret_cast<GetStateFn*>(find_import(GetModuleHandleW(nullptr), "XINPUT9_1_0.dll", "XInputGetState"));
    if (!g_slot) {
        log_line("gamepad: the game has no XInputGetState import, reading xinput9_1_0 directly, no blocking");
        return false;
    }
    g_next = *g_slot;
    log_line("gamepad: game import points to " + describe_fn(reinterpret_cast<const void*>(*g_slot)));
    if (!write_import(reinterpret_cast<void**>(g_slot), reinterpret_cast<void*>(&game_get_state))) {
        log_line("gamepad: cannot write the import entry, error " + std::to_string(GetLastError()));
        return false;
    }
    return true;
}

std::vector<PadFrame> read_pads() {
    std::vector<PadFrame> pads;
    GetStateFn fn = g_slot ? *g_slot : g_direct;
    if (++g_frames % 120 == 0 && g_slot && *g_slot != &game_get_state) {
        // Someone replaced our entry after us; reading through it still gives what the game sees.
        static GetStateFn reported = nullptr;
        if (reported != *g_slot) {
            reported = *g_slot;
            log_line("gamepad: game import replaced, now " + describe_fn(reinterpret_cast<const void*>(*g_slot)));
        }
    }
    if (g_frames == 600) {
        log_line("gamepad: game called XInputGetState " + std::to_string(g_game_calls.load()) + " times, " +
                 std::to_string(g_game_ok.load()) + " with a connected pad");
    }
    if (!fn) return pads;
    bool probe_empty;
    {
        std::lock_guard<std::mutex> lock(g_probe_mutex);
        probe_empty = g_probe.due(GetTickCount64());
    }
    unsigned game_found = g_game_found.exchange(0);
    t_own_read = true;
    for (DWORD i = 0; i < XUSER_MAX_COUNT; ++i) {
        if (!g_connected[i] && !probe_empty && !(game_found & (1u << i))) continue;
        XINPUT_STATE s = {};
        bool ok = fn(i, &s) == ERROR_SUCCESS;
        if (ok != g_connected[i]) log_line("gamepad " + std::to_string(i) + (ok ? " connected" : " disconnected"));
        g_connected[i] = ok;
        if (!ok) continue;
        const XINPUT_GAMEPAD& g = s.Gamepad;
        pads.push_back({g.wButtons, g.bLeftTrigger, g.bRightTrigger, g.sThumbLX, g.sThumbLY, g.sThumbRX, g.sThumbRY});
    }
    t_own_read = false;
    return pads;
}

void xinput_devices_changed() {
    std::lock_guard<std::mutex> lock(g_probe_mutex);
    g_probe.device_changed(GetTickCount64());
}

void set_game_pad_blocked(bool blocked) { g_blocked = blocked; }

static BOOL CALLBACK log_device(LPCDIDEVICEINSTANCEW d, LPVOID) {
    char line[300];
    std::snprintf(line, sizeof line, "gamepad: DirectInput device \"%ls\" type 0x%lx", d->tszProductName,
                  static_cast<unsigned long>(d->dwDevType));
    log_line(line);
    return DIENUM_CONTINUE;
}

void log_gamepad_diagnostics() {
    for (const char* name : {"SteamVirtualGamepadInfo", "EnableConfiguratorSupport", "SteamGameId"}) {
        char value[512];
        DWORD n = GetEnvironmentVariableA(name, value, sizeof value);
        log_line(std::string("gamepad: env ") + name + "=" + (n && n < sizeof value ? value : "(none)"));
    }
    HMODULE xinput = GetModuleHandleW(L"xinput9_1_0.dll");
    void* fn = xinput ? reinterpret_cast<void*>(GetProcAddress(xinput, "XInputGetState")) : nullptr;
    log_line("gamepad: xinput9_1_0!XInputGetState is " + describe_fn(fn));
    using CreateFn = HRESULT(WINAPI*)(HINSTANCE, DWORD, REFIID, LPVOID*, LPUNKNOWN);
    HMODULE dinput = GetModuleHandleW(L"dinput8.dll");
    auto create = dinput ? reinterpret_cast<CreateFn>(GetProcAddress(dinput, "DirectInput8Create")) : nullptr;
    IDirectInput8W* di = nullptr;
    if (create && SUCCEEDED(create(GetModuleHandleW(nullptr), DIRECTINPUT_VERSION, IID_IDirectInput8W,
                                   reinterpret_cast<void**>(&di), nullptr))) {
        di->EnumDevices(DI8DEVCLASS_GAMECTRL, log_device, nullptr, DIEDFL_ATTACHEDONLY);
        di->Release();
    } else {
        log_line("gamepad: DirectInput not available");
    }
}
