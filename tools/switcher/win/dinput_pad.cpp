#include "dinput_pad.h"

#include <dinput.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <string>

#include "MinHook.h"
#include "log.h"

namespace {

using CreateFn = HRESULT(WINAPI*)(HINSTANCE, DWORD, REFIID, LPVOID*, LPUNKNOWN);
using StateFn = HRESULT(WINAPI*)(void*, DWORD, LPVOID);
using DataFn = HRESULT(WINAPI*)(void*, DWORD, LPDIDEVICEOBJECTDATA, LPDWORD, DWORD);

constexpr int kGetDeviceState = 9, kGetDeviceData = 10;

std::atomic<bool> g_blocked{false}, g_neutral{true};
std::atomic<void*> g_own_device{nullptr};

std::mutex g_mutex;  // guards everything below, touched from the game's input thread
std::map<void*, BYTE> g_type;
std::map<BYTE, long> g_state_by_type, g_data_by_type;
std::string g_last_keys;
int g_key_logs = 0;
long g_replaced = 0, g_released_only = 0;
std::map<std::pair<void*, DWORD>, std::vector<uint8_t>> g_rest;  // last "at rest" state per device and size
std::set<DWORD> g_state_sizes;
long g_data_dropped = 0;
bool g_logged_no_rest = false;

CreateFn create_fn() {
    HMODULE m = GetModuleHandleW(L"dinput8.dll");
    return m ? reinterpret_cast<CreateFn>(GetProcAddress(m, "DirectInput8Create")) : nullptr;
}

BYTE device_type(void* self) {
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_type.find(self);
        if (it != g_type.end()) return it->second;
    }
    // GetCapabilities sits in the same vtable slot with the same structure for the A and W interfaces.
    DIDEVCAPS caps = {};
    caps.dwSize = sizeof caps;
    BYTE type = 0;
    if (SUCCEEDED(static_cast<IDirectInputDevice8W*>(self)->GetCapabilities(&caps))) type = GET_DIDEVICE_TYPE(caps.dwDevType);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_type[self] = type;
    return type;
}

bool pad_type(BYTE type) { return type >= DI8DEVTYPE_JOYSTICK && type <= DI8DEVTYPE_1STPERSON; }

// While the window is open, keys the game reads are logged: Steam can turn a gamepad into a keyboard.
void log_game_keys(const BYTE* keys) {
    std::string pressed;
    for (int i = 0; i < 256; ++i)
        if (keys[i] & 0x80) {
            char k[8];
            std::snprintf(k, sizeof k, " %02x", i);
            pressed += k;
        }
    if (pressed == g_last_keys || g_key_logs >= 40) return;
    g_last_keys = pressed;
    ++g_key_logs;
    log_line("gamepad: game keyboard state while open:" + (pressed.empty() ? std::string(" none") : pressed));
}

bool known_format(DWORD cb) { return cb == sizeof(DIJOYSTATE) || cb == sizeof(DIJOYSTATE2); }

void release_buttons(DWORD cb, void* data) {
    auto* js = static_cast<DIJOYSTATE*>(data);  // DIJOYSTATE2 starts with the same fields
    for (DWORD& pov : js->rgdwPOV) pov = 0xFFFFFFFF;
    std::memset(js->rgbButtons, 0, cb == sizeof(DIJOYSTATE2) ? 128 : 32);
}

bool buttons_released(DWORD cb, const void* data) {
    const auto* js = static_cast<const DIJOYSTATE*>(data);
    for (DWORD pov : js->rgdwPOV)
        if ((pov & 0xFFFF) != 0xFFFF) return false;
    const BYTE* b = js->rgbButtons;
    for (int i = 0, n = cb == sizeof(DIJOYSTATE2) ? 128 : 32; i < n; ++i)
        if (b[i] & 0x80) return false;
    return true;
}

HRESULT on_state(StateFn orig, void* self, DWORD cb, LPVOID data) {
    HRESULT hr = orig(self, cb, data);
    if (self == g_own_device.load() || FAILED(hr) || !data) return hr;
    BYTE type = device_type(self);
    std::lock_guard<std::mutex> lock(g_mutex);
    ++g_state_by_type[type];
    if (type == DI8DEVTYPE_KEYBOARD && cb == 256 && g_blocked) log_game_keys(static_cast<const BYTE*>(data));
    if (!pad_type(type)) return hr;
    g_state_sizes.insert(cb);
    if (!known_format(cb)) return hr;
    auto key = std::make_pair(self, cb);
    if (!g_blocked) {
        if (g_neutral && buttons_released(cb, data)) {
            auto& rest = g_rest[key];
            rest.assign(static_cast<uint8_t*>(data), static_cast<uint8_t*>(data) + cb);
        }
        return hr;
    }
    auto it = g_rest.find(key);
    if (it != g_rest.end()) {
        std::memcpy(data, it->second.data(), cb);
        ++g_replaced;
    } else {
        ++g_released_only;
        if (!g_logged_no_rest) {
            g_logged_no_rest = true;
            log_line("gamepad: no rest state yet, the game may still see the sticks");
        }
    }
    release_buttons(cb, data);
    return hr;
}

HRESULT on_data(DataFn orig, void* self, DWORD cb, LPDIDEVICEOBJECTDATA rgdod, LPDWORD inout, DWORD flags) {
    HRESULT hr = orig(self, cb, rgdod, inout, flags);
    if (self == g_own_device.load() || FAILED(hr) || !inout) return hr;
    BYTE type = device_type(self);
    std::lock_guard<std::mutex> lock(g_mutex);
    ++g_data_by_type[type];
    if (type == DI8DEVTYPE_KEYBOARD && g_blocked && rgdod && *inout && g_key_logs < 40) {
        ++g_key_logs;
        auto* e = reinterpret_cast<const DIDEVICEOBJECTDATA*>(rgdod);
        char line[96];
        std::snprintf(line, sizeof line, "gamepad: game keyboard events while open: %lu, first key %02lx %s",
                      static_cast<unsigned long>(*inout), static_cast<unsigned long>(e->dwOfs),
                      (e->dwData & 0x80) ? "down" : "up");
        log_line(line);
    }
    if (pad_type(type) && g_blocked && rgdod && *inout) {
        g_data_dropped += *inout;
        *inout = 0;
    }
    return hr;
}

// Wine gives keyboards and gamepads, and the A and W interfaces, separate methods, so each distinct method
// address gets its own detour from a small pool.
template <int N>
struct StateHook {
    static inline StateFn orig = nullptr;
    static HRESULT WINAPI fn(void* s, DWORD cb, LPVOID d) { return on_state(orig, s, cb, d); }
};

template <int N>
struct DataHook {
    static inline DataFn orig = nullptr;
    static HRESULT WINAPI fn(void* s, DWORD cb, LPDIDEVICEOBJECTDATA r, LPDWORD n, DWORD f) { return on_data(orig, s, cb, r, n, f); }
};

struct Detour {
    void* fn;
    void** orig;
};

const Detour kStateDetours[] = {
    {reinterpret_cast<void*>(&StateHook<0>::fn), reinterpret_cast<void**>(&StateHook<0>::orig)},
    {reinterpret_cast<void*>(&StateHook<1>::fn), reinterpret_cast<void**>(&StateHook<1>::orig)},
    {reinterpret_cast<void*>(&StateHook<2>::fn), reinterpret_cast<void**>(&StateHook<2>::orig)},
    {reinterpret_cast<void*>(&StateHook<3>::fn), reinterpret_cast<void**>(&StateHook<3>::orig)},
};
const Detour kDataDetours[] = {
    {reinterpret_cast<void*>(&DataHook<0>::fn), reinterpret_cast<void**>(&DataHook<0>::orig)},
    {reinterpret_cast<void*>(&DataHook<1>::fn), reinterpret_cast<void**>(&DataHook<1>::orig)},
    {reinterpret_cast<void*>(&DataHook<2>::fn), reinterpret_cast<void**>(&DataHook<2>::orig)},
    {reinterpret_cast<void*>(&DataHook<3>::fn), reinterpret_cast<void**>(&DataHook<3>::orig)},
};

std::mutex g_hook_mutex;
std::set<void*> g_hooked;
size_t g_state_used = 0, g_data_used = 0;

void hook_method(void* device, int slot, const Detour* pool, size_t& used, const std::string& name) {
    void* target = (*static_cast<void***>(device))[slot];
    if (!g_hooked.insert(target).second) return;
    MH_STATUS st = MH_ERROR_MEMORY_ALLOC;
    if (used < std::size(kStateDetours)) {
        st = MH_CreateHook(target, pool[used].fn, pool[used].orig);
        if (st == MH_OK) {
            ++used;
            st = MH_EnableHook(target);
        }
    }
    log_line("gamepad: hook " + name + ": " + MH_StatusToString(st));
}

// The game's own device for this pad goes through the same methods, whenever it was created.
void hook_pad_methods(const GUID& instance, const char* when) {
    CreateFn create = create_fn();
    if (!create) return;
    std::lock_guard<std::mutex> lock(g_hook_mutex);
    IDirectInput8W* w = nullptr;
    if (SUCCEEDED(create(GetModuleHandleW(nullptr), DIRECTINPUT_VERSION, IID_IDirectInput8W, reinterpret_cast<void**>(&w), nullptr))) {
        IDirectInputDevice8W* dev = nullptr;
        if (SUCCEEDED(w->CreateDevice(instance, &dev, nullptr))) {
            hook_method(dev, kGetDeviceState, kStateDetours, g_state_used, std::string("GetDeviceState W ") + when);
            hook_method(dev, kGetDeviceData, kDataDetours, g_data_used, std::string("GetDeviceData W ") + when);
            dev->Release();
        }
        w->Release();
    }
    IDirectInput8A* a = nullptr;
    if (SUCCEEDED(create(GetModuleHandleW(nullptr), DIRECTINPUT_VERSION, IID_IDirectInput8A, reinterpret_cast<void**>(&a), nullptr))) {
        IDirectInputDevice8A* dev = nullptr;
        if (SUCCEEDED(a->CreateDevice(instance, &dev, nullptr))) {
            hook_method(dev, kGetDeviceState, kStateDetours, g_state_used, std::string("GetDeviceState A ") + when);
            hook_method(dev, kGetDeviceData, kDataDetours, g_data_used, std::string("GetDeviceData A ") + when);
            dev->Release();
        }
        a->Release();
    }
}

BOOL CALLBACK first_pad(LPCDIDEVICEINSTANCEW d, LPVOID ctx) {
    *static_cast<GUID*>(ctx) = d->guidInstance;
    return DIENUM_STOP;
}

// EnumDevices walks every HID device and can take tens of milliseconds, so the pad is looked for on a thread of
// its own, never in Present, and never on a timer: at start, after each device change and after the pad is lost.
IDirectInput8W* g_di = nullptr;                       // search thread only
std::atomic<HANDLE> g_wake{nullptr};                  // asks the search thread to look again
std::atomic<IDirectInputDevice8W*> g_found{nullptr};  // an opened pad on its way to the render thread
std::atomic<bool> g_have_pad{false};                  // a pad is open, in g_found or in g_dev
int g_search_logs = 0;

// Reader state, render thread only.
IDirectInputDevice8W* g_dev = nullptr;
int g_lost_logs = 0, g_lost_searches = 0;
int g_raw_logged = 0;
uint32_t g_last_raw = 0, g_last_pov = 0xFFFFFFFF;

BOOL CALLBACK find_sony(LPCDIDEVICEINSTANCEW d, LPVOID ctx) {
    if (LOWORD(d->guidProduct.Data1) != 0x054C) return DIENUM_CONTINUE;
    *static_cast<DIDEVICEINSTANCEW*>(ctx) = *d;
    return DIENUM_STOP;
}

// A flaky device can trigger a search every few seconds for the whole session, so its lines are capped.
void search_log(const std::string& line) {
    if (g_search_logs >= 40) return;
    ++g_search_logs;
    log_line(line);
}

IDirectInputDevice8W* open_device(HWND hwnd) {
    CreateFn create = create_fn();
    if (!g_di && (!create || FAILED(create(GetModuleHandleW(nullptr), DIRECTINPUT_VERSION, IID_IDirectInput8W,
                                           reinterpret_cast<void**>(&g_di), nullptr))))
        return nullptr;
    DIDEVICEINSTANCEW inst = {};
    inst.dwSize = sizeof inst;
    g_di->EnumDevices(DI8DEVCLASS_GAMECTRL, find_sony, &inst, DIEDFL_ATTACHEDONLY);
    if (inst.guidInstance == GUID{}) return nullptr;
    IDirectInputDevice8W* dev = nullptr;
    if (FAILED(g_di->CreateDevice(inst.guidInstance, &dev, nullptr))) return nullptr;
    g_own_device = dev;
    DIPROPRANGE range = {};
    range.diph.dwSize = sizeof range;
    range.diph.dwHeaderSize = sizeof range.diph;
    range.diph.dwHow = DIPH_DEVICE;
    range.lMin = -32768;
    range.lMax = 32767;
    DIPROPDWORD dead = {};
    dead.diph.dwSize = sizeof dead;
    dead.diph.dwHeaderSize = sizeof dead.diph;
    dead.diph.dwHow = DIPH_DEVICE;
    HRESULT hr = dev->SetDataFormat(&c_dfDIJoystick2);
    if (SUCCEEDED(hr)) hr = dev->SetCooperativeLevel(hwnd, DISCL_BACKGROUND | DISCL_NONEXCLUSIVE);
    if (SUCCEEDED(hr)) {
        dev->SetProperty(DIPROP_RANGE, &range.diph);
        dev->SetProperty(DIPROP_DEADZONE, &dead.diph);
        dev->Acquire();
        hook_pad_methods(inst.guidInstance, "on connect");
        char line[256];
        std::snprintf(line, sizeof line, "gamepad: reading \"%ls\" through DirectInput, vid %04lx pid %04lx",
                      inst.tszProductName, static_cast<unsigned long>(LOWORD(inst.guidProduct.Data1)),
                      static_cast<unsigned long>(HIWORD(inst.guidProduct.Data1)));
        search_log(line);
        return dev;
    }
    g_own_device = nullptr;
    dev->Release();
    char line[96];
    std::snprintf(line, sizeof line, "gamepad: cannot set up the DirectInput pad, hr 0x%08lx", static_cast<unsigned long>(hr));
    search_log(line);
    return nullptr;
}

DWORD WINAPI search_thread(LPVOID param) {
    HWND hwnd = static_cast<HWND>(param);
    for (;;) {
        if (!g_have_pad) {
            auto t0 = std::chrono::steady_clock::now();
            IDirectInputDevice8W* dev = open_device(hwnd);
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            search_log("gamepad: DirectInput search took " + std::to_string(ms) + " ms" + (dev ? "" : ", no PlayStation pad"));
            if (dev) {
                g_have_pad = true;
                g_found = dev;
            }
        }
        WaitForSingleObject(g_wake, INFINITE);
        // One plugged pad changes several devices in a row, and the new device needs a moment to start. A device
        // that keeps changing must not hold the search off for good.
        auto settle_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < settle_end && WaitForSingleObject(g_wake, 1500) == WAIT_OBJECT_0) {
        }
    }
}

// A pad that still fails after Acquire is dropped: acquiring it again on every frame could cost time in Present.
// A background search follows, for a pad that came back under another device path. A pad that fails again right
// away would make that a loop, so only the first few losses search; after that the next device change does.
void drop_device(HRESULT hr) {
    if (g_lost_logs < 30) {
        ++g_lost_logs;
        char line[96];
        std::snprintf(line, sizeof line, "gamepad: DirectInput pad lost, hr 0x%08lx", static_cast<unsigned long>(hr));
        log_line(line);
    }
    g_dev->Unacquire();
    g_dev->Release();
    g_dev = nullptr;
    g_own_device = nullptr;
    g_have_pad = false;
    if (g_lost_searches < 10) {
        ++g_lost_searches;
        if (HANDLE wake = g_wake.load()) SetEvent(wake);
    }
}

std::string type_counts(const std::map<BYTE, long>& counts) {
    std::string out;
    for (const auto& [type, n] : counts) {
        char item[32];
        std::snprintf(item, sizeof item, " %s=%ld",
                      type == DI8DEVTYPE_KEYBOARD ? "keyboard" : type == DI8DEVTYPE_MOUSE ? "mouse" : pad_type(type) ? "pad" : "other", n);
        out += item;
    }
    return out.empty() ? " none" : out;
}

}  // namespace

void install_dinput_hooks() {
    CreateFn create = create_fn();
    if (!create) {
        log_line("gamepad: dinput8 not loaded, no DirectInput hooks");
        return;
    }
    MH_STATUS st = MH_Initialize();
    if (st != MH_OK && st != MH_ERROR_ALREADY_INITIALIZED) return;
    IDirectInput8W* w = nullptr;
    GUID id = {};
    if (SUCCEEDED(create(GetModuleHandleW(nullptr), DIRECTINPUT_VERSION, IID_IDirectInput8W, reinterpret_cast<void**>(&w), nullptr))) {
        w->EnumDevices(DI8DEVCLASS_GAMECTRL, first_pad, &id, DIEDFL_ATTACHEDONLY);
        w->Release();
    }
    if (id == GUID{})
        log_line("gamepad: no gamepad at start, DirectInput hooks wait for one");
    else
        hook_pad_methods(id, "at start");
}

void start_dinput_search(HWND hwnd) {
    if (g_wake || !create_fn()) return;
    HANDLE wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!wake) return;
    g_wake = wake;
    HANDLE t = CreateThread(nullptr, 0, search_thread, hwnd, 0, nullptr);
    if (t)
        CloseHandle(t);
    else
        log_line("gamepad: cannot start the DirectInput search, error " + std::to_string(GetLastError()));
}

void dinput_devices_changed() {
    if (HANDLE wake = g_wake.load()) SetEvent(wake);
}

std::vector<PadFrame> read_dinput_pads() {
    std::vector<PadFrame> pads;
    if (!g_dev) g_dev = g_found.exchange(nullptr);
    if (!g_dev) return pads;
    DIJOYSTATE2 js = {};
    g_dev->Poll();
    HRESULT hr = g_dev->GetDeviceState(sizeof js, &js);
    if (hr == DIERR_INPUTLOST || hr == DIERR_NOTACQUIRED) {
        g_dev->Acquire();
        g_dev->Poll();
        hr = g_dev->GetDeviceState(sizeof js, &js);
    }
    if (FAILED(hr)) {
        drop_device(hr);
        return pads;
    }
    uint32_t raw = 0;
    for (int i = 0; i < 32; ++i)
        if (js.rgbButtons[i] & 0x80) raw |= 1u << i;
    if ((raw != g_last_raw || js.rgdwPOV[0] != g_last_pov) && g_raw_logged < 80) {
        ++g_raw_logged;
        char line[96];
        std::snprintf(line, sizeof line, "gamepad: raw buttons 0x%08lx pov %lu", static_cast<unsigned long>(raw),
                      static_cast<unsigned long>(js.rgdwPOV[0]));
        log_line(line);
    }
    g_last_raw = raw;
    g_last_pov = js.rgdwPOV[0];
    DInputJoy j;
    j.x = js.lX;
    j.y = js.lY;
    j.z = js.lZ;
    j.rx = js.lRx;
    j.ry = js.lRy;
    j.rz = js.lRz;
    j.pov = js.rgdwPOV[0];
    std::memcpy(j.buttons, js.rgbButtons, sizeof j.buttons);
    pads.push_back(pad_from_sony_dinput(j));
    return pads;
}

void set_dinput_blocked(bool blocked, bool pad_neutral) {
    g_neutral = pad_neutral;
    g_blocked = blocked;
}

void dinput_log_stats(const char* why) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::string sizes;
    for (DWORD s : g_state_sizes) sizes += " " + std::to_string(s);
    log_line(std::string("gamepad: DirectInput at ") + why + ": GetDeviceState" + type_counts(g_state_by_type) +
             ", GetDeviceData" + type_counts(g_data_by_type) + ", pad sizes" + (sizes.empty() ? " none" : sizes) +
             ", replaced " + std::to_string(g_replaced) + ", released only " + std::to_string(g_released_only) +
             ", events dropped " + std::to_string(g_data_dropped));
    if (!g_blocked) {
        g_key_logs = 0;
        g_last_keys.clear();
    }
}
