#include "game_keys.h"

#include <atomic>
#include <mutex>
#include <string>

#include "iat.h"
#include "key_filter.h"
#include "log.h"
#include "overlay.h"

namespace {

using GetRawInputDataFn = UINT(WINAPI*)(HRAWINPUT, UINT, LPVOID, PUINT, UINT);
using KeyStateFn = SHORT(WINAPI*)(int);

std::mutex g_mutex;  // the game may read raw input on another thread than the one running its window procedure
KeyFilter g_keys;
std::atomic<bool> g_close{false};
GetRawInputDataFn g_next_raw = nullptr;
KeyStateFn g_next_async = nullptr, g_next_key_state = nullptr;

bool on_key(KeyChannel channel, int vk, bool down, const char* what) {
    std::lock_guard<std::mutex> lock(g_mutex);
    bool hide = g_keys.key(channel, vk, down, overlay_visible());
    if (g_keys.take_close()) {
        g_close = true;
        log_line(std::string("window closed by Esc, first seen as ") + what);
    }
    return hide;
}

UINT WINAPI game_get_raw_input_data(HRAWINPUT input, UINT command, LPVOID data, PUINT size, UINT header_size) {
    UINT r = g_next_raw(input, command, data, size, header_size);
    if (command != RID_INPUT || !data || r == static_cast<UINT>(-1) || r < sizeof(RAWINPUTHEADER) + sizeof(RAWKEYBOARD))
        return r;
    auto* ri = static_cast<RAWINPUT*>(data);
    if (ri->header.dwType != RIM_TYPEKEYBOARD) return r;
    if (on_key(KeyChannel::Raw, ri->data.keyboard.VKey, !(ri->data.keyboard.Flags & RI_KEY_BREAK), "raw input")) {
        // No virtual key and no scan code: a key the game does not know.
        ri->data.keyboard.VKey = 0xFF;
        ri->data.keyboard.MakeCode = 0;
    }
    return r;
}

bool polled_hidden(int vk) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_keys.hiding(vk);
}

SHORT WINAPI game_get_async_key_state(int vk) { return polled_hidden(vk) ? 0 : g_next_async(vk); }
SHORT WINAPI game_get_key_state(int vk) { return polled_hidden(vk) ? 0 : g_next_key_state(vk); }

template <typename Fn>
void hook_import(const char* func, Fn hook, Fn* next) {
    void** slot = find_import(GetModuleHandleW(nullptr), "USER32.dll", func);
    if (!slot) {
        log_line(std::string("keys: the game does not import ") + func);
        return;
    }
    *next = reinterpret_cast<Fn>(*slot);
    bool ok = write_import(slot, reinterpret_cast<void*>(hook));
    log_line(std::string("keys: hook ") + func + (ok ? ": ok" : ": FAILED"));
}

}  // namespace

void install_key_hooks() {
    hook_import("GetRawInputData", &game_get_raw_input_data, &g_next_raw);
    hook_import("GetAsyncKeyState", &game_get_async_key_state, &g_next_async);
    hook_import("GetKeyState", &game_get_key_state, &g_next_key_state);
}

bool keys_hide_message(UINT msg, WPARAM wparam) {
    switch (msg) {
    case WM_KEYDOWN:
    case WM_SYSKEYDOWN:
    case WM_KEYUP:
    case WM_SYSKEYUP:
        return on_key(KeyChannel::Message, static_cast<int>(wparam), msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN,
                      "key message");
    case WM_CHAR:
    case WM_SYSCHAR: {
        std::lock_guard<std::mutex> lock(g_mutex);
        return g_keys.character();
    }
    case WM_KILLFOCUS:
    case WM_ACTIVATEAPP:
        if (msg == WM_KILLFOCUS || !wparam) {
            std::lock_guard<std::mutex> lock(g_mutex);
            g_keys.focus_lost();
        }
        return false;
    default:
        return false;
    }
}

bool keys_take_close() { return g_close.exchange(false); }

uint16_t keys_nav_buttons() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_keys.nav_buttons();
}
