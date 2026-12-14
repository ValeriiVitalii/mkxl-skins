#include <windows.h>

#include "game_keys.h"
#include "hook.h"
#include "log.h"
#include "overlay.h"
#include "paths.h"
#include "dinput_pad.h"
#include "ui.h"
#include "xinput_hook.h"

static HMODULE g_self;

static DWORD WINAPI init(LPVOID) {
    GamePaths paths = game_paths(g_self);
    std::error_code ec;
    std::filesystem::create_directories(paths.skins, ec);
    log_open(paths.skins / L"switcher.log");
    log_line("MKXSkins 1.0 started root=" + paths.root.u8string());
    ui_init(paths);
    overlay_set_draw(ui_draw);
    log_line(install_d3d11_hooks() ? "hooks installed" : "hooks FAILED");
    if (install_xinput_hook()) log_line("gamepad hook installed");
    install_key_hooks();
    log_gamepad_diagnostics();
    install_dinput_hooks();
    return 0;
}

// The loader lock is held inside DllMain, so all real work happens on a separate thread.
BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = module;
        DisableThreadLibraryCalls(module);
        HANDLE t = CreateThread(nullptr, 0, init, nullptr, 0, nullptr);
        if (t) CloseHandle(t);
    }
    return TRUE;
}
