#include "paths.h"

#include <vector>

GamePaths game_paths(HMODULE self) {
    std::vector<wchar_t> buf(32768);
    DWORD n = GetModuleFileNameW(self, buf.data(), static_cast<DWORD>(buf.size()));
    std::filesystem::path module(std::wstring(buf.data(), n));
    // The plugin sits in <game>/Binaries/Retail next to MK10.exe.
    GamePaths p;
    p.root = module.parent_path().parent_path().parent_path();
    p.asset = p.root / L"Asset";
    p.skins = p.root / L"Skins";
    p.originals = p.skins / L"_originals";
    return p;
}
