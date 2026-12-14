#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"
#include "sha256.h"

namespace testutil {

class TempDir {
public:
    TempDir() {
        std::random_device rd;
        path_ = std::filesystem::temp_directory_path() / ("mkxskins-test-" + std::to_string(rd()) + std::to_string(rd()));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::permissions(path_, std::filesystem::perms::owner_all, std::filesystem::perm_options::add, ec);
        std::filesystem::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

inline void write_bytes(const std::filesystem::path& file, const std::vector<uint8_t>& data) {
    std::filesystem::create_directories(file.parent_path());
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

inline void write_text(const std::filesystem::path& file, const std::string& text) {
    write_bytes(file, std::vector<uint8_t>(text.begin(), text.end()));
}

inline std::vector<uint8_t> read_bytes(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline std::vector<uint8_t> random_bytes(size_t size, uint32_t seed) {
    std::mt19937 gen(seed);
    std::vector<uint8_t> out(size);
    for (auto& b : out) b = static_cast<uint8_t>(gen());
    return out;
}

inline std::string sha(const std::vector<uint8_t>& data) { return sha256_hex(data.data(), data.size()); }

template <typename T>
inline void put(std::vector<uint8_t>& out, T value) {
    uint8_t raw[sizeof(T)];
    std::memcpy(raw, &value, sizeof(T));
    out.insert(out.end(), raw, raw + sizeof(T));
}

inline std::vector<uint8_t> patch_header(uint64_t source_size, uint64_t result_size, uint32_t version = 1) {
    std::vector<uint8_t> out{'M', 'K', 'X', 'P'};
    put<uint32_t>(out, version);
    put<uint64_t>(out, source_size);
    put<uint64_t>(out, result_size);
    return out;
}

// Same commands as skinpatch.make_patch for data that is not a game package: 4 KB pieces in the same place.
inline std::vector<uint8_t> simple_patch(const std::vector<uint8_t>& src, const std::vector<uint8_t>& res) {
    std::vector<uint8_t> out = patch_header(src.size(), res.size());
    for (size_t a = 0; a < res.size(); a += 4096) {
        size_t n = std::min<size_t>(4096, res.size() - a);
        bool same = a + n <= src.size() && std::memcmp(&src[a], &res[a], n) == 0;
        bool zero = std::all_of(res.begin() + a, res.begin() + a + n, [](uint8_t b) { return b == 0; });
        if (same) {
            out.push_back(1);
            put<uint64_t>(out, a);
            put<uint32_t>(out, static_cast<uint32_t>(n));
        } else if (zero) {
            out.push_back(3);
            put<uint32_t>(out, static_cast<uint32_t>(n));
        } else {
            out.push_back(2);
            put<uint32_t>(out, static_cast<uint32_t>(n));
            out.insert(out.end(), res.begin() + a, res.begin() + a + n);
        }
    }
    out.push_back(0);
    return out;
}

struct FakePackage {
    std::string file;
    std::vector<uint8_t> original, result;
};

// Writes <skins>/<folder>/skin.json and one patch per package, the way pack_skin.py does.
inline void write_skin(const std::filesystem::path& skins, const std::string& folder, const std::string& id,
                       const std::string& hero_id, const std::vector<FakePackage>& packages) {
    nlohmann::json meta = {{"format", 1}, {"id", id}, {"title", "Скин " + id}, {"hero_id", hero_id},
                           {"hero_title", "Герой " + hero_id}, {"packages", nlohmann::json::object()}};
    std::filesystem::path dir = skins / std::filesystem::u8path(folder);
    for (const auto& p : packages) {
        std::string patch = p.file.substr(0, p.file.size() - 4) + ".patch";
        write_bytes(dir / patch, simple_patch(p.original, p.result));
        meta["packages"][p.file] = {{"size", p.original.size()}, {"original_sha256", sha(p.original)},
                                    {"result_sha256", sha(p.result)}, {"patch", patch}};
    }
    write_text(dir / "skin.json", meta.dump(2));
}

// Writes a kit the way tools/skin_kit.py does: one file of the game, the set "set1" of three items, "back" hanging on
// "pads", and the palettes "default" and "red". result(items, palette) gives the file for a combination. The pool holds
// the bytes every result brings, the patches take them from there.
struct FakeKit {
    std::string file = "P1.xxx";
    std::vector<uint8_t> original;
    nlohmann::json meta;

    static std::vector<std::vector<std::string>> subsets() {
        return {{}, {"pads"}, {"belt"}, {"pads", "belt"}, {"pads", "back"}, {"pads", "belt", "back"}};
    }

    std::vector<uint8_t> result(const std::vector<std::string>& items, const std::string& palette) const {
        std::vector<uint8_t> out = original;
        auto mark = [&](size_t at, uint8_t value) { std::fill_n(out.begin() + at, 3000, value); };
        for (const std::string& i : items) mark(i == "pads" ? 10000 : i == "belt" ? 20000 : 30000, static_cast<uint8_t>(i[0]));
        if (palette != "default") mark(40000, 0xCC);
        return out;
    }

    void write(const std::filesystem::path& skins, const std::string& folder, const std::string& hero_id = "Tremor") {
        using nlohmann::json;
        std::vector<uint8_t> pool, patches;
        json results = json::array(), builds = json::array();
        for (const auto& items : subsets())
            for (const std::string palette : {"default", "red"}) {
                if (items.empty() && palette == "default") continue;
                std::vector<uint8_t> res = result(items, palette), patch = patch_header(original.size(), res.size(), 2);
                for (size_t a = 0; a < res.size(); a += 1000) {
                    size_t n = std::min<size_t>(1000, res.size() - a);
                    bool same = std::equal(res.begin() + a, res.begin() + a + n, original.begin() + a);
                    patch.push_back(same ? 1 : 4);
                    put<uint64_t>(patch, same ? a : pool.size());
                    put<uint32_t>(patch, static_cast<uint32_t>(n));
                    if (!same) pool.insert(pool.end(), res.begin() + a, res.begin() + a + n);
                }
                patch.push_back(0);
                builds.push_back({{"set", items.empty() ? "" : "set1"}, {"items", items}, {"palette", palette},
                                  {"files", {{file, results.size()}}}});
                results.push_back({{"sha256", sha(res)}, {"patch", {patches.size(), patch.size()}}});
                patches.insert(patches.end(), patch.begin(), patch.end());
            }
        for (json& r : results) r["patch"][0] = r["patch"][0].get<size_t>() + pool.size();
        json needs = json::array({"pads"}), none = json::array();
        meta = {{"format", 2}, {"id", folder}, {"hero_id", hero_id}, {"hero_title", "Герой " + hero_id},
                {"costume", "A"}, {"costume_title", "Основной"}, {"data", "kit.bin"}, {"pool", pool.size()},
                {"palettes", {{{"id", "default"}, {"title", "Стандартная"}, {"colors", {"#010203", "#000000", "#ffffff"}}},
                              {{"id", "red"}, {"title", "Красная"}, {"colors", {"#ff0000", "#000000", "#ffffff"}}}}},
                {"sets", {{{"id", "set1"}, {"title", "Гроза"},
                           {"items", {{{"id", "pads"}, {"title", "Наплечники"}, {"note", "На плечах"}, {"needs", none}},
                                      {{"id", "belt"}, {"title", "Пояс"}, {"note", ""}, {"needs", none}},
                                      {{"id", "back"}, {"title", "Щитки"}, {"note", ""}, {"needs", needs}}}}}}},
                {"files", {{file, {{"size", original.size()}, {"original_sha256", sha(original)}, {"results", results}}}}},
                {"builds", builds}};
        std::vector<uint8_t> data = pool;
        data.insert(data.end(), patches.begin(), patches.end());
        write_bytes(skins / folder / "kit.bin", data);
        save(skins, folder);
    }

    void save(const std::filesystem::path& skins, const std::string& folder) const {
        write_text(skins / folder / "skin.json", meta.dump());
    }
};

inline std::vector<uint8_t> changed(const std::vector<uint8_t>& data, size_t at, uint8_t value) {
    std::vector<uint8_t> out = data;
    std::fill(out.begin() + at, out.begin() + std::min(out.size(), at + 3000), value);
    return out;
}

}  // namespace testutil
