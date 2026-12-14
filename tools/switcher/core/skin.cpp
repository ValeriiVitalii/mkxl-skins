#include "skin.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <set>

#include "kit.h"
#include "nlohmann/json.hpp"

namespace fs = std::filesystem;

const char* const kDefaultPalette = "default";

bool plain_name(const std::string& name) {
    if (name.empty() || name[0] == '.') return false;
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
               c == '.';
    });
}

bool package_name(const std::string& name) {
    return plain_name(name) && name.size() > 4 && name.compare(name.size() - 4, 4, ".xxx") == 0;
}

bool is_sha256(const nlohmann::json& v) {
    if (!v.is_string()) return false;
    const std::string& s = v.get_ref<const std::string&>();
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

namespace {

bool text(const nlohmann::json& j, const char* key) { return j.contains(key) && j[key].is_string() && !j[key].get_ref<const std::string&>().empty(); }

std::string costume_title(const std::string& id) { return id == "A" ? "Основной" : "Костюм " + id; }

// Without a "costume" in skin.json the costume is read off the hero's model package, CHAR_<Hero>_<Letter>.xxx.
// The game's files call a hero's main costume A.
std::string costume_from_packages(const Skin& skin) {
    for (const PackageEntry& p : skin.packages) {
        std::string name = p.file;
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::toupper(c); });
        if (name.rfind("CHAR_", 0) != 0 || name.find("SCRIPTASSETS") != std::string::npos) continue;
        size_t dot = name.rfind('.');
        size_t under = dot == std::string::npos ? dot : name.rfind('_', dot);
        if (under == std::string::npos || dot - under < 2 || dot - under > 3) continue;
        return name.substr(under + 1, dot - under - 1);
    }
    return "";
}

void read_place(const nlohmann::json& j, Skin& skin) {
    auto field = [&](const char* key, const std::string& fallback) {
        return text(j, key) ? j[key].get<std::string>() : fallback;
    };
    skin.costume = field("costume", costume_from_packages(skin));
    skin.costume_title = field("costume_title", skin.costume.empty() ? "Костюм" : costume_title(skin.costume));
    skin.set = field("set", "");
    skin.set_title = field("set_title", skin.set);
    // A skin outside any set is a palette of its own.
    skin.palette = skin.set.empty() ? skin.id : field("palette", skin.id);
    skin.palette_title = skin.set.empty() ? skin.title
                         : field("palette_title", skin.palette == skin.id          ? skin.title
                                                  : skin.palette == kDefaultPalette ? "Стандартная"
                                                                                    : skin.palette);
}

// Returns an empty string when the folder holds a valid skin of format 1, otherwise what is wrong with it.
std::string read_skin(const fs::path& dir, const nlohmann::json& j, Skin& skin) {
    for (const char* key : {"id", "title", "hero_id", "hero_title"})
        if (!text(j, key)) return std::string("в skin.json нет поля ") + key;
    if (!j.contains("packages") || !j["packages"].is_object() || j["packages"].empty())
        return "в skin.json нет пакетов";
    skin.id = j["id"];
    skin.title = j["title"];
    skin.hero_id = j["hero_id"];
    skin.hero_title = j["hero_title"];
    skin.dir = dir;
    for (const auto& [file, p] : j["packages"].items()) {
        if (!package_name(file)) return "недопустимое имя пакета " + file;
        if (!p.is_object() || !p.contains("size") || !p["size"].is_number_unsigned() || !is_sha256(p.value("original_sha256", nlohmann::json())) ||
            !is_sha256(p.value("result_sha256", nlohmann::json())) || !text(p, "patch"))
            return "неполное описание пакета " + file;
        std::string patch = p["patch"];
        if (!plain_name(patch)) return "недопустимое имя патча " + patch;
        std::error_code ec;
        if (!fs::is_regular_file(dir / patch, ec)) return "нет файла патча " + patch;
        skin.packages.push_back({file, p["size"].get<uint64_t>(), p["original_sha256"], p["result_sha256"], patch});
    }
    read_place(j, skin);
    std::error_code ec;
    if (fs::is_regular_file(dir / "preview.jpg", ec)) skin.preview = dir / "preview.jpg";
    if (fs::is_regular_file(dir / "preview_option.jpg", ec)) skin.preview_option = dir / "preview_option.jpg";
    if (fs::is_regular_file(dir / "preview_both.jpg", ec)) skin.preview_both = dir / "preview_both.jpg";
    return "";
}

std::string read_folder(const fs::path& dir, std::vector<Skin>& skins, std::vector<Kit>& kits) {
    std::ifstream in(dir / "skin.json", std::ios::binary);
    if (!in) return "нет skin.json";
    nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return "skin.json не читается как JSON";
    nlohmann::json format = j.value("format", nlohmann::json());
    if (format == 2) return read_kit(dir, j, kits.emplace_back(), skins);
    if (format == 1) return read_skin(dir, j, skins.emplace_back());
    return "skin.json другого формата, нужен формат 1 или 2";
}

}  // namespace

std::vector<Skin> load_skins(const fs::path& skins_dir, std::vector<std::string>* problems, std::vector<Kit>* kits) {
    std::vector<Skin> skins;
    std::error_code ec;
    if (!fs::is_directory(skins_dir, ec)) return skins;
    std::vector<fs::path> dirs;
    for (const auto& e : fs::directory_iterator(skins_dir, ec)) {
        std::error_code type_ec;
        if (e.is_directory(type_ec) && e.path().filename().u8string().rfind('_', 0) != 0) dirs.push_back(e.path());
    }
    std::sort(dirs.begin(), dirs.end());
    std::set<std::string> ids, dressed;
    for (const fs::path& dir : dirs) {
        std::vector<Skin> found;
        std::vector<Kit> found_kits;
        std::string problem = read_folder(dir, found, found_kits);
        std::set<std::string> with = ids;
        for (const Skin& s : found)
            if (problem.empty() && !with.insert(s.id).second) problem = "такой id уже есть: " + s.id;
        // The window takes a costume's sets and palettes from one kit.
        if (problem.empty() && !found_kits.empty() && !dressed.insert(found_kits[0].hero_id + "/" + found_kits[0].costume).second)
            problem = "у этого костюма уже есть комплект в другой папке";
        if (!problem.empty()) {
            if (problems) problems->push_back("«" + dir.filename().u8string() + "»: " + problem);
            continue;
        }
        ids.swap(with);
        std::move(found.begin(), found.end(), std::back_inserter(skins));
        if (kits) std::move(found_kits.begin(), found_kits.end(), std::back_inserter(*kits));
    }
    return skins;
}
