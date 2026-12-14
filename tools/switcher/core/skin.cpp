#include "skin.h"

#include <algorithm>
#include <fstream>
#include <set>

#include "nlohmann/json.hpp"

namespace fs = std::filesystem;

namespace {

// Names from skin.json end up in paths under Asset/ and the skin folder, so only plain file names pass.
bool plain_name(const std::string& name) {
    if (name.empty() || name[0] == '.') return false;
    return std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' ||
               c == '.';
    });
}

bool ends_with(const std::string& s, const std::string& tail) {
    return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

bool is_sha256(const nlohmann::json& v) {
    if (!v.is_string()) return false;
    const std::string& s = v.get_ref<const std::string&>();
    return s.size() == 64 && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

bool text(const nlohmann::json& j, const char* key) { return j.contains(key) && j[key].is_string() && !j[key].get_ref<const std::string&>().empty(); }

// Returns an empty string when the folder holds a valid skin, otherwise what is wrong with it.
std::string read_skin(const fs::path& dir, Skin& skin) {
    std::ifstream in(dir / "skin.json", std::ios::binary);
    if (!in) return "нет skin.json";
    nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return "skin.json не читается как JSON";
    if (!j.contains("format") || j["format"] != 1) return "skin.json другого формата, нужен формат 1";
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
        if (!plain_name(file) || !ends_with(file, ".xxx")) return "недопустимое имя пакета " + file;
        if (!p.is_object() || !p.contains("size") || !p["size"].is_number_unsigned() || !is_sha256(p.value("original_sha256", nlohmann::json())) ||
            !is_sha256(p.value("result_sha256", nlohmann::json())) || !text(p, "patch"))
            return "неполное описание пакета " + file;
        std::string patch = p["patch"];
        if (!plain_name(patch)) return "недопустимое имя патча " + patch;
        std::error_code ec;
        if (!fs::is_regular_file(dir / patch, ec)) return "нет файла патча " + patch;
        skin.packages.push_back({file, p["size"].get<uint64_t>(), p["original_sha256"], p["result_sha256"], patch});
    }
    std::error_code ec;
    if (fs::is_regular_file(dir / "preview.jpg", ec)) skin.preview = dir / "preview.jpg";
    if (fs::is_regular_file(dir / "preview_option.jpg", ec)) skin.preview_option = dir / "preview_option.jpg";
    if (fs::is_regular_file(dir / "preview_both.jpg", ec)) skin.preview_both = dir / "preview_both.jpg";
    return "";
}

}  // namespace

std::vector<Skin> load_skins(const fs::path& skins_dir, std::vector<std::string>* problems) {
    std::vector<Skin> skins;
    std::error_code ec;
    if (!fs::is_directory(skins_dir, ec)) return skins;
    std::vector<fs::path> dirs;
    for (const auto& e : fs::directory_iterator(skins_dir, ec)) {
        std::error_code type_ec;
        if (e.is_directory(type_ec) && e.path().filename().u8string().rfind('_', 0) != 0) dirs.push_back(e.path());
    }
    std::sort(dirs.begin(), dirs.end());
    std::set<std::string> ids;
    for (const fs::path& dir : dirs) {
        Skin skin;
        std::string problem = read_skin(dir, skin);
        if (problem.empty() && !ids.insert(skin.id).second) problem = "такой id уже есть у другой папки: " + skin.id;
        if (!problem.empty()) {
            if (problems) problems->push_back("«" + dir.filename().u8string() + "»: " + problem);
            continue;
        }
        skins.push_back(std::move(skin));
    }
    return skins;
}
