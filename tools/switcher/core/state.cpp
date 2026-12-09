#include "state.h"

#include <map>

namespace fs = std::filesystem;

std::set<std::string> hero_packages(const std::vector<Skin>& skins, const std::string& hero_id) {
    std::set<std::string> files;
    for (const Skin& s : skins)
        if (s.hero_id == hero_id)
            for (const PackageEntry& p : s.packages) files.insert(p.file);
    return files;
}

HeroState detect_state(const std::vector<Skin>& skins, const std::string& hero_id, const fs::path& asset_dir,
                       HashCache& cache) {
    std::map<std::string, std::set<std::string>> originals;
    for (const Skin& s : skins)
        if (s.hero_id == hero_id)
            for (const PackageEntry& p : s.packages) originals[p.file].insert(p.original_sha256);
    std::map<std::string, std::string> current;
    for (const auto& [file, hashes] : originals) {
        try {
            current[file] = cache.sha256(asset_dir / file);
        } catch (const std::exception&) {
            return {HeroStateKind::Modified, ""};
        }
    }
    auto is_original = [&](const std::string& file) { return originals[file].count(current[file]) > 0; };

    bool all_original = true;
    for (const auto& [file, hash] : current) all_original = all_original && is_original(file);
    if (all_original) return {HeroStateKind::Default, ""};

    for (const Skin& s : skins) {
        if (s.hero_id != hero_id) continue;
        std::map<std::string, const PackageEntry*> mine;
        for (const PackageEntry& p : s.packages) mine[p.file] = &p;
        bool match = true;
        for (const auto& [file, hash] : current) {
            auto it = mine.find(file);
            match = match && (it != mine.end() ? hash == it->second->result_sha256 : is_original(file));
        }
        if (match) return {HeroStateKind::Skin, s.id};
    }
    return {HeroStateKind::Modified, ""};
}
