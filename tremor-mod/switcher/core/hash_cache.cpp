#include "hash_cache.h"

#include <fstream>

#include "fsutil.h"
#include "nlohmann/json.hpp"
#include "sha256.h"

namespace fs = std::filesystem;

HashCache::HashCache(fs::path cache_file) : file_(std::move(cache_file)) {
    std::ifstream in(file_, std::ios::binary);
    if (!in) return;
    nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (!j.is_object()) return;
    for (const auto& [path, e] : j.items()) {
        if (!e.is_object() || !e.contains("size") || !e.contains("mtime") || !e.contains("sha256")) continue;
        if (!e["size"].is_number_unsigned() || !e["mtime"].is_number_integer() || !e["sha256"].is_string()) continue;
        entries_[path] = {e["size"].get<uint64_t>(), e["mtime"].get<int64_t>(), e["sha256"].get<std::string>()};
    }
}

std::string HashCache::sha256(const fs::path& file) {
    uint64_t size = fs::file_size(file);
    int64_t mtime = static_cast<int64_t>(fs::last_write_time(file).time_since_epoch().count());
    std::string key = file.u8string();
    auto it = entries_.find(key);
    if (it != entries_.end() && it->second.size == size && it->second.mtime == mtime) return it->second.sha256;
    std::string hex = sha256_file(file);
    ++computed_;
    entries_[key] = {size, mtime, hex};
    return hex;
}

void HashCache::save() {
    nlohmann::json j = nlohmann::json::object();
    for (const auto& [path, e] : entries_) j[path] = {{"size", e.size}, {"mtime", e.mtime}, {"sha256", e.sha256}};
    fs::path tmp = file_;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out << j.dump(1);
        if (!out) return;
    }
    std::string error;
    if (!replace_file(tmp, file_, &error)) {
        std::error_code ec;
        fs::remove(tmp, ec);
    }
}
