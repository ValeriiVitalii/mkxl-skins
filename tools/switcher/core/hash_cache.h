#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>

// SHA-256 of game packages keyed by path, size and modification time, so the window opens without rehashing
// 140 MB every time. Steam's file verification rewrites files, which changes the time.
class HashCache {
public:
    explicit HashCache(std::filesystem::path cache_file);
    std::string sha256(const std::filesystem::path& file);
    void save();
    size_t computed() const { return computed_; }

private:
    struct Entry {
        uint64_t size;
        int64_t mtime;
        std::string sha256;
    };
    std::filesystem::path file_;
    std::map<std::string, Entry> entries_;
    size_t computed_ = 0;
};
