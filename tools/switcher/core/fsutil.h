#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

// Errors come back as short Russian phrases: they end up in messages of the switcher window.
bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error);
bool read_file(const std::filesystem::path& file, std::vector<uint8_t>* data, std::string* error);

// Parts of a file too big to read whole.
class RangeReader {
public:
    explicit RangeReader(const std::filesystem::path& file);
    ~RangeReader();
    RangeReader(const RangeReader&) = delete;
    RangeReader& operator=(const RangeReader&) = delete;
    // False when the file does not have that many bytes there.
    bool read(uint64_t offset, size_t length, uint8_t* out);

private:
    FILE* file_;
};

// Flushes to disk before returning: the file is about to replace a game package.
bool write_file(const std::filesystem::path& file, const std::vector<uint8_t>& data, std::string* error);
