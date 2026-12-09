#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

// Errors come back as short Russian phrases: they end up in messages of the switcher window.
bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error);
bool read_file(const std::filesystem::path& file, std::vector<uint8_t>* data, std::string* error);
// Flushes to disk before returning: the file is about to replace a game package.
bool write_file(const std::filesystem::path& file, const std::vector<uint8_t>& data, std::string* error);
