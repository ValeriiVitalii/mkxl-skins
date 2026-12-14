#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

std::string sha256_hex(const uint8_t* data, size_t size);
std::string sha256_file(const std::filesystem::path& file);
