#pragma once

#include <filesystem>
#include <string>

void log_open(const std::filesystem::path& file);
void log_line(const std::string& utf8);
