#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <utility>

// Remembers the size and modification time each file had when it was last read, so a file rewritten under the same
// name (a rebuilt skin's preview) is read again.
class FileStamps {
public:
    // True the first time a file is seen and whenever it differs from the previous call; a missing file counts as one
    // more version, so its failure is reported once and the file is read when it appears.
    bool changed(const std::filesystem::path& file);

private:
    std::map<std::string, std::pair<uintmax_t, int64_t>> seen_;
};
