#include "file_stamps.h"

namespace fs = std::filesystem;

bool FileStamps::changed(const fs::path& file) {
    std::error_code ec;
    std::pair<uintmax_t, int64_t> stamp{fs::file_size(file, ec),
                                        static_cast<int64_t>(fs::last_write_time(file, ec).time_since_epoch().count())};
    auto [it, fresh] = seen_.try_emplace(file.u8string(), stamp);
    if (fresh) return true;
    if (it->second == stamp) return false;
    it->second = stamp;
    return true;
}
