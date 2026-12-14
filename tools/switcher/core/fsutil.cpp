#include "fsutil.h"

#include <cerrno>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

static std::string describe_errno(int e) {
    switch (e) {
        case EACCES:
        case EPERM: return "нет прав на запись";
        case ENOSPC: return "на диске не хватает места";
        case EROFS: return "диск только для чтения";
        case ENOENT: return "файл не найден";
        default: return std::strerror(e);
    }
}

#ifdef _WIN32
static std::string describe_windows(DWORD e) {
    switch (e) {
        case ERROR_SHARING_VIOLATION:
        case ERROR_LOCK_VIOLATION: return "файл занят игрой";
        case ERROR_ACCESS_DENIED: return "нет прав на запись";
        case ERROR_DISK_FULL:
        case ERROR_HANDLE_DISK_FULL: return "на диске не хватает места";
        case ERROR_WRITE_PROTECT: return "диск только для чтения";
        default: return "ошибка Windows " + std::to_string(e);
    }
}
#endif

static FILE* open_file(const std::filesystem::path& file, bool write) {
#ifdef _WIN32
    return _wfopen(file.c_str(), write ? L"wb" : L"rb");
#else
    return std::fopen(file.c_str(), write ? "wb" : "rb");
#endif
}

bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to, std::string* error) {
#ifdef _WIN32
    if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) return true;
    if (error) *error = describe_windows(GetLastError());
    return false;
#else
    if (std::rename(from.c_str(), to.c_str()) == 0) return true;
    if (error) *error = describe_errno(errno);
    return false;
#endif
}

bool read_file(const std::filesystem::path& file, std::vector<uint8_t>* data, std::string* error) {
    errno = 0;
    FILE* f = open_file(file, false);
    if (!f) {
        if (error) *error = describe_errno(errno);
        return false;
    }
    data->clear();
    uint8_t buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) data->insert(data->end(), buf, buf + n);
    bool ok = !std::ferror(f);
    int e = errno;
    std::fclose(f);
    if (!ok && error) *error = describe_errno(e ? e : EIO);
    return ok;
}

bool write_file(const std::filesystem::path& file, const std::vector<uint8_t>& data, std::string* error) {
    errno = 0;
    FILE* f = open_file(file, true);
    if (!f) {
        if (error) *error = describe_errno(errno);
        return false;
    }
    bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size() && std::fflush(f) == 0;
#ifdef _WIN32
    ok = ok && _commit(_fileno(f)) == 0;
#else
    ok = ok && fsync(fileno(f)) == 0;
#endif
    int e = errno;
    ok = std::fclose(f) == 0 && ok;
    if (!ok) {
        if (error) *error = describe_errno(e ? e : EIO);
        std::error_code ec;
        std::filesystem::remove(file, ec);
    }
    return ok;
}

RangeReader::RangeReader(const std::filesystem::path& file) : file_(open_file(file, false)) {}

RangeReader::~RangeReader() {
    if (file_) std::fclose(file_);
}

bool RangeReader::read(uint64_t offset, size_t length, uint8_t* out) {
#ifdef _WIN32
    if (!file_ || _fseeki64(file_, static_cast<long long>(offset), SEEK_SET) != 0) return false;
#else
    if (!file_ || fseeko(file_, static_cast<off_t>(offset), SEEK_SET) != 0) return false;
#endif
    return std::fread(out, 1, length, file_) == length;
}
