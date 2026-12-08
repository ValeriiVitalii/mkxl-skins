#include "log.h"

#include <windows.h>

#include <cstdio>
#include <fstream>
#include <mutex>

static std::mutex g_mutex;
static std::ofstream g_out;

void log_open(const std::filesystem::path& file) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_out.open(file, std::ios::binary | std::ios::app);
}

void log_line(const std::string& utf8) {
    SYSTEMTIME t;
    GetLocalTime(&t);
    char stamp[32];
    std::snprintf(stamp, sizeof stamp, "%04d-%02d-%02d %02d:%02d:%02d.%03d ", t.wYear, t.wMonth, t.wDay, t.wHour,
                  t.wMinute, t.wSecond, t.wMilliseconds);
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_out) return;
    g_out << stamp << utf8 << "\n";
    g_out.flush();
}
