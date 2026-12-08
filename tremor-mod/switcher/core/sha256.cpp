#include "sha256.h"

#include <fstream>
#include <stdexcept>
#include <vector>

extern "C" {
#include "sha256/sha256.h"
}

static std::string to_hex(const BYTE* digest) {
    static const char* digits = "0123456789abcdef";
    std::string out(2 * SHA256_BLOCK_SIZE, '0');
    for (int i = 0; i < SHA256_BLOCK_SIZE; ++i) {
        out[2 * i] = digits[digest[i] >> 4];
        out[2 * i + 1] = digits[digest[i] & 15];
    }
    return out;
}

std::string sha256_hex(const uint8_t* data, size_t size) {
    SHA256_CTX ctx;
    BYTE digest[SHA256_BLOCK_SIZE];
    sha256_init(&ctx);
    if (size) sha256_update(&ctx, data, size);
    sha256_final(&ctx, digest);
    return to_hex(digest);
}

std::string sha256_file(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + file.u8string());
    SHA256_CTX ctx;
    sha256_init(&ctx);
    std::vector<char> buf(1 << 20);
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        if (in.gcount() > 0) sha256_update(&ctx, reinterpret_cast<const BYTE*>(buf.data()), static_cast<size_t>(in.gcount()));
    }
    if (!in.eof()) throw std::runtime_error("read error in " + file.u8string());
    BYTE digest[SHA256_BLOCK_SIZE];
    sha256_final(&ctx, digest);
    return to_hex(digest);
}
