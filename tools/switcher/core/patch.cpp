#include "patch.h"

#include <algorithm>
#include <cstring>

namespace {

constexpr size_t kHeader = 4 + 4 + 8 + 8;

class Reader {
public:
    explicit Reader(const std::vector<uint8_t>& data) : data_(data) {}
    template <typename T>
    T get() {
        need(sizeof(T));
        T value;
        std::memcpy(&value, data_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return value;
    }
    const uint8_t* take(size_t n) {
        need(n);
        const uint8_t* p = data_.data() + pos_;
        pos_ += n;
        return p;
    }
    bool done() const { return pos_ == data_.size(); }

private:
    void need(size_t n) const {
        if (n > data_.size() - pos_) throw PatchError("patch is truncated");
    }
    const std::vector<uint8_t>& data_;
    size_t pos_ = 0;
};

}  // namespace

std::vector<uint8_t> apply_patch(const std::vector<uint8_t>& source, const std::vector<uint8_t>& patch,
                                 const PoolReader& pool) {
    if (patch.size() < kHeader) throw PatchError("patch is truncated");
    Reader in(patch);
    const uint8_t* magic = in.take(4);
    uint32_t version = in.get<uint32_t>();
    uint64_t source_size = in.get<uint64_t>();
    uint64_t result_size = in.get<uint64_t>();
    if (std::memcmp(magic, "MKXP", 4) != 0 || (version != 1 && version != 2)) throw PatchError("not a skin patch of a known version");
    if (source.size() != source_size) throw PatchError("original size differs from the patch");
    // Game packages are under 100 MB; a larger declared size means a damaged patch, not a reason to allocate it.
    if (result_size > (1ull << 32)) throw PatchError("patch declares an impossible size");

    std::vector<uint8_t> out;
    out.reserve(std::min<uint64_t>(result_size, 512ull << 20));
    for (;;) {
        uint8_t op = in.get<uint8_t>();
        if (op == 0) break;
        uint64_t length;
        const uint8_t* from = nullptr;
        if (op == 1) {
            uint64_t offset = in.get<uint64_t>();
            length = in.get<uint32_t>();
            if (offset > source.size() || length > source.size() - offset)
                throw PatchError("patch copies past the end of the original");
            from = source.data() + offset;
        } else if (op == 2) {
            length = in.get<uint32_t>();
            from = in.take(length);
        } else if (op == 3) {
            length = in.get<uint32_t>();
        } else if (op == 4 && version == 2) {
            uint64_t offset = in.get<uint64_t>();
            length = in.get<uint32_t>();
            if (length > result_size - out.size()) throw PatchError("patch result is longer than declared");
            size_t at = out.size();
            out.resize(at + length);
            if (!pool || !pool(offset, length, out.data() + at)) throw PatchError("patch needs bytes the pool does not have");
            continue;
        } else {
            throw PatchError("unknown patch command");
        }
        if (length > result_size - out.size()) throw PatchError("patch result is longer than declared");
        if (from)
            out.insert(out.end(), from, from + length);
        else
            out.resize(out.size() + length, 0);
    }
    if (!in.done()) throw PatchError("extra bytes after the end of the patch");
    if (out.size() != result_size) throw PatchError("patch result is shorter than declared");
    return out;
}
