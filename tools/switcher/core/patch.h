#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

// Format: see skinpatch.py in the project root, the reference implementation.
class PatchError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Fills out with length bytes of the pool, false when they lie outside it or cannot be read.
using PoolReader = std::function<bool(uint64_t offset, size_t length, uint8_t* out)>;

// The pool is read piece by piece: a kit's one takes a hundred megabytes, a patch needs a few of them.
std::vector<uint8_t> apply_patch(const std::vector<uint8_t>& source, const std::vector<uint8_t>& patch,
                                 const PoolReader& pool = nullptr);
