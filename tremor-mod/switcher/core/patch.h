#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

// Format: see skinpatch.py in the project root, the reference implementation.
class PatchError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

std::vector<uint8_t> apply_patch(const std::vector<uint8_t>& source, const std::vector<uint8_t>& patch);
