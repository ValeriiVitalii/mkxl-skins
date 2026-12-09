#pragma once

#include "testutil.h"

namespace testutil {

// A fake game shared by state_test and apply_test.
// Tremor has P1..P3. Skin "a" changes all three; skin "b" changes P1 and P3, with P3 the same as in "a".
// With reptile, Reptile's skin "r" changes Q1 and P2, a package it shares with Tremor.
struct World {
    TempDir tmp;
    std::filesystem::path asset, skins, originals;
    std::vector<uint8_t> o1, o2, o3, a1, a2, s3, b1, q1o, q1, r2;

    explicit World(bool reptile = false)
        : asset(tmp.path() / "Asset"), skins(tmp.path() / "Skins"), originals(skins / "_originals") {
        o1 = random_bytes(256 * 1024, 1);
        o2 = random_bytes(64 * 1024, 2);
        o3 = random_bytes(128 * 1024, 3);
        a1 = changed(o1, 10000, 0xA1);
        a2 = changed(o2, 2000, 0xA2);
        s3 = changed(o3, 50000, 0x53);
        b1 = changed(o1, 70000, 0xB1);
        write_bytes(asset / "P1.xxx", o1);
        write_bytes(asset / "P2.xxx", o2);
        write_bytes(asset / "P3.xxx", o3);
        write_skin(skins, "a", "a", "Tremor", {{"P1.xxx", o1, a1}, {"P2.xxx", o2, a2}, {"P3.xxx", o3, s3}});
        write_skin(skins, "b", "b", "Tremor", {{"P1.xxx", o1, b1}, {"P3.xxx", o3, s3}});
        if (reptile) {
            q1o = random_bytes(80 * 1024, 4);
            q1 = changed(q1o, 100, 0x01);
            r2 = changed(o2, 30000, 0x22);
            write_bytes(asset / "Q1.xxx", q1o);
            write_skin(skins, "r", "r", "Reptile", {{"Q1.xxx", q1o, q1}, {"P2.xxx", o2, r2}});
        }
    }

    std::vector<uint8_t> file(const std::string& name) const { return read_bytes(asset / name); }
};

}  // namespace testutil
