// make test-real: every packed skin in ../dist/Skins against the original packages in ../backup.
#include "doctest/doctest.h"
#include "fsutil.h"
#include "patch.h"
#include "sha256.h"
#include "skin.h"

TEST_CASE("real skins: the C++ patcher gives the packer's result for every package") {
    std::vector<std::string> problems;
    std::vector<Skin> skins = load_skins("../dist/Skins", &problems);
    for (const std::string& p : problems) MESSAGE(p);
    CHECK(problems.empty());
    REQUIRE(skins.size() >= 2);
    for (const Skin& s : skins) {
        for (const PackageEntry& p : s.packages) {
            INFO(s.id << " " << p.file);
            std::vector<uint8_t> original, patch;
            std::string error;
            REQUIRE(read_file(std::filesystem::path("../backup") / p.file, &original, &error));
            REQUIRE(read_file(s.dir / p.patch, &patch, &error));
            CHECK(sha256_hex(original.data(), original.size()) == p.original_sha256);
            std::vector<uint8_t> result = apply_patch(original, patch);
            CHECK(result.size() == p.size);
            CHECK(sha256_hex(result.data(), result.size()) == p.result_sha256);
        }
    }
}
