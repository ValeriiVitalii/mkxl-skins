// make test-real: the kits the installer takes and every packed skin in ../dist/Skins against the original packages in
// ../backup.
#include <map>
#include <set>

#include "apply.h"
#include "doctest/doctest.h"
#include "fsutil.h"
#include "sha256.h"
#include "skin.h"

TEST_CASE("real skins: the C++ patcher gives the packer's result for every package") {
    size_t built = 0;
    for (const char* dir : {"../dist/Skins", "../../heroes/tremor/build/kit/menu", "../../heroes/raiden/build/kit/menu"}) {
        if (!std::filesystem::is_directory(dir)) {
            MESSAGE("not built here: " << std::string(dir));
            continue;
        }
        ++built;
        std::vector<std::string> problems;
        std::vector<Skin> skins = load_skins(dir, &problems);
        for (const std::string& p : problems) MESSAGE(p);
        CHECK(problems.empty());
        CHECK(!skins.empty());
        std::map<std::string, std::vector<uint8_t>> originals;
        std::set<std::string> checked;  // combinations of a kit share most of their files
        for (const Skin& s : skins) {
            for (const PackageEntry& p : s.packages) {
                if (!checked.insert(s.dir.u8string() + p.file + p.result_sha256).second) continue;
                INFO(s.id << " " << p.file);
                std::vector<uint8_t>& original = originals[p.file];
                std::string error;
                if (original.empty()) REQUIRE(read_file(std::filesystem::path("../backup") / p.file, &original, &error));
                CHECK(sha256_hex(original.data(), original.size()) == p.original_sha256);
                std::vector<uint8_t> result = make_result(s, p, original);
                CHECK(result.size() == p.size);
                CHECK(sha256_hex(result.data(), result.size()) == p.result_sha256);
            }
        }
        MESSAGE(std::string(dir) << ": skins " << skins.size() << ", files " << checked.size());
    }
    CHECK(built > 0);
}
