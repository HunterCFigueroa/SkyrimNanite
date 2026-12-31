// Adds an ordinary seasonal bake to a finished world as a small folder inside it.
//   snan_add_season <world folder> <seasonal bake's world folder> win|spr|sum|aut
// Both must come from the same profile. The folder keeps only the meshes and texture slices
// that the world does not already have. Delete it to remove the season again.
#include "pipeline/BinaryFile.h"
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/ProfileSources.h"
#include "world/SeasonSwaps.h"
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
namespace fs = std::filesystem;
using namespace snan;
using namespace snan::pipeline;
namespace {
bool same(const fs::path& a, const fs::path& b) {
    if (!fs::exists(b) || fs::file_size(a) != fs::file_size(b)) return false;
    std::vector<char> x(size_t(fs::file_size(a))), y(x.size());
    std::ifstream(a, std::ios::binary).read(x.data(), std::streamsize(x.size()));
    std::ifstream(b, std::ios::binary).read(y.data(), std::streamsize(y.size()));
    return x == y;
}
} // namespace
int wmain(int argc, wchar_t** argv) try {
    if (argc != 4) {
        std::cerr << "Usage: snan_add_season <world folder> <seasonal bake's world folder> win|spr|sum|aut\n";
        return 2;
    }
    const fs::path world = argv[1], from = argv[2], season = argv[3];
    if (!world::IsSeason(season.string())) throw std::runtime_error("The season must be win, spr, sum or aut");
    const auto base = LoadProfileSources(world / "world.ssrc"), extra = LoadProfileSources(from / "world.ssrc");
    // The load order hash also covers the season's rules, so it always differs. The same plugin and
    // archive files in the same slots are what matters.
    if (base.world != extra.world || base.full != extra.full || base.light != extra.light ||
        base.plugins != extra.plugins || base.archives != extra.archives)
        throw std::runtime_error("The two bakes come from different worlds or load orders");
    const auto target = world / season;
    if (fs::exists(target)) throw std::runtime_error("This world already has that season: " + target.string());
    // A half-written season must never be found by the plugin, which looks for the final name.
    const auto work = world / (season.wstring() + L".tmp");
    fs::remove_all(work);
    fs::create_directories(work / "meshes");
    try {
        uintmax_t bytes = 0;
        // The .sidx indices only help a later bake of the same folder.
        for (const auto* name : {"world.swld", "world.sman", "world.ssrc", "world.smtl", "world.spar", "world.semi",
                                 "world.sani", "world.sfx", "world.slit", "world.land", "land.satl", "terrain.sthf",
                                 "world.svt", "world.svm", "terrain-diffuse.satl", "terrain-normal.satl",
                                 "mountains.sthf", "grass.sgrs", "grass.slod", "season.txt", "city-buildings.txt", "build.json"}) {
            if (!fs::exists(from / name)) continue;
            fs::copy_file(from / name, work / name);
            bytes += fs::file_size(work / name);
        }
        for (const auto* name : {"diffuse.satl", "normal.satl"}) {
            if (!fs::exists(from / name)) continue;
            const auto atlas = SnanTextureAtlas::Load(from / name);
            const auto own = atlas.SaveShared(work / name);
            bytes += fs::file_size(work / name);
            std::cout << name << ": " << own << " of " << atlas.paths.size() << " slices are new\n";
        }
        size_t added = 0;
        for (const auto& e : fs::directory_iterator(from / "meshes")) {
            if (e.path().extension() != ".snan") continue;
            // Named by the hash of their source. Two bakes can still simplify one slightly differently.
            if (same(e.path(), world / "meshes" / e.path().filename())) continue;
            fs::copy_file(e.path(), work / "meshes" / e.path().filename());
            bytes += e.file_size();
            ++added;
        }
        (void)LoadProfileSources(work / "world.ssrc");
        fs::rename(work, target);
        std::cout << season.string() << ": " << added << " new meshes, " << bytes / 1000000 << " MB added\n";
    } catch (...) {
        std::error_code ec;
        fs::remove_all(work, ec);
        throw;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
