#pragma once
#include <map>
#include "core/SgrsFormat.h"
#include "world/BsaReader.h"
#include "world/SeasonalGrass.h"
#include <span>

namespace snan::pipeline
{
struct GrassCookOptions
{
    uint32_t thinningStride = 3;
    float scaleBoost = 1.15f;
    uint32_t maxCells = 0;
    unsigned threads = 6;
    // Seasons of Skyrim caches hold one file per season: win, spr, sum or aut.
    // An explicit choice also wins over an unseasoned file.
    std::string season;
    bool skipMalformedCells{};
    const world::SeasonalGrass* ground{};
};

struct GrassCookStats
{
    uint64_t rawInstances{}, retainedTufts{};
    size_t referencedNifs{}, cookedNifs{}, cappedNifs{};
    std::vector<std::string> diffusePaths, skippedMeshes;
    std::vector<std::string> skippedCells;
    std::map<std::string, size_t> seasons; // Cells taken from each variant. Empty key: unseasoned.
    std::vector<std::string> sources; // Virtual names only, for the profile freshness check.
    bool unread{}; // A file is there but could not be read, which may be over by the next time.
    bool seasonalGround{};
};

// Count cells that had to use a different cache, including unseasoned files.
std::string WinterGrassNotice(const GrassCookStats &stats);

// Candidate paths for stacked diffuse/normal grass textures. All consumers in the
// diffuse atlas must be grass meshes using the full vertical texture range.
std::vector<std::string> FullHeightGrassTextures(const SgrsGrassCache &grass,
                                                std::span<const std::string> objectTextures);

// Every diffuse used by grass and by no object, whatever its UV range.
std::vector<std::string> GrassOnlyTextures(const SgrsGrassCache &grass, std::span<const std::string> objectTextures);

// Marks complex grass meshes whose diffuse sheet is shared with a world object
// (so diffuse.satl keeps full height) with kSgrsMeshUncroppedComplex. Returns the
// number of meshes whose flag changed.
size_t MarkUncroppedComplexGrass(SgrsGrassCache &grass, std::span<const std::string> objectTextures);

// An empty grassDir selects the winning loose grass files in the mounted MO2 VFS.
// Throws on invalid options or corrupt cell data. Output is replaced on success.
void BuildDistantGrassCache(const std::filesystem::path &grassDir, std::string_view worldspaceName,
                            const world::VirtualFileSystem &vfs, const GrassCookOptions &opts,
                            SgrsGrassCache &outCache, GrassCookStats &outStats);

// Within one shared mount and recipe, only the season selector differs.
bool SameGrassCells(const std::filesystem::path &grassDir, std::string_view worldspaceName,
                    const world::VirtualFileSystem &vfs, const GrassCookOptions &opts, std::string_view baseSeason);
// Link the finalized base file. The seasonal atlas can still replace the link with a private file.
bool LinkBaseGrass(const std::filesystem::path &base, const std::filesystem::path &folder,
                   SgrsGrassCache &cache, bool withInstances);

// Cooker-only record beside grass.sgrs (grass.sidx) of every file it was made from. Written only if each
// one can be told from a changed one and has not changed since `started` (FILETIME clock).
void SaveGrassIndex(const std::filesystem::path &folder, std::string_view worldspaceName,
                    const world::VirtualFileSystem &vfs, const GrassCookOptions &opts, const SgrsGrassCache &cache,
                    const GrassCookStats &stats, uint64_t started);
// Takes grass.sgrs and its record from an earlier folder when none of its inputs changed.
// Only the optional grass card bake needs the instances. False if it has to be built.
bool ReuseGrassCache(const std::filesystem::path &previous, const std::filesystem::path &folder,
                     std::string_view worldspaceName, const world::VirtualFileSystem &vfs, const GrassCookOptions &opts,
                     bool link, SgrsGrassCache &outCache, GrassCookStats &outStats, bool withInstances = false);
}
