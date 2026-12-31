#pragma once

#include "BaseSwaps.h"
#include "SeasonSwaps.h"
#include "EmittanceCatalog.h"
#include "StaticLight.h"
#include "TerrainShadow.h"
#include "../core/AlternateTexture.h"
#include <memory>
#include <unordered_map>
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <span>
#include <vector>

namespace snan::world {
struct ParentCatalog;
struct QuestTreePlan;
struct LandSurface;
struct SeasonalGrass;
enum class FormType : uint32_t { Static, Tree, MovableStatic, Activator, Door, Furniture, Container };
// Normalized virtual NIF path. Shared by the scanner and older SWLD readers.
bool IsAmbientFlightMesh(std::string_view path) noexcept;
struct WorldMesh {
    std::string path;
    FormType type{}; // First placement's type when different base types share a NIF.
    bool operator==(const WorldMesh&) const = default;
};
struct WorldInstance {
    uint32_t formId{}, baseFormId{}, meshIndex{}, worldspaceFormId{};
    std::array<float, 3> pos{}, rot{};
    float scale{1.f};
    int32_t cellX{}, cellY{};
    uint32_t flags{}, enableParentFormId{}, enableParentFlags{};
    FormType type{};
    uint32_t hasXlod{};
    std::array<float, 3> distantLodData{};
    bool operator==(const WorldInstance&) const = default;
};
// Only consider complete static exterior shells. Restrict the classifier to
// the direct, normalized Whiterun building folder. Reject variant and LOD paths.
inline constexpr std::string_view cityBuildingFolder = "meshes\\architecture\\whiterun\\wrbuildings\\";
inline bool IsCityHouseFamily(std::string_view path) noexcept {
    if (!path.starts_with(cityBuildingFolder) || !path.ends_with(".nif")) return false;
    path.remove_prefix(cityBuildingFolder.size());
    return path.starts_with("wr") && path.contains("house") && !path.contains('\\');
}
inline bool IsCityHousePath(std::string_view path) noexcept {
    if (!IsCityHouseFamily(path)) return false;
    path.remove_prefix(cityBuildingFolder.size());
    path.remove_suffix(4);
    if (path.contains("lod") ||
        path.back() < '0' || path.back() > '9') return false;
    for (char c : path)
        if (!(c >= 'a' && c <= 'z') && !(c >= '0' && c <= '9')) return false;
    return true;
}
inline constexpr uint32_t maxCityHouses = 32;
// Separate from native placements. The exemplar is a distinct, retained Tamriel
// static that already needs the same mesh. It is never moved or overridden.
struct CityHouse {
    WorldInstance child;
    uint32_t exemplar{};
    uint64_t sourceHash{};
    bool operator==(const CityHouse&) const = default;
};
struct BaseModel {
    uint32_t formId{};
    FormType type{};
    std::string path, editorId;
    std::array<std::string, 4> distantLod;
    uint32_t directionalMaterial{};
    bool consideredSnow{}; // Scan only. The whole object is snow.
    float maxAngle{};
    uint32_t recordFlags{};
    bool customAppearance{};
    bool ambientFlight{};
    uint32_t winningSlot{};
    // Only populated on explicit city or landscape scans after TXST and STAT overrides.
    // Generic matches must continue to reject customAppearance.
    std::vector<AlternateTexture> alternateTextures;
};
// Scan-only. A proposal is not a placement until all its geometry and textures have cooked.
struct CityPart {
    WorldInstance instance;
    std::string path;
    uint64_t sourceHash{}; // Raw NIF hash retained for the approved geometry gate.
    std::vector<AlternateTexture> alternateTextures;
};
struct AlternateMesh {
    std::string path;
    uint64_t sourceHash{}, cookedHash{};
    std::vector<AlternateTexture> textures;
};
inline bool IsLandscapeMesh(std::string_view path) noexcept {
    // PGPatcher moves patched landscape models into meshes\_pgpatcher_dups\<digits>\landscape\...
    constexpr std::string_view moved = "meshes\\_pgpatcher_dups\\";
    if (path.starts_with(moved)) {
        size_t i = moved.size();
        while (i < path.size() && path[i] >= '0' && path[i] <= '9') ++i;
        if (i == moved.size()) return false;
        path.remove_prefix(i);
        return path.starts_with("\\landscape\\") && path.ends_with(".nif") &&
               !path.contains("..") && !path.contains(':') && !path.contains("\\\\");
    }
    return path.starts_with("meshes\\landscape\\") && path.ends_with(".nif") &&
           !path.contains("..") && !path.contains(':') && !path.contains("\\\\");
}
struct CityBuilding {
    WorldInstance proxy;
    std::vector<CityPart> parts;
    std::vector<CityPart> dependencies; // Already present in the parent world.
    std::string rejection;
    uint64_t proxySourceHash{};
    bool keepAnchor{}; // Matched parent/child anchor. Add only its verified missing piece.
    uint32_t requiredDetail{}; // Set only for supplements conditional on a preceding replacement.
};
struct SnowProjection {
    uint32_t baseFormId{};
    float maxAngle{}, strength{};
    bool operator==(const SnowProjection&) const = default;
};
// Skyrim.esm 0006AE38 (SnowLODMaterialHD). Defaults also apply to older caches.
struct SnowLodMaterial {
    float falloffScale{0.45f}, falloffBias{0.25f}, noiseUvScale{50.f};
    bool operator==(const SnowLodMaterial&) const = default;
    bool valid() const {
        // The global fallback has 12 bits per value in EncodeSnowProjection. Bias reserves 1 for
        // negative values and another 0.25 for the light class.
        constexpr float maxFixed = 4095.f / 1024.f;
        return falloffScale >= 0 && falloffScale <= maxFixed &&
               falloffBias >= -1 && falloffBias <= maxFixed - 1.25f &&
               noiseUvScale >= 1 && noiseUvScale <= 4095;
    }
};
// One MATO as the game's snow layer uses it. bumpScale multiplies the tilt of the surface's own
// normal map in the lighting (the record's normal dampener): 0.4 on most objects, 1.5 on mountains.
struct SnowLayerMaterial {
    SnowLodMaterial falloff;
    float bumpScale{1.f};
    bool operator==(const SnowLayerMaterial&) const = default;
    bool valid() const { return falloff.valid() && bumpScale >= 0 && bumpScale <= 16; }
};
inline constexpr char projectedNoisePath[] = R"(textures\effects\projectednoise.dds)";
inline constexpr char projectedDiffusePath[] = R"(textures\effects\projecteddiffuse.dds)";
// Scan-only provenance, including one reproducible example per XESP rule.
struct ParentLinkStats {
    uint32_t count{}, firstChild{}, firstParent{}, firstControl{};
    void record(uint32_t child, uint32_t parent, uint32_t control) noexcept {
        if (count == 0) {
            firstChild = child;
            firstParent = parent;
            firstControl = control;
        }
        ++count;
    }
};
struct UnresolvedParentLink {
    uint32_t parentFormId{}, flags{}, count{}, firstChildFormId{};
    std::string_view reason;
    std::string ownerPlugin, winningPlugin;
};
struct ScanStats {
    uint64_t plugins{}, refsSeen{}, deleted{}, disabled{}, editorMarkers{}, active{}, uniqueNifs{}, trees{}, statics{};
    double parseMs{};
    ParentLinkStats noncanonicalMarker, temporaryParent;
    std::vector<UnresolvedParentLink> unresolvedParents; // Grouped by parent, flags and reason. Scan only.
    uint64_t swapped{}, swapRules{}, swapUnresolved{};
    // Seasons of Skyrim. Hidden objects have a season model with nothing in it.
    uint64_t seasonSwapped{}, seasonHidden{}, seasonLand{}, seasonSnow{}, seasonRules{}, seasonUnresolved{};
};
struct ScannedWorldspace {
    uint64_t loadOrderHash{};
    uint32_t worldspaceFormId{};
    std::string worldspaceEditorId; // Scan-only winning WRLD EDID (not persisted in SWLD).
    std::vector<WorldMesh> meshes;
    std::vector<WorldInstance> instances;
    // Sparse, sorted by winning STAT form, since snowy and bare placements can share one NIF.
    std::vector<SnowProjection> snow;
    SnowLodMaterial snowLod;
    // The winning MATO's own values, parallel to `snow`. Empty in caches older than SWLD v5.
    std::vector<SnowLayerMaterial> snowMaterials;
    // Scan metadata (not persisted in SWLD).
    std::vector<BaseModel> bases;
    ScanStats stats;
    // Only the integrated scanner/cooker needs to know how to build an alias.
    std::unordered_map<uint32_t, AlternateMesh> alternateMeshes;
    // Only a nonempty, validated cityHouses table is persisted (SWLD v4).
    std::vector<CityHouse> houseCandidates;
    std::vector<CityHouse> cityHouses;
    // Opt-in, scan-only proof. Never infer the absence of script or parent
    // metadata from an ordinary SWLD. Sorted winning REFRs, not base IDs.
    std::vector<uint32_t> terrainStatics;
    // Scan only. The default HD snow material must permit the unmodified projected diffuse.
    bool plainSnowProjector{};
    // Scan only. Single-pass SnowLODMaterialHD RGB tint (ProjectedUVParams2.xyz) when valid.
    // Present for both unmodified vanilla (1,1,1) and tinted single-pass snow shader ESPs.
    std::optional<std::array<float, 3>> snowProjectorTint;
    // Scan only. The model whose diffuse the game uses for most of its projected snow.
    std::string snowModel;
    // Opt-in scan data sorted by winning REFR. Never part of SWLD mesh placement.
    std::vector<StaticLight> staticLights;
};
struct WorldspaceSummary {
    uint32_t formId{};
    std::string editorId;
    std::string ownerPlugin;
    uint32_t parentWorld{};
    uint16_t parentUseFlags{};
    uint8_t flags{}; // WRLD DATA byte: bit 0 = kSmallWorld, bit 3 = kNoLODWater, bit 4 = kNoLandscape
    uint32_t cellCount{};
    uint32_t landCellCount{};
    uint32_t refCount{};
    int32_t minCellX{}, maxCellX{}, minCellY{}, maxCellY{};
    bool outOfActiveCellWindow{};
    bool hasLodCandidate{};
};
// Missing masters suppress the affected plugin's records, preserving its slot.
// With warnings, also skip malformed individual WRLDs with known record/group boundaries.
std::vector<WorldspaceSummary> EnumerateWorldspaces(const std::vector<std::filesystem::path>& plugins,
                                                    std::span<const std::string> omittedRecords = {},
                                                    std::vector<std::string>* warnings = nullptr);
// Resolve an EditorID without counting every world's cells and references.
// With warnings, skip malformed individual WRLD records just like EnumerateWorldspaces.
uint32_t FindWorldspaceId(const std::vector<std::filesystem::path>& plugins, std::string_view spec,
                          std::span<const std::string> omittedRecords = {},
                          std::vector<std::string>* warnings = nullptr);
// Resolve a worldspace specifier ("0x0000003C", "04000800", "60", "Tamriel", "DLC2SolstheimWorld").
// Returns 0 for "all", or throws std::runtime_error if unrecognized or ambiguous.
uint32_t ResolveWorldspaceSpec(const std::vector<WorldspaceSummary>& worlds, std::string_view spec,
                               bool allowAll = false);
// Supply plugins in game load order. A master may occupy a later slot. Zero selects all exterior worlds.
// Optional terrain is emitted for one selected exterior world only. No LAND,
// unsupported bounds or an all-world scan return an empty heightfield.
// Optional enable parents include persistent references outside the selected
// world. Only the explicit quest trial can propose additional conditional tree states.
// Missing masters suppress the affected plugin's records. Malformed files still throw.
ScannedWorldspace ScanWorldspace(const std::vector<std::filesystem::path>& plugins,
                                 uint32_t worldspaceFormId = 0x3c,
                                 std::span<const std::string> omittedRecords = {},
                                 std::vector<CityBuilding>* cityBuildings = nullptr,
                                 TerrainHeightfield* terrain = nullptr,
                                 ParentCatalog* parents = nullptr, QuestTreePlan* quest = nullptr,
                                 bool landscapeTextures = false, bool collectTerrainStatics = false,
                                 EmittanceCatalog* emittance = nullptr,
                                 LandSurface* landSurface = nullptr, bool collectStaticLights = false,
                                 std::span<const SwapFile> swapFiles = {},
                                 const SeasonFiles* season = nullptr);

// Compact near-ground landscape albedo summary for a handful of interior 4x4 terrain
// blocks, used by --dark-ground-noise to detect xLODGen tiles already brightened for dark noise.
struct GroundAlbedoSample {
    struct Layer {
        uint32_t diffuseIndex{};
        float weight{};      // Sum of normalized cell area weights across sampled cells.
        float r{}, g{}, b{}; // Sum of (normalizedCellAreaWeight * cellMeanVclrRGB) across sampled cells.
    };
    struct Block {
        int32_t bx{}, by{};
        uint32_t cells{};
        std::vector<Layer> layers;
    };
    std::vector<std::string> diffusePaths; // Normalized "textures\\..."
    std::vector<Block> blocks;
};

// The same scan in two steps: the plugins are read once, and every season finishes from there.
struct ScanOutputs {
    std::vector<CityBuilding>* cityBuildings{};
    TerrainHeightfield* terrain{};
    ParentCatalog* parents{};
    QuestTreePlan* quest{};
    EmittanceCatalog* emittance{};
    LandSurface* landSurface{};
    GroundAlbedoSample* groundSample{};
    SeasonalGrass* seasonalGrass{};
};
struct WorldScanOptions : ScanOutputs { // Here a pointer only asks for that part.
    bool landscapeTextures{}, collectTerrainStatics{}, collectStaticLights{};
    bool seasons{}; // Keep the names that season rules refer to.
    bool lenient{}; // Skip malformed non-target WRLD records/groups with warnings.
    std::span<const SwapFile> swapFiles; // Must outlive the scan.
    bool landMaterials{}; // Optional TX01 and water metadata for virtual terrain.
};
class WorldScan {
public:
    WorldScan(const std::vector<std::filesystem::path>& plugins, uint32_t worldspaceFormId,
              std::span<const std::string> omittedRecords, const WorldScanOptions& options);
    ~WorldScan();
    // Outputs must match the options. Different threads may finish at the same time, except with `last`,
    // which consumes the scan.
    ScannedWorldspace Finish(const ScanOutputs& out, const SeasonFiles* season = nullptr, bool last = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}

