#pragma once
#include "ActiveCellMask.h"
#include <array>
#include <cctype>
#include <cstdint>
#include <string_view>

namespace snan::skse {

// Generated LOD/occlusion plugins whose sole presence in a child worldspace cell
// does not represent authored city geometry or terrain.
inline bool IsDynDolodPluginName(std::string_view name) noexcept {
    if (const auto slash = name.find_last_of("\\/"); slash != name.npos)
        name.remove_prefix(slash + 1);
    const auto eq = [](std::string_view a, std::string_view b) noexcept {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto ca = static_cast<unsigned char>(a[i]);
            const auto cb = static_cast<unsigned char>(b[i]);
            if (static_cast<unsigned char>(std::tolower(ca)) != cb) return false;
        }
        return true;
    };
    return eq(name, "dyndolod.esm") || eq(name, "dyndolod.esp");
}

inline bool IsGeneratedLodPluginName(std::string_view name) noexcept {
    if (IsDynDolodPluginName(name)) return true;
    if (const auto slash = name.find_last_of("\\/"); slash != name.npos)
        name.remove_prefix(slash + 1);
    constexpr std::string_view occ = "occlusion.esp";
    if (name.size() != occ.size()) return false;
    for (std::size_t i = 0; i < occ.size(); ++i) {
        if (static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(name[i]))) !=
            static_cast<unsigned char>(occ[i]))
            return false;
    }
    return true;
}

struct ChildCellEvidence {
    bool hasLand{};
    bool hasNavMesh{};
    bool hasTempData{};
    bool hasNonGeneratedRefs{};  // Loaded ref from a non-generated plugin or unknown owner (conservative)
    bool hasGeneratedRefs{};     // Loaded ref owned solely by DynDOLOD/Occlusion
    bool hasSourceFiles{};       // cell->sourceFiles.array is non-empty
    bool hasNonGeneratedSource{}; // At least one source file is NOT DynDOLOD/Occlusion
    bool hasGeneratedSource{};    // At least one source file IS DynDOLOD/Occlusion
    bool hasDynDolodSource{};     // Specifically DynDOLOD.esm or DynDOLOD.esp (can inject temp LOD refs)
};

enum class ChildCellKind : std::uint8_t {
    Empty,                   // No land, navmesh, refs, or temp data
    GeneratedOnly,           // Provably generated-only LOD coverage (zero authored sources or refs)
    AuthoredCore,            // Authored LAND or NAVM (always excluded + wall margin)
    AuthoredRefs,            // Non-generated or mixed/unknown loaded refs (always excluded + wall margin)
    AuthoredTemp,            // kHasTempData without DynDOLOD source (or unknown sourceFiles -> conservative)
    SharedTempWithGenerated, // Non-gen source + DynDOLOD source with temp/gen-ref only (conservative unless blown up)
};

constexpr ChildCellKind ClassifyChildCell(const ChildCellEvidence& e) noexcept {
    if (e.hasLand || e.hasNavMesh) return ChildCellKind::AuthoredCore;
    if (e.hasNonGeneratedRefs) return ChildCellKind::AuthoredRefs;
    if (!e.hasTempData && !e.hasGeneratedRefs) return ChildCellKind::Empty;
    if (e.hasSourceFiles && !e.hasNonGeneratedSource && e.hasGeneratedSource)
        return ChildCellKind::GeneratedOnly;
    if (e.hasSourceFiles && e.hasNonGeneratedSource && e.hasDynDolodSource)
        return ChildCellKind::SharedTempWithGenerated;
    return ChildCellKind::AuthoredTemp;
}

struct ChildFootprintStats {
    std::uint32_t core{};
    std::uint32_t navMesh{};
    std::uint32_t authoredRefs{};
    std::uint32_t authoredTemp{};
    std::uint32_t sharedWithGenerated{};
    std::uint32_t generatedOnly{};
    std::uint32_t empty{};
    bool fallbackApplied{};
};

// Verified city-core anchor pairs for major walled Tamriel child worldspaces.
// Markarth (0x16d71) owns its own 140-cell Reach canyon terrain and is explicitly guarded out.
constexpr bool HasVerifiedCityCoreAnchors(std::uint32_t world, const ActiveCellMask& authored) noexcept {
    switch (world) {
    case 0x1a26f: // WhiterunWorld: Dragonsreach (6,0) and entrance (5,-3)
        return !authored.IsVisible(6, 0) && !authored.IsVisible(5, -3);
    case 0x37edf: // SolitudeWorld: city core (-16,25) and Blue Palace (-14,25)
        return !authored.IsVisible(-16, 25) && !authored.IsVisible(-14, 25);
    case 0x1691d: // WindhelmWorld: city center (32,9) and Palace/east ward (33,9)
        return !authored.IsVisible(32, 9) && !authored.IsVisible(33, 9);
    case 0x16bb4: // RiftenWorld: market (42,-24) and Mistveil/east ward (43,-24)
        return !authored.IsVisible(42, -24) && !authored.IsVisible(43, -24);
    default:
        return false;
    }
}

// DynDOLOD can put temporary references into a large square of otherwise empty
// shell cells in walled city child worldspaces (Whiterun, Solitude, Windhelm, Riften).
// When DynDOLOD is active, verified city anchors are present in the authored footprint,
// and the shared generated fringe more than doubles the city's excluded footprint,
// fall back to the authored footprint (which still preserves LAND, NAVM, non-generated
// refs, untouched temp cells, and the same one-cell wall margin).
// Markarth (0x16d71) and unknown worldspaces stay conservative.
inline bool ResolveChildFootprint(ActiveCellMask& footprint, const ActiveCellMask& authored,
                                  std::uint32_t world, std::uint32_t generatedMask) {
    if (world == 0x16d71) return false; // Explicit Markarth guard: owns Reach valley terrain.
    if (footprint.worldspaceFormId == 0x3c && authored.worldspaceFormId == 0x3c &&
        (generatedMask & 3u) && authored.excludedCount > 0 &&
        HasVerifiedCityCoreAnchors(world, authored) &&
        footprint.excludedCount > 2 * authored.excludedCount) {
        footprint = authored;
        return true;
    }
    return false;
}

// Two-tier child worldspace footprint builder:
// - Walkable cells with authored navmesh (hasNavMesh) receive the full 3x3 wall-overhang margin.
// - Outer non-navmesh cells (e.g. dock/shoreline cells added by city overhauls outside the walls,
//   or stray outer refs/LAND cells) exclude themselves (1x1) so their content never duplicates
//   parent Nanite, without carving an empty 3x3 crater into neighboring exterior terrain/swamp.
// - Markarth (0x16d71) and custom modded child worldspaces with zero navmesh cells anywhere
//   automatically use the conservative 3x3 footprint across all authored cells.
struct ChildFootprintBuilder {
    ActiveCellMask footprint;
    ActiveCellMask authored;
    ActiveCellMask conservativeFootprint;
    ActiveCellMask conservativeAuthored;
    ChildFootprintStats stats{};

    void Reset(std::uint32_t datasetId) {
        footprint.Reset(datasetId);
        authored.Reset(datasetId);
        conservativeFootprint.Reset(datasetId);
        conservativeAuthored.Reset(datasetId);
        stats = {};
    }

    ChildCellKind Add(int x, int y, const ChildCellEvidence& e) {
        const auto kind = ClassifyChildCell(e);
        switch (kind) {
        case ChildCellKind::Empty:
            ++stats.empty;
            break;
        case ChildCellKind::GeneratedOnly:
            ++stats.generatedOnly;
            break;
        case ChildCellKind::AuthoredCore:
            ++stats.core;
            conservativeAuthored.ExcludeGrid(x, y, 3);
            conservativeFootprint.ExcludeGrid(x, y, 3);
            if (e.hasNavMesh) {
                ++stats.navMesh;
                authored.ExcludeGrid(x, y, 3);
                footprint.ExcludeGrid(x, y, 3);
            } else {
                authored.Exclude(x, y);
                footprint.Exclude(x, y);
            }
            break;
        case ChildCellKind::AuthoredRefs:
            ++stats.authoredRefs;
            conservativeAuthored.ExcludeGrid(x, y, 3);
            conservativeFootprint.ExcludeGrid(x, y, 3);
            authored.Exclude(x, y);
            footprint.Exclude(x, y);
            break;
        case ChildCellKind::AuthoredTemp:
            ++stats.authoredTemp;
            conservativeAuthored.ExcludeGrid(x, y, 3);
            conservativeFootprint.ExcludeGrid(x, y, 3);
            authored.Exclude(x, y);
            footprint.Exclude(x, y);
            break;
        case ChildCellKind::SharedTempWithGenerated:
            ++stats.sharedWithGenerated;
            conservativeFootprint.ExcludeGrid(x, y, 3);
            footprint.Exclude(x, y);
            break;
        }
        return kind;
    }

    ActiveCellMask Finalize(std::uint32_t world, std::uint32_t generatedMask) {
        const bool useConservative = (world == 0x16d71) || (stats.navMesh == 0u);
        ActiveCellMask result = useConservative ? conservativeFootprint : footprint;
        const ActiveCellMask& activeAuthored = useConservative ? conservativeAuthored : authored;
        stats.fallbackApplied = ResolveChildFootprint(result, activeAuthored, world, generatedMask);
        return result;
    }
};

inline void ResolveWhiterunFootprint(ActiveCellMask& footprint, const ActiveCellMask& city,
                                     std::uint32_t world, std::uint32_t generatedMask) {
    if (world == 0x1a26f)
        (void)ResolveChildFootprint(footprint, city, world, generatedMask);
}

// Opt-in tight live-grid check for child worldspaces (never applies to Markarth 0x16d71).
// Returns true when a live cell inside the child worldspace's active grid carries real
// authored content and must stay excluded from parent Tamriel Nanite.
constexpr bool ShouldExcludeChildLiveGridCell(std::uint32_t world, const ChildCellEvidence& e) noexcept {
    if (world == 0x16d71) return true;
    const auto kind = ClassifyChildCell(e);
    return kind != ChildCellKind::Empty && kind != ChildCellKind::GeneratedOnly;
}

// Markarth has its own terrain. Its stock PNAM is 0x44 and some paper
// maps remove WNAM and PNAM entirely. ONAM affects the map projection only.
constexpr bool UsesMarkarthExterior(std::uint32_t id, std::uint32_t parent,
                                    std::uint16_t flags, bool smallWorld) {
    return id == 0x16d71 && smallWorld &&
           ((parent == 0x3c && flags == 0x44) || (!parent && !flags));
}

// Prefer the closest cooked world. A broken chain or a missing parent cache
// leaves the original world on its normal native fallback.
template<class World, class Parent, class Cooked>
const World* LodDataset(const World* world, Parent parent, Cooked cooked) {
    std::array<const World*, 16> visited{};
    auto* candidate = world;
    for (auto& slot : visited) {
        for (const auto* seen : visited) {
            if (!seen) break;
            if (seen == candidate) return world;
        }
        slot = candidate;
        if (cooked(candidate->GetFormID())) return candidate;
        candidate = parent(*candidate);
        if (!candidate) break;
    }
    return world;
}
} // namespace snan::skse
