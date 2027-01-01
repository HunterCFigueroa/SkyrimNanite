#pragma once

#include "ActiveCellWhitelistCensus.h"
#include "viewer/ObjectPlacement.h"
#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace RE {
class BSGeometry;
class GridCellArray;
class TESWorldSpace;
template <class T>
class NiPointer;
} // namespace RE

namespace snan::skse {
class IRuntimeNaniteBackend;
} // namespace snan::skse

namespace snan::skse::whitelist {

struct Options {
    std::uint32_t scope{1u};   // 1 = primary static-opaque (mtn/rock/arch), 2 = all strict exterior statics
    bool allowEnvMap{true};    // allow kEnvMap / kProjectedUV (still blocks glow, emissive, parallax, TruePBR)
    std::uint32_t minRing{1u}; // minimum Chebyshev ring from center cell (0..2; default 1 preserves Ring-0 foreground shadows/textures)
    bool allowTwoSided{false}; // opt-in: allow opaque two-sided mountain/rock/cliff slabs (still blocks alpha-test/blend/foliage/decals)

    bool operator==(const Options&) const noexcept = default;
};

// Two-sided opt-in is strictly restricted to mountain/rock/cliff slabs (never architecture banners, leaves, or foliage).
inline bool CategoryAllowsTwoSided(whitelist_census::StaticCategory cat) noexcept {
    return cat == whitelist_census::StaticCategory::Mountain ||
           cat == whitelist_census::StaticCategory::RockCliff;
}

// Pure path/scope eligibility check (also unit-tested offline without Skyrim headers).
inline bool IsExcludedStaticModelPath(std::string_view path) noexcept {
    auto lowerEqAt = [&](std::size_t pos, std::string_view needle) noexcept {
        if (pos > path.size() || needle.size() > path.size() - pos) return false;
        for (std::size_t i = 0; i < needle.size(); ++i) {
            char ch = path[pos + i];
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
            if (ch == '/') ch = '\\';
            if (ch != needle[i]) return false;
        }
        return true;
    };
    auto contains = [&](std::string_view needle) noexcept {
        if (needle.empty() || needle.size() > path.size()) return false;
        for (std::size_t i = 0; i + needle.size() <= path.size(); ++i) {
            if (lowerEqAt(i, needle)) return true;
        }
        return false;
    };
    if (path.empty()) return true;
    if (contains("_lod") || contains("\\lod\\") || contains("anim") || contains("water") ||
        contains("waterfall") || contains("\\fx\\") || contains("effects\\") || contains("decal") ||
        contains("tree") || contains("grass") || contains("plant") || contains("shrub") ||
        contains("bush") || contains("flower") || contains("fern") || contains("kelp") ||
        contains("vine") || contains("moss") || contains("foliage") || contains("ivy") ||
        contains("leaf") || contains("leaves") || contains("banner") || contains("flag") ||
        contains("fire") || contains("flame") || contains("smoke") || contains("glow") ||
        contains("glass") || contains("window")) {
        return true;
    }
    return false;
}

inline bool ModelEligibleForScope(std::string_view path, std::uint32_t scope) noexcept {
    if (IsExcludedStaticModelPath(path)) return false;
    const auto cat = whitelist_census::ClassifyStaticCategory(path);
    if (scope <= 1u) {
        return whitelist_census::IsPrimaryTarget(cat);
    }
    return true;
}

inline bool CookedPlacementEligible(const viewer::CookedPlacementQuery& q, std::uint32_t disallowedMaterialFlags) noexcept {
    return q.status == viewer::CookedMatchStatus::Matched &&
           q.instanceCount > 0u &&
           (q.materialFlagsOr & disallowedMaterialFlags) == 0u;
}

struct ShapeEligibilityFlags {
    bool rigid{};
    bool skinned{};
    bool alphaBlend{};
    bool alphaTest{};
    bool decal{};
    bool twoSided{};
    bool nonLightingOrLod{};
    bool parallax{};
    bool truePbr{};
    bool vertexAlpha{};
    bool projectedSnow{};
    bool envMap{};
    bool glowOrActiveEmit{};
};

inline bool ShapeEligible(const ShapeEligibilityFlags& f, bool allowEnvMap,
                          bool allowTwoSided = false) noexcept {
    if (!f.rigid || f.skinned || f.alphaBlend || f.alphaTest || f.decal ||
        (!allowTwoSided && f.twoSided) ||
        f.nonLightingOrLod || f.parallax || f.truePbr || f.vertexAlpha || f.glowOrActiveEmit) {
        return false;
    }
    if (!allowEnvMap && (f.envMap || f.projectedSnow)) {
        return false;
    }
    return true;
}

struct BuildStats {
    std::uint32_t refsScanned{};
    std::uint32_t refsAdmitted{};
    std::uint32_t skyRefsAdmitted{};
    std::uint32_t shapesAdmitted{};
    std::uint32_t refsRejectedCooked{};
    std::uint32_t refsRejectedShape{};
    std::array<std::uint32_t, 5> refsByCat{};
    std::array<std::uint32_t, 4> refsByZone{}; // 0=r0, 1=r1, 2=r2, 3=sky
};

// Note: uses forward-declared RE::NiPointer<RE::BSGeometry> in the concrete BuildResult defined in
// ActiveCellWhitelist.cpp / via callback so this header stays light and unit-testable without CommonLibSSE.
struct CollectedWhitelist {
    std::unordered_set<const RE::BSGeometry*> shapes;
    std::vector<std::uint32_t> formIds; // sorted, unique
    BuildStats stats{};
};

using PinShapeFn = void (*)(void* user, RE::BSGeometry* shape);

// Strict fail-closed whole-reference active-cell whitelist builder.
// Copies NiPointer<TESObjectREFR> out under each cell spinLock before inspecting 3D/backend (deadlock-free).
// Every visible child geometry of an admitted reference MUST pass all opaque/rigid/shader checks; otherwise
// the entire reference fails closed to native Skyrim rendering.
CollectedWhitelist Build(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                         const IRuntimeNaniteBackend& backend, const Options& opts,
                         int largeRefMaxRadius, std::span<const std::uint32_t> excludedFormIds,
                         PinShapeFn pinShape, void* pinUser) noexcept;

} // namespace snan::skse::whitelist
