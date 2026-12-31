#pragma once

#include <atomic>
#include <cstdint>
#include <string_view>

namespace RE {
class BSRenderPass;
class GridCellArray;
class TESWorldSpace;
} // namespace RE

namespace snan::skse {
class IRuntimeNaniteBackend;
} // namespace snan::skse

namespace snan::skse::whitelist_census {

enum class StaticCategory : std::uint8_t {
    Other = 0,
    Mountain,
    RockCliff,
    Architecture,
    DungeonExt
};

inline constexpr bool IsPrimaryTarget(StaticCategory c) noexcept {
    return c == StaticCategory::Mountain || c == StaticCategory::RockCliff || c == StaticCategory::Architecture;
}

inline StaticCategory ClassifyStaticCategory(std::string_view path) noexcept {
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
    if (lowerEqAt(0, "meshes\\")) path.remove_prefix(7);
    // Strip DLC prefixes so dlc01\landscape\... and dlc02\architecture\... classify cleanly.
    if (lowerEqAt(0, "dlc01\\") || lowerEqAt(0, "dlc02\\")) path.remove_prefix(6);
    if (path.empty()) return StaticCategory::Other;
    // Exclude LOD/animated/billboard meshes regardless of folder.
    if (contains("_lod") || contains("\\lod\\") || contains("anim")) return StaticCategory::Other;

    if (lowerEqAt(0, "landscape\\")) {
        if (contains("tree") || contains("grass") || contains("plant") || contains("shrub") ||
            contains("bush") || contains("flower") || contains("fern") || contains("kelp") ||
            contains("vine") || contains("moss"))
            return StaticCategory::Other;
        if (lowerEqAt(0, "landscape\\mountains\\") || contains("mountain")) return StaticCategory::Mountain;
        if (contains("rock") || contains("cliff") || contains("boulder") || contains("glacier") ||
            contains("stone") || contains("icepile") || contains("volcanic"))
            return StaticCategory::RockCliff;
        return StaticCategory::Other;
    }
    if (lowerEqAt(0, "architecture\\")) return StaticCategory::Architecture;
    if (lowerEqAt(0, "dungeons\\")) return StaticCategory::DungeonExt;
    return StaticCategory::Other;
}

// Render thread only: zero overhead when disabled.
inline thread_local bool sampling{};
inline std::atomic<bool> activeFrame{};
inline std::atomic<std::uint32_t> offThreadDraws{};

void Begin(RE::TESWorldSpace& world, RE::GridCellArray& grid, std::uint64_t frame,
           const IRuntimeNaniteBackend* backend, bool paused = false) noexcept;
void Observe(RE::BSRenderPass& pass, std::uint32_t technique, bool alphaTest,
             std::uint32_t renderMode, std::uint64_t drawNs) noexcept;
void End() noexcept;

} // namespace snan::skse::whitelist_census
