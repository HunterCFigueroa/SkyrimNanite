#pragma once

#include "BaseSwaps.h"
#include <unordered_set>

namespace snan::world {
// Seasons of Skyrim swaps base objects and ground textures while the game loads them, after Base
// Object Swapper. Its rules live in Data\Seasons\*_WIN.ini and so on.
enum class SeasonKind : uint8_t { Land, Activator, Furniture, MovableStatic, Static, Tree, Other };

struct SeasonFiles {
    std::string season;          // win, spr, sum or aut. Empty when no season was asked for.
    std::vector<SwapFile> files; // In load order. The generated winter list comes first.
    std::vector<SwapFile> noSnow; // *_NOSNOW.ini: objects that get no added snow in winter.
    std::filesystem::path settings;
    [[nodiscard]] bool Active() const noexcept { return !season.empty(); }
};
[[nodiscard]] bool IsSeason(std::string_view season) noexcept;

class SeasonSwaps {
public:
    // A base form's ID, or 0 if the game would not find it: "0x123~Mod.esp" or an editor ID.
    using Lookup = std::function<uint32_t(std::string_view)>;
    using KindOf = std::function<SeasonKind(uint32_t)>;

    explicit SeasonSwaps(std::string_view season = {}, std::string_view settings = {});
    // Pre-load check before form IDs are available. Ignore empty files and disabled sections.
    [[nodiscard]] bool HasRules(std::string_view ini) const;
    // `generated` marks MainFormSwap_WIN.ini, which has its own switches and never beats a user's file.
    void Read(std::string_view ini, bool generated, const Lookup& find, const KindOf& kindOf);
    // Adds the forms a *_NOSNOW.ini names.
    static void ReadBlacklist(std::string_view ini, const Lookup& find, std::unordered_set<uint32_t>& out);
    // The replacement for this base form, or the form itself.
    [[nodiscard]] uint32_t Apply(uint32_t base) const;
    [[nodiscard]] bool InWorld(std::string_view editorId) const; // Seasons only change the listed worldspaces.
    [[nodiscard]] bool Empty() const noexcept { return swaps_.empty(); }
    [[nodiscard]] bool GrassEnabled() const noexcept { return grass_; }
    [[nodiscard]] static bool UsesGeneratedList(std::string_view settings);
    uint32_t rules{}, unresolved{};

private:
    std::unordered_map<uint32_t, uint32_t> swaps_;
    std::vector<std::string> worlds_;
    bool grass_{};
    std::array<bool, size_t(SeasonKind::Other)> on_{}, generatedOn_{};
};
}
