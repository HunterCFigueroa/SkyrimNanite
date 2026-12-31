#include "SeasonSwaps.h"

#include <algorithm>
#include <charconv>
#include <unordered_set>

namespace snan::world {
namespace {
struct Section { std::string_view name, setting, skip; };
// Indexed by SeasonKind. The skip switches only cover the generated winter list.
constexpr std::array<Section, size_t(SeasonKind::Other)> sections{{
    {"landtextures", "", "skip land textures"},
    {"activators", "activators", "skip activator"},
    {"furniture", "furniture", "skip furniture"},
    {"movablestatics", "movable statics", "skip movable statics"},
    {"statics", "statics", "skip statics"},
    {"trees", "trees", "skip tree"},
}};
std::string_view trim(std::string_view s) {
    constexpr std::string_view space = " \t\r\n";
    const auto a = s.find_first_not_of(space);
    return a == s.npos ? std::string_view{} : s.substr(a, s.find_last_not_of(space) - a + 1);
}
std::string lower(std::string_view s) {
    std::string out(s);
    std::ranges::transform(out, out.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return out;
}
// Calls line(section, text) for every entry. Section names are lower case.
template <class F> void lines(std::string_view ini, F&& line) {
    if (ini.starts_with("\xef\xbb\xbf")) ini.remove_prefix(3);
    std::string section;
    while (!ini.empty()) {
        const auto end = ini.find('\n');
        const auto s = trim(ini.substr(0, end));
        ini.remove_prefix(end == ini.npos ? ini.size() : end + 1);
        if (s.empty() || s.front() == ';' || s.front() == '#') continue;
        if (s.front() == '[') section = lower(trim(s.substr(1, s.find(']') == s.npos ? s.npos : s.find(']') - 1)));
        else line(std::string_view(section), s);
    }
}
std::string setting(std::string_view ini, std::string_view section, std::string_view key, std::string value = {}) {
    lines(ini, [&](std::string_view in, std::string_view s) {
        const auto equals = s.find('=');
        if (in != section || equals == s.npos || lower(trim(s.substr(0, equals))) != key) return;
        value = trim(s.substr(equals + 1, s.find(';', equals) == s.npos ? s.npos : s.find(';', equals) - equals - 1));
    });
    return value;
}
bool on(const std::string& value, bool missing) {
    const auto v = lower(value);
    return v.empty() ? missing : v == "true" || v == "1";
}
}

bool IsSeason(std::string_view s) noexcept { return s == "win" || s == "spr" || s == "sum" || s == "aut"; }

SeasonSwaps::SeasonSwaps(std::string_view season, std::string_view settings) {
    const std::string_view name = season == "win" ? "winter" : season == "spr" ? "spring" :
                                  season == "sum" ? "summer" : season == "aut" ? "autumn" : "";
    if (name.empty()) return;
    grass_ = on(setting(settings, name, "grass"), true);
    for (size_t i = 0; i < sections.size(); ++i) {
        on_[i] = sections[i].setting.empty() || on(setting(settings, name, sections[i].setting), true);
        generatedOn_[i] = !on(setting(settings, "winter", sections[i].skip), false);
    }
    // AutoCook only schedules Tamriel. Allow its swaps before SoS writes the first INI.
    const auto list = lower(setting(settings, name, "worldspaces", "tamriel"));
    for (size_t at = 0; at <= list.size();) {
        const auto end = std::min(list.find('|', at), list.size());
        if (const auto world = trim(std::string_view(list).substr(at, end - at)); !world.empty()) worlds_.emplace_back(world);
        at = end + 1;
    }
}

bool SeasonSwaps::UsesGeneratedList(std::string_view settings) {
    return !on(setting(settings, "winter", "ignore auto generated win formswap"), false);
}

bool SeasonSwaps::HasRules(std::string_view ini) const {
    bool found = false;
    lines(ini, [&](std::string_view section, std::string_view line) {
        if (found) return;
        const auto it = std::ranges::find(sections, section, &Section::name);
        if (it == sections.end() || !on_[size_t(it - sections.begin())]) return;
        line = line.substr(0, line.find(';'));
        const auto bar = line.find('|');
        found = bar != line.npos && !trim(line.substr(0, bar)).empty() && !trim(line.substr(bar + 1)).empty();
    });
    return found;
}

void SeasonSwaps::Read(std::string_view ini, bool generated, const Lookup& find, const KindOf& kindOf) {
    std::unordered_set<std::string> seen; // The game's reader keeps one copy of a repeated line.
    lines(ini, [&](std::string_view section, std::string_view line) {
        const auto it = std::ranges::find(sections, section, &Section::name);
        if (it == sections.end()) return;
        const auto kind = size_t(it - sections.begin());
        if (!on_[kind] || (generated && !generatedOn_[kind]) || !seen.insert(std::string(section) + '|' + std::string(line)).second)
            return;
        const auto bar = line.find('|');
        const auto from = bar == line.npos ? 0 : find(trim(line.substr(0, bar)));
        const auto to = bar == line.npos ? 0 : find(trim(line.substr(bar + 1)));
        // A rule for the wrong kind of object does nothing in the game.
        if (!from || !to || size_t(kindOf(from)) != kind || size_t(kindOf(to)) != kind) { ++unresolved; return; }
        swaps_.insert_or_assign(from, to); // The last file wins. A swap to itself cancels an earlier one.
        ++rules;
    });
}

void SeasonSwaps::ReadBlacklist(std::string_view ini, const Lookup& find, std::unordered_set<uint32_t>& out) {
    lines(ini, [&](std::string_view section, std::string_view line) {
        if (section != "blacklist") return;
        if (const auto form = find(line)) out.insert(form);
    });
}

uint32_t SeasonSwaps::Apply(uint32_t base) const {
    const auto it = swaps_.find(base);
    return it == swaps_.end() ? base : it->second;
}

bool SeasonSwaps::InWorld(std::string_view editorId) const {
    return std::ranges::find(worlds_, lower(editorId)) != worlds_.end();
}
}
