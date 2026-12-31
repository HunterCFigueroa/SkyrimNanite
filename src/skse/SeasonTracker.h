#pragma once
#include <array>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace snan::skse {
// The season Seasons of Skyrim shows right now. Its script function reports the calendar's
// season instead, which can differ: a save brings back the season it was made in, or summer if
// the mod does not know the save. The mod checks the calendar after every loading screen that
// ends outdoors, and when you use a door indoors. The first check after loading a save changes
// nothing.
class SeasonTracker {
  public:
    enum Season : unsigned { None, Winter, Spring, Summer, Autumn };
    static constexpr std::string_view Folder(unsigned season) {
        constexpr std::array<std::string_view, 5> names{"", "win", "spr", "sum", "aut"};
        return season < names.size() ? names[season] : "";
    }

    // The value of `key` in one section of an INI. Empty when it is missing.
    static std::string_view Value(std::string_view ini, std::string_view section, std::string_view key) {
        if (ini.starts_with("\xEF\xBB\xBF")) ini.remove_prefix(3); // Notepad and Mod Organizer add this mark.
        bool inside = false;
        while (!ini.empty()) {
            const auto end = ini.find('\n');
            const auto line = Trim(ini.substr(0, end));
            ini = end == ini.npos ? std::string_view{} : ini.substr(end + 1);
            if (line.starts_with('[')) inside = line.ends_with(']') && Same(line.substr(1, line.size() - 2), section);
            else if (const auto eq = line.find('='); inside && !line.starts_with(';') && eq != line.npos &&
                     Same(Trim(line.substr(0, eq)), key))
                return Trim(line.substr(eq + 1));
        }
        return {};
    }

    void Settings(std::string_view ini) {
        constexpr std::array<std::string_view, 12> months{"Morning Star", "Sun's Dawn", "First Seed", "Rain's Hand",
            "Second Seed", "Mid Year", "Sun's Height", "Last Seed", "Hearthfire", "Frost Fall", "Sun's Dusk", "Evening Star"};
        constexpr std::array<unsigned, 12> usual{1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 1};
        const auto setting = [&](std::string_view key) {
            const auto text = Value(ini, "Settings", key);
            return Number(Trim(text.substr(0, text.find_first_of(";#"))));
        };
        mode_ = setting("Season Type").value_or(5);
        for (size_t i = 0; i < months.size(); ++i) {
            const auto season = setting(months[i]).value_or(usual[i]);
            months_[i] = season > Autumn ? unsigned(None) : season;
        }
    }

    // Planning uses the same calendar as the runtime, before save and script overrides.
    [[nodiscard]] bool Uses(Season season) const {
        for (unsigned month = 0; month < months_.size(); ++month)
            if (FromCalendar(month) == season) return true;
        return false;
    }

    // `entry` is this save's line in Seasons\Serialization.ini: "season" or "season|forced season".
    void LoadSave(std::string_view entry) {
        const auto bar = entry.find('|');
        current_ = Number(entry.substr(0, bar)).value_or(Summer);
        forced_ = bar == entry.npos ? 0 : Number(entry.substr(bar + 1)).value_or(0);
        loaded_ = true;
    }
    // Call with the number of the loading screen, as often as you like. Months count from 0.
    void Check(unsigned screen, unsigned month) {
        if (std::exchange(loaded_, false)) kept_ = screen;
        else if (kept_ != screen) current_ = FromCalendar(month);
    }
    void Save(unsigned month) { current_ = FromCalendar(month); } // Saving outdoors.
    void Force(unsigned season) { forced_ = season; } // SetSeasonOverride, called by other mods.
    [[nodiscard]] unsigned Current(unsigned month) {
        if (!mode_ || mode_ > 5) return None;
        if (forced_) return forced_;
        if (!current_) Save(month);
        return current_;
    }

  private:
    unsigned FromCalendar(unsigned month) const {
        return mode_ && mode_ < 5 ? mode_ : mode_ == 5 && month < months_.size() ? months_[month] : unsigned(None);
    }
    static std::string_view Trim(std::string_view s) {
        const auto a = s.find_first_not_of(" \t\r");
        return a == s.npos ? std::string_view{} : s.substr(a, s.find_last_not_of(" \t\r") - a + 1);
    }
    static bool Same(std::string_view a, std::string_view b) {
        const auto low = [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; };
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (low(a[i]) != low(b[i])) return false;
        return true;
    }
    static std::optional<unsigned> Number(std::string_view s) {
        unsigned value{};
        const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size() ? std::optional(value) : std::nullopt;
    }

    unsigned mode_ = 0, current_ = None, forced_ = None;
    bool loaded_ = false;
    std::optional<unsigned> kept_; // The loading screen that brought the save's season back.
    std::array<unsigned, 12> months_{};
};
} // namespace snan::skse
