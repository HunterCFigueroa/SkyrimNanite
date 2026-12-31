#pragma once
#include <filesystem>
#include <string_view>

namespace snan::viewer
{
    // CS saves only differences from the selected baseline packs in SettingsUser.json.
    bool ResolveACEScg(std::string_view settings, const std::filesystem::path& communityShaders);
}
