#pragma once
#include "ProfileSources.h"
#include <Windows.h>
#include <array>

namespace snan::pipeline::detail {
// Keep the two optional metadata queries injectable without replacing real file
// opens, reads, or the process-wide Win32 API in filesystem tests.
struct FileInfoApi {
    decltype(&::GetFileInformationByHandle) info = ::GetFileInformationByHandle;
    decltype(&::GetFileInformationByHandleEx) basic = ::GetFileInformationByHandleEx;
};
using PluginHeader = std::array<uint32_t, 3>;
ProfileSources::Entry InspectInput(std::string name, const std::filesystem::path& file, bool optional,
                                   PluginHeader* header = nullptr, FileInfoApi api = {});
bool ChangedDuringCook(const ProfileSources::Entry& entry, uint64_t started, const world::VirtualFileSystem& vfs);
} // namespace snan::pipeline::detail
