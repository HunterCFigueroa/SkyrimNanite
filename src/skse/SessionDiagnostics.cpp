#include "PCH.h"
#include "SessionDiagnostics.h"
#include <array>
#include <fstream>
#include <memory>
#include <psapi.h>

namespace snan::skse::diagnostics {
namespace {
constexpr std::array phases{"off", "begin", "prepare", "season", "world-transition", "dataset-upload",
                            "parents", "shadow-rebuild", "cells", "live-refs", "cull", "engine-draw",
                            "reflection", "object-handoff", "render", "end/present", "between-frames"};
static_assert(phases.size() == unsigned(Phase::Between) + 1);
std::atomic<std::uint64_t> heartbeat{}, coordinates{};
std::atomic<std::uint32_t> world{};
std::atomic<const char*> lockName{"none"};
std::atomic<bool> paused{true}, loading{}, stopped{};
std::atomic<HWND> gameWindow{};
PTP_TIMER timer{};
std::atomic<ID3D11Device*> device{};
std::atomic<DeviceLost> deviceLost{};
std::atomic<bool> deviceReported{};

// GetDeviceRemovedReason is free-threaded. After a driver reset the game may still call into its device for
// a while, or close at once, so this must not wait for one of its frames.
void PollDevice(spdlog::logger* logger) noexcept {
    auto* d = device.load(std::memory_order_acquire);
    if (!d || deviceReported.load(std::memory_order_relaxed)) return;
    const HRESULT reason = d->GetDeviceRemovedReason();
    if (SUCCEEDED(reason) || deviceReported.exchange(true)) return;
    try {
        const auto sample = heartbeat.load();
        if (logger) {
            logger->error("[Device] the graphics device was lost (0x{:08X}) phase={} world={:08X}",
                          static_cast<std::uint32_t>(reason), phases[sample & 255], world.load());
            logger->flush();
        }
        if (auto lost = deviceLost.load()) lost(static_cast<std::uint32_t>(reason));
        if (logger) logger->flush();
    } catch (...) {}
}

// A pool timer has no joinable thread in a DLL static destructor. Its callback
// retains the log sink, never a game pointer, context, or runtime object.
struct Watch {
    std::shared_ptr<spdlog::logger> logger;
    std::atomic_flag busy{};
    StallDetector detector;
};
void CALLBACK Check(PTP_CALLBACK_INSTANCE, void* context, PTP_TIMER) noexcept {
    auto& watch = *static_cast<Watch*>(context);
    if (watch.busy.test_and_set()) return;
    try {
        const auto sample = heartbeat.load();
        const auto now = GetTickCount64();
        const auto grid = world.load();
        const auto cell = coordinates.load();
        const auto* lock = lockName.load();
        const auto window = gameWindow.load();
        const bool foreground = window && GetForegroundWindow() == window && !IsIconic(window);
        PollDevice(watch.logger.get());
        if (watch.detector.Poll(now, sample, stopped || paused || loading || heartbeat.load() != sample, foreground)) {
            watch.logger->warn("[Stall] no hook progress for {} ms phase={} world={:08X} cell=({},{}) lock={} (waiting or held)",
                               now - watch.detector.Since(sample), phases[sample & 255], grid, static_cast<int>(cell >> 32),
                               static_cast<int>(cell), lock);
            watch.logger->flush();
        }
    } catch (...) {}
    watch.busy.clear();
}

std::string Read(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    if (size <= 0 || size > 16 * 1024 * 1024) return {};
    std::string data(static_cast<size_t>(size), '\0');
    if (!input.seekg(0).read(data.data(), size)) return {};
    return data;
}

std::string FileVersion(HMODULE module) {
    std::wstring path(32768, 0);
    const auto n = GetModuleFileNameW(module, path.data(), DWORD(path.size()));
    if (!n || n == path.size()) return "unknown";
    DWORD unused{};
    const auto size = GetFileVersionInfoSizeW(path.c_str(), &unused);
    std::vector<char> data(size);
    VS_FIXEDFILEINFO* info{};
    UINT length{};
    if (!size || !GetFileVersionInfoW(path.c_str(), 0, size, data.data()) ||
        !VerQueryValueW(data.data(), L"\\", reinterpret_cast<void**>(&info), &length) || length < sizeof(*info))
        return "unknown";
    return std::format("{}.{}.{}.{}", HIWORD(info->dwFileVersionMS), LOWORD(info->dwFileVersionMS),
                       HIWORD(info->dwFileVersionLS), LOWORD(info->dwFileVersionLS));
}

struct SummaryJob {
    Session session;
    std::filesystem::path logs;
    std::shared_ptr<spdlog::logger> logger;
};

void CALLBACK Write(PTP_CALLBACK_INSTANCE, void* context) noexcept {
    std::unique_ptr<SummaryJob> job(static_cast<SummaryJob*>(context));
    auto& s = job->session;
    try {
        s.host = "Vanilla";
        s.lighting = "Linear Lighting=off ACEScg=off";
        if (auto cs = GetModuleHandleW(L"CommunityShaders.dll")) {
            s.host = "CS " + FileVersion(cs);
            const std::filesystem::path directory = L"Data/SKSE/Plugins/CommunityShaders";
            s.lighting = HostLighting(Read(directory / "SettingsUser.json"), directory);
        } else {
            std::array<HMODULE, 2048> modules{};
            DWORD bytes{};
            if (K32EnumProcessModules(GetCurrentProcess(), modules.data(), sizeof(modules), &bytes)) {
                for (size_t i = 0; i < std::min(modules.size(), bytes / sizeof(HMODULE)); ++i)
                    if (GetProcAddress(modules[i], "ENBGetSDKVersion")) {
                        s.host = "ENB " + FileVersion(modules[i]);
                        break;
                    }
            }
        }
        if (auto bos = GetModuleHandleW(L"po3_BaseObjectSwapper.dll")) {
            s.bos = FileVersion(bos);
            const auto file = job->logs / L"po3_BaseObjectSwapper.log";
            WIN32_FILE_ATTRIBUTE_DATA attr{};
            FILETIME start{}, exit{}, kernel{}, user{};
            if (!job->logs.empty() && GetFileAttributesExW(file.c_str(), GetFileExInfoStandard, &attr) &&
                GetProcessTimes(GetCurrentProcess(), &start, &exit, &kernel, &user) &&
                CompareFileTime(&attr.ftLastWriteTime, &start) >= 0)
                s.swaps = RegisteredSwaps(Read(file));
        } else {
            s.bos = "absent";
            s.swaps = 0;
        }
    } catch (...) {}
    try {
        job->logger->info("{}", s.Format());
        job->logger->flush();
    } catch (...) {}
}
} // namespace

void Start() {
    // SKSE plugins stay loaded until process exit. Keep the timer context alive
    // for any already queued callback, including shutdown under the loader lock.
    static auto* watch = new Watch{spdlog::default_logger()};
    if (timer || !watch->logger) return;
    timer = CreateThreadpoolTimer(Check, watch, nullptr);
    if (!timer) {
        spdlog::warn("[Stall] timer unavailable");
        return;
    }
    FILETIME due{DWORD(-10000000), MAXDWORD};
    SetThreadpoolTimer(timer, &due, 1000, 100);
}
void Stop() {
    stopped.store(true);
    if (timer) {
        SetThreadpoolTimer(timer, nullptr, 0, 0);
        CloseThreadpoolTimer(std::exchange(timer, nullptr));
    }
}
void Loading(bool value) { loading.store(value); }
void Pause(bool value) { paused.store(value); }
void Location(std::uint32_t id, int x, int y) {
    world.store(id, std::memory_order_relaxed);
    coordinates.store((std::uint64_t(std::uint32_t(x)) << 32) | std::uint32_t(y), std::memory_order_relaxed);
}
void GameWindow(void* window) noexcept {
    gameWindow.store(static_cast<HWND>(window), std::memory_order_relaxed);
}
void Progress(Phase phase) noexcept {
    heartbeat.store(StallDetector::Sample(GetTickCount64(), phase), std::memory_order_release);
}
LockScope::LockScope(const char* name) noexcept : previous(lockName.load(std::memory_order_relaxed)) {
    lockName.store(name, std::memory_order_relaxed);
}
LockScope::~LockScope() { lockName.store(previous, std::memory_order_relaxed); }

void WatchDevice(void* d3d11Device, DeviceLost lost) noexcept {
    auto* d = static_cast<ID3D11Device*>(d3d11Device);
    if (d) d->AddRef(); // Kept for the process. A pool callback may still read the previous one.
    deviceLost.store(lost);
    device.store(d, std::memory_order_release);
}
void CheckDevice() noexcept { PollDevice(spdlog::default_logger_raw()); }

void Summary(Session session) {
    auto job = std::make_unique<SummaryJob>(std::move(session), SKSE::log::log_directory().value_or(std::filesystem::path{}),
                                            spdlog::default_logger());
    if (!job->logger) return;
    auto* raw = job.release();
    if (!TrySubmitThreadpoolCallback(Write, raw, nullptr)) Write(nullptr, raw);
}
} // namespace snan::skse::diagnostics
