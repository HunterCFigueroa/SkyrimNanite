#pragma once
#include "RuntimeBackend.h"
#include "Startup.h"
#include <memory>
#include <wrl/client.h>

namespace snan::skse {
// CSGrassCull b13 in the private D3D11StateGuard context. GrassCB has only one
// distance and deliberately clears it when the grass and object masks differ.
// During normal cell entry we need both the independent grass mask and the fade.
class NativeGrassBuffer {
    struct Constants {
        float limit, range;
        std::uint32_t tag, automatic;
        bool operator==(const Constants&) const = default;
    };
    static_assert(sizeof(Constants) == 16);
    Microsoft::WRL::ComPtr<ID3D11Buffer> buffer_;
    Constants current_{};

  public:
    bool Bind(const SkyrimFrameSnapshot& frame) {
        const auto& cfg = frame.settings;
        if (frame.parentLod || frame.isWaterReflectionPass || !cfg.enableDistantGrass || cfg.nativeGrassLimit <= 0.f)
            return true;
        // The renderer already accepts manual limits from 1024 up.
        if (!cfg.autoNativeGrassLimit && cfg.nativeGrassLimit >= 1024.f) return true;
        const Constants next{cfg.nativeGrassLimit, cfg.nativeGrassFadeRange, 0x534E4752u, cfg.autoNativeGrassLimit};
        if (!buffer_) {
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth = sizeof(Constants);
            desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
            if (FAILED(frame.device->CreateBuffer(&desc, nullptr, &buffer_))) return false;
        }
        if (current_ != next) {
            frame.context->UpdateSubresource(buffer_.Get(), 0, nullptr, &next, 0, 0);
            current_ = next;
        }
        frame.context->CSSetConstantBuffers(13, 1, buffer_.GetAddressOf());
        return true;
    }
};

// Supply an owned renderer adapter at PostLoad. An empty backend selects telemetry.
void InstallEarlyHooks(Startup startup, std::unique_ptr<IRuntimeNaniteBackend> backend = {});
// Any thread. The build that was checked at startup turned out not to match the loaded game.
void ReportStaleBuild(const std::string& reason);
// The game's device was lost. Records a driver reset next to the build, see autocook::ReportDriverReset.
void ReportDriverReset(std::uint32_t reason);
// Observe Community Shaders before DataLoaded plugins can wrap its deferred pass.
void ObserveNativeLightingHook();
void InstallLateHooks();
void InvalidateWorld(bool loadingSave);
// Seasons of Skyrim keeps a season per save. An empty name starts a new game.
void SeasonLoadSave(std::string_view save);
void SeasonSaveGame();
void FinishSaveLoad();
} // namespace snan::skse
