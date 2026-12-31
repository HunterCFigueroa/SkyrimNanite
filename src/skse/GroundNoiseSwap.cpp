#include "PCH.h"
#include "GroundNoiseSwap.h"
#include <bit>
#include <cstring>
#include <fstream>
#include <vector>

namespace snan::skse {
namespace {
RE::NiSourceTexture* FindNoise(RE::NiAVObject& object, unsigned depth) {
    if (auto* shape = object.AsGeometry()) {
        auto* property = netimmerse_cast<RE::BSLightingShaderProperty*>(shape->GetGeometryRuntimeData().shaderProperty.get());
        if (property && property->material && property->material->GetFeature() == RE::BSShaderMaterial::Feature::kLODLandNoise)
            return static_cast<RE::BSLightingShaderMaterialLODLandscape*>(property->material)->landscapeNoiseTexture.get();
        return nullptr;
    }
    if (auto* node = object.AsNode(); node && depth < 16)
        for (auto& child : node->GetChildren())
            if (child)
                if (auto* found = FindNoise(*child, depth + 1)) return found;
    return nullptr;
}
// Only what the cooker writes: square RGBA8 with all mips.
Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> Load(ID3D11Device* device, const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    const std::vector<char> data{std::istreambuf_iterator<char>(in), {}};
    std::uint32_t header[32]{};
    if (data.size() < sizeof(header)) return {};
    std::memcpy(header, data.data(), sizeof(header));
    const auto side = header[4], mips = header[7];
    if (header[0] != 0x20534444u || header[3] != side || !std::has_single_bit(side) || side > 4096 ||
        mips != std::uint32_t(std::bit_width(side)) || header[22] != 32)
        return {};
    std::vector<D3D11_SUBRESOURCE_DATA> levels;
    std::size_t at = sizeof(header);
    for (auto size = side;; size /= 2) {
        const auto bytes = std::size_t(size) * size * 4;
        if (at + bytes > data.size()) return {};
        levels.push_back({data.data() + at, size * 4, 0});
        at += bytes;
        if (size == 1) break;
    }
    D3D11_TEXTURE2D_DESC d{side, side, mips, 1, DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, 0};
    Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> view;
    if (FAILED(device->CreateTexture2D(&d, levels.data(), &texture)) ||
        FAILED(device->CreateShaderResourceView(texture.Get(), nullptr, &view)))
        return {};
    return view;
}
} // namespace

void GroundNoiseSwap::Restore() {
    // The texture holds one reference to whichever view is in place, and this class holds the other view.
    if (original_ && noise_ && noise_->rendererTexture) {
        auto*& slot = noise_->rendererTexture->resourceView;
        if (reinterpret_cast<ID3D11ShaderResourceView*>(slot) == even_.Get()) {
            slot = reinterpret_cast<REX::W32::ID3D11ShaderResourceView*>(original_.Detach());
            even_->Release();
        }
    }
    original_.Reset();
    noise_.reset();
}

void GroundNoiseSwap::Update(ID3D11Device* device, RE::NiNode* land, bool wanted) {
    if (!Available() || !device) return;
    if (device_.Get() != device) {
        Restore();
        even_.Reset();
        device_ = device;
    }
    if (!wanted) return Restore();
    if (Active()) {
        // Another mod may have loaded the texture again.
        if (noise_->rendererTexture && reinterpret_cast<ID3D11ShaderResourceView*>(noise_->rendererTexture->resourceView) == even_.Get()) return;
        // Keep the game's first view alive. A texture streamer may still hold it without a reference of its own,
        // and a view freed under it faults inside d3d11.dll. One small view is cheaper than that.
        (void)original_.Detach();
        noise_.reset();
        spdlog::info("[GroundNoise] the texture was replaced by another mod, kept its earlier view");
    }
    if (!land) return;
    RE::NiPointer<RE::NiSourceTexture> found(FindNoise(*land, 0));
    if (!found || !found->rendererTexture || !found->rendererTexture->resourceView) return;
    if (!even_ && !(even_ = Load(device, file_))) {
        failed_ = true;
        spdlog::warn("[GroundNoise] Cannot use {}", file_.string());
        return;
    }
    auto*& slot = found->rendererTexture->resourceView;
    original_.Attach(reinterpret_cast<ID3D11ShaderResourceView*>(slot));
    even_->AddRef();
    slot = reinterpret_cast<REX::W32::ID3D11ShaderResourceView*>(even_.Get());
    noise_ = std::move(found);
    spdlog::info("[GroundNoise] {} replaced in memory", noise_->name.c_str());
}

void GroundNoiseSwap::Shutdown() {
    Restore();
    even_.Reset();
    device_.Reset();
}
} // namespace snan::skse
