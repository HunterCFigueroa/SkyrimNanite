#pragma once
#include "world/StaticLight.h"
#include "pipeline/DistantTextureAtlas.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace snan::viewer {
// Immutable world-space bins. A lamp lights both sides of a cell edge even
// while the player moves or the game takes ownership of its source cell.
struct LightGrid {
    static constexpr int side = 512, tile = 2048;
    static constexpr std::size_t maxLights = 65536;
    std::vector<std::uint32_t> words;
    unsigned peak = 0;

    explicit LightGrid(std::span<const world::StaticLight> lights) {
        if (lights.empty()) return;
        if (lights.size() > maxLights) throw std::runtime_error("Too many static lights");
        std::unordered_map<unsigned, std::vector<unsigned>> bins;
        auto tileAt = [](float v) { return int(std::floor(v / tile)) + side / 2; };
        words.resize(side * side);
        for (const auto& light : lights) {
            if (!world::ValidStaticLight(light)) throw std::runtime_error("Invalid static light");
            const auto index = static_cast<unsigned>(words.size());
            const auto& rgb = light.color;
            for (float v : light.pos) words.push_back(std::bit_cast<unsigned>(v));
            words.push_back(std::bit_cast<unsigned>(1.f / std::max(light.radius * light.radius, 1e-6f)));
            words.push_back(rgb[0] | (unsigned(rgb[1]) << 8u) | (unsigned(rgb[2]) << 16u));
            words.push_back(std::bit_cast<unsigned>(light.fade));
            // Only receivers inside the renderer's 256x256 cell mask can use this grid.
            const int x0 = std::max(0, tileAt(light.pos[0] - light.radius));
            const int y0 = std::max(0, tileAt(light.pos[1] - light.radius));
            const int x1 = std::min(side - 1, tileAt(light.pos[0] + light.radius));
            const int y1 = std::min(side - 1, tileAt(light.pos[1] + light.radius));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    auto& bin = bins[y * side + x];
                    if (bin.size() == 64) throw std::runtime_error("Static light bin exceeds 64 lights");
                    bin.push_back(index);
                    peak = std::max(peak, unsigned(bin.size()));
                }
        }
        // 24-bit pointer plus 8-bit count. Even 65536 lights times 25 bins
        // plus 6 words per lamp and 512^2 headers fits in 24 bits.
        for (const auto& [slot, bin] : bins) {
            words[slot] = unsigned(words.size()) | (unsigned(bin.size()) << 24);
            words.insert(words.end(), bin.begin(), bin.end());
        }
    }

    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> Upload(ID3D11Device* device) const {
        if (words.empty()) return {};
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = UINT(words.size() * 4);
        desc.Usage = D3D11_USAGE_IMMUTABLE;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.StructureByteStride = 4;
        const D3D11_SUBRESOURCE_DATA data{words.data(), 0, 0};
        Microsoft::WRL::ComPtr<ID3D11Buffer> buffer;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
        D3D11_SHADER_RESOURCE_VIEW_DESC view{};
        view.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        view.Buffer.NumElements = UINT(words.size());
        if (FAILED(device->CreateBuffer(&desc, &data, &buffer)) ||
            FAILED(device->CreateShaderResourceView(buffer.Get(), &view, &srv)))
            throw std::runtime_error("Cannot create static light grid");
        return srv;
    }
};

// A BC3 alpha block already has BC4_UNORM layout. Keep only mips of
// 64x64 and smaller, preserving slice IDs across both normal atlas banks.
struct SurfaceMasks {
    std::vector<std::uint8_t> pixels;
    unsigned size{}, slices{}, levels{};
    explicit SurfaceMasks(const pipeline::SnanTextureAtlas& atlas) {
        if (atlas.kind != pipeline::AtlasKind::Normal || atlas.format != pipeline::AtlasFormat::BC3 ||
            atlas.sliceSize < 4 || !std::has_single_bit(atlas.sliceSize) || atlas.sliceSize > 16384 ||
            atlas.paths.empty() || atlas.paths.size() > pipeline::kMaxAtlasSlices) return;
        slices = unsigned(atlas.paths.size());
        size = std::min(64u, atlas.sliceSize);
        std::size_t stride = 0, keep = 0;
        for (auto s = atlas.sliceSize; s; s >>= 1) {
            auto blocks = (s + 3) / 4;
            const auto bytes = 16u * blocks * blocks;
            stride += bytes;
            if (s <= size) { keep += bytes; ++levels; }
        }
        if (stride * slices != atlas.pixels.size()) throw std::runtime_error("Malformed BC3 normal atlas");
        pixels.resize(keep / 2 * slices);
        auto* out = pixels.data();
        for (unsigned i = 0; i < slices; ++i) {
            auto* tail = atlas.pixels.data() + stride * (i + 1) - keep;
            for (std::size_t off = 0; off < keep; off += 16, out += 8)
                std::memcpy(out, tail + off, 8);
        }
    }

    pipeline::AtlasViews Upload(ID3D11Device* device, const pipeline::AtlasUpload* normals = nullptr) const {
        pipeline::AtlasViews views;
        if (!slices) return views;
        for (unsigned bank = 0; bank < views.size(); ++bank) {
            const auto first = std::min(slices, bank * pipeline::kAtlasBankSize);
            const auto order = normals && normals->Remapped() ? normals->FileOrder(bank) : std::span<const uint32_t>{};
            const auto count = order.empty() ? std::min(pipeline::kAtlasBankSize, slices - first) : unsigned(order.size());
            if (!count) continue;
            std::vector<D3D11_SUBRESOURCE_DATA> data;
            for (unsigned i = 0; i < count; ++i) {
                const auto* p = pixels.data() + (order.empty() ? first + i : order[i]) * (pixels.size() / slices);
                for (unsigned s = size; s; s >>= 1) {
                    const auto blocks = (s + 3) / 4;
                    data.push_back({p, blocks * 8, 0});
                    p += blocks * blocks * 8;
                }
            }
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width = desc.Height = size;
            desc.ArraySize = count;
            desc.MipLevels = levels;
            desc.Format = DXGI_FORMAT_BC4_UNORM;
            desc.SampleDesc.Count = 1;
            desc.Usage = D3D11_USAGE_IMMUTABLE;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
            D3D11_SHADER_RESOURCE_VIEW_DESC view{};
            view.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
            view.Format = desc.Format;
            view.Texture2DArray.MipLevels = levels;
            view.Texture2DArray.ArraySize = count;
            if (FAILED(device->CreateTexture2D(&desc, data.data(), &texture)) ||
                FAILED(device->CreateShaderResourceView(texture.Get(), &view, &views[bank])))
                throw std::runtime_error("Cannot create BC4 specular mask bank");
        }
        return views;
    }
};
}
