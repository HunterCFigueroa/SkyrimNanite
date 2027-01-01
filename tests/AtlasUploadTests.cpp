// Verify GPU decoding, not just SATL size or the order of the CPU-side tables.
#include "pipeline/DistantTextureAtlas.h"
#include "pipeline/GrassLod.h"
#include "viewer/SceneBuilder.h"
#include "TestDevice.h"
#include "viewer/PhotoTextures.h"
#include "viewer/SurfaceLighting.h"
#include "world/BsaReader.h"

#include <catch2/catch_test_macros.hpp>
#include <d3dcompiler.h>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace
{
using namespace snan;
using namespace snan::pipeline;
using Microsoft::WRL::ComPtr;

void CheckDecoded(ID3D11Device* device, const AtlasViews& before, const AtlasUpload& layout, const AtlasViews& after,
                  UINT side, bool normal)
{
    // Compare every mip through the same D3D11 SRV type as the material shader.
    // A normal map only contributes RG. Also compare B to exercise all BC color selectors.
    constexpr char shader[] = R"(
Texture2DArray<float4> Input0 : register(t0);
Texture2DArray<float4> Input1 : register(t1);
Texture2DArray<float4> Output0 : register(t2);
Texture2DArray<float4> Output1 : register(t3);
Buffer<uint> Mapping : register(t4);
RWBuffer<uint> Results : register(u0);

[numthreads(8,8,1)]
void CS(uint3 id : SV_DispatchThreadID)
{
    uint width, height, layers, levels;
    Input0.GetDimensions(0, width, height, layers, levels);
    const uint mapped = Mapping[id.z] & 0xffffu;
    const bool alphaUnused = (Mapping[id.z] & 0x10000u) != 0;
    uint errors = 0;
    for (uint level = 0; level < levels && max(id.x, id.y) < (width >> level); ++level)
    {
        uint4 src = uint4(id.xy, id.z % 2048, level);
        uint4 dst = uint4(id.xy, mapped % 2048, level);
        float4 a = id.z < 2048 ? Input0.Load(src) : Input1.Load(src);
        float4 b = mapped < 2048 ? Output0.Load(dst) : Output1.Load(dst);
        if (any(a.rgb != b.rgb) || (!NORMAL_MAP && !alphaUnused && a.a != b.a)) ++errors;
    }
    if (errors) InterlockedAdd(Results[0], errors);
    if (all(id.xy == 0)) InterlockedAdd(Results[1], 1);
})";
    const D3D_SHADER_MACRO options[]{{"NORMAL_MAP", normal ? "1" : "0"}, {nullptr, nullptr}};
    ComPtr<ID3DBlob> code;
    REQUIRE(SUCCEEDED(D3DCompile(shader, sizeof(shader) - 1, nullptr, options, nullptr, "CS", "cs_5_0",
                                 D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, &code, nullptr)));
    ComPtr<ID3D11ComputeShader> cs;
    REQUIRE(SUCCEEDED(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &cs)));
    const auto count = static_cast<UINT>(layout.Paths().size());
    std::vector<UINT> mapping(count);
    for (UINT i = 0; i < count; ++i)
        mapping[i] = layout.DeviceSlice(i) | (layout.DroppedAlpha(i) ? 0x10000u : 0u);

    ComPtr<ID3D11Buffer> indices, results, readback;
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = count * sizeof(UINT);
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    D3D11_SUBRESOURCE_DATA init{mapping.data(), 0, 0};
    REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, &init, &indices)));
    D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.Format = DXGI_FORMAT_R32_UINT;
    srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
    srvDesc.Buffer.NumElements = count;
    ComPtr<ID3D11ShaderResourceView> map;
    REQUIRE(SUCCEEDED(device->CreateShaderResourceView(indices.Get(), &srvDesc, &map)));

    desc.ByteWidth = 2 * sizeof(UINT);
    desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    desc.Usage = D3D11_USAGE_DEFAULT;
    REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, nullptr, &results)));
    D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
    uavDesc.Format = DXGI_FORMAT_R32_UINT;
    uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    uavDesc.Buffer.NumElements = 2;
    ComPtr<ID3D11UnorderedAccessView> uav;
    REQUIRE(SUCCEEDED(device->CreateUnorderedAccessView(results.Get(), &uavDesc, &uav)));
    desc.BindFlags = 0;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    REQUIRE(SUCCEEDED(device->CreateBuffer(&desc, nullptr, &readback)));

    ComPtr<ID3D11DeviceContext> ctx;
    device->GetImmediateContext(&ctx);
    ctx->CSSetShader(cs.Get(), nullptr, 0);
    ID3D11ShaderResourceView* inputs[]{before[0].Get(), (before[1] ? before[1] : before[0]).Get(),
                                      after[0].Get(), (after[1] ? after[1] : after[0]).Get(), map.Get()};
    ctx->CSSetShaderResources(0, 5, inputs);
    const UINT zeros[4]{};
    ctx->ClearUnorderedAccessViewUint(uav.Get(), zeros);
    ctx->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
    ctx->Dispatch((side + 7) / 8, (side + 7) / 8, count);
    ctx->ClearState();
    ctx->CopyResource(readback.Get(), results.Get());
    D3D11_MAPPED_SUBRESOURCE mapped{};
    REQUIRE(SUCCEEDED(ctx->Map(readback.Get(), 0, D3D11_MAP_READ, 0, &mapped)));
    const auto* counters = static_cast<const UINT*>(mapped.pData);
    const UINT mismatches = counters[0], slices = counters[1];
    ctx->Unmap(readback.Get(), 0);
    CHECK(slices == count);
    CHECK(mismatches == 0);
}

constexpr UINT side = 8;
constexpr UINT blocks = 7; // 4 + 1 + 1 + 1, including padded 2x2 and 1x1 mips
constexpr UINT stride = blocks * 16;

SnanTextureAtlas Source(UINT count, AtlasKind kind)
{
    SnanTextureAtlas source;
    source.format = AtlasFormat::BC3;
    source.sliceSize = side;
    source.kind = kind;
    source.paths.resize(count);
    source.pixels.resize(std::size_t(count) * stride);
    for (UINT s = 0; s < count; ++s) {
        if (s) source.paths[s] = std::to_string(s) + ".dds";
        for (UINT i = 0; i < blocks; ++i) {
            // Even slices need alpha in the smallest mip alone. Every slice
            // varies across RGB endpoints, selectors, and mip levels.
            const bool translucent = s && !(s % 2) && i == blocks - 1;
            const UINT block[]{
                translucent ? 0x539111ffu : 0xffffu, translucent ? 0x9234567u : 0u,
                s ? (0xfffeu - s) | ((s + i) << 16) : 0xffffffffu,
                s ? 0xe4e4e4e4u ^ (i * 0x11111111u) : 0u
            };
            std::memcpy(source.pixels.data() + std::size_t(s) * stride + i * 16, block, 16);
        }
    }
    return source;
}
} // namespace

TEST_CASE("Atlas upload keeps every decoded mip across both banks", "[gpu][atlas-upload]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context, 0);
    for (const auto kind : {AtlasKind::Diffuse, AtlasKind::Normal}) {
        const bool normal = kind == AtlasKind::Normal;
        constexpr auto count = kAtlasBankSize + 3;
        auto source = Source(count, kind);
        const auto original = source.UploadToD3D11TextureArrays(device.Get());
        AtlasUpload layout(std::move(source));
        REQUIRE(layout.BytesSaved() == (normal ? count : count / 2) * (stride / 2));
        REQUIRE(layout.Remapped() == !normal);
        CHECK(layout.DeviceSlice(0) == 0);
        CHECK(layout.DeviceSlice(1) == (normal ? 1u : kAtlasBankSize));
        CHECK(layout.DeviceSlice(2) == (normal ? 2u : 1u));
        viewer::PhotoCatalog catalog;
        catalog.Add(layout, normal);
        CHECK(catalog.paths.at((normal ? kMaxAtlasSlices : 0) + layout.DeviceSlice(1)) == "1.dds");
        CHECK(catalog.paths.at((normal ? kMaxAtlasSlices : 0) + layout.DeviceSlice(2)) == "2.dds");
        CHECK_THROWS(catalog.Add(layout, normal));
        const auto uploaded = layout.Upload(device.Get());
        for (const auto bank : {0u, 1u}) {
            REQUIRE(uploaded[bank].Get() != nullptr);
            D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
            uploaded[bank]->GetDesc(&desc);
            CHECK(desc.Format == (bank || normal ? DXGI_FORMAT_BC1_UNORM : DXGI_FORMAT_BC3_UNORM));
            CHECK(desc.Texture2DArray.MipLevels == 4);
        }
        CheckDecoded(device.Get(), original, layout, uploaded, side, normal);
    }
}

TEST_CASE("Unused grass alpha stays out of the half-size BC1 bank", "[gpu][atlas-upload]")
{
    viewer::Scene scene;
    auto& asset = scene.assets.emplace_back();
    asset.materials.resize(2);
    asset.materials[0].flags = kMaterialFlagAlphaTest;
    scene.assetDiffuseSlices = {{1, 3}}; // Slice 2 has alpha but no grass consumer.
    GrassLod lod;
    const auto layout = viewer::PrepareDiffuseUpload(Source(4, AtlasKind::Diffuse), scene, {}, lod, true);
    CHECK(layout.DeviceSlice(2) < kAtlasBankSize);
    CHECK_FALSE(layout.DroppedAlpha(2));
    CHECK(layout.DeviceSlice(3) == kAtlasBankSize);
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context, 0);
    const auto views = layout.Upload(device.Get(), true);
    REQUIRE(views[1]);
    D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
    views[1]->GetDesc(&desc);
    CHECK(desc.Format == DXGI_FORMAT_BC1_UNORM);
    CHECK(desc.Texture2DArray.MipLevels == 3);
}

TEST_CASE("Full-size cutouts take priority when unused alpha cannot fit in bank zero", "[gpu][atlas-upload]")
{
    // Bank 0 fits the fallback and all cutouts, leaving no room for slice 2.
    std::vector<std::uint8_t> keepFull(kAtlasBankSize + 2, 1);
    keepFull[0] = keepFull[2] = keepFull[3] = 0;
    const AtlasUpload layout(Source(kAtlasBankSize + 2, AtlasKind::Diffuse), {}, keepFull);
    CHECK(layout.DeviceSlice(kAtlasBankSize + 1) < kAtlasBankSize);
    CHECK(layout.DeviceSlice(2) == kAtlasBankSize);
    CHECK(layout.DeviceSlice(3) == kAtlasBankSize + 1);
    CHECK(layout.BytesSaved() == 0);
}

TEST_CASE("Small cards keep cutouts full size while forced half reduces every bank", "[gpu][atlas-upload]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context, 0);
    const auto width = [](const AtlasViews& views, uint32_t slice) {
        const auto& srv = views.at(slice / kAtlasBankSize);
        REQUIRE(srv);
        ComPtr<ID3D11Resource> resource;
        srv->GetResource(&resource);
        ComPtr<ID3D11Texture2D> tex;
        REQUIRE(SUCCEEDED(resource.As(&tex)));
        D3D11_TEXTURE2D_DESC desc{};
        tex->GetDesc(&desc);
        REQUIRE(slice % kAtlasBankSize < desc.ArraySize);
        return desc.Width;
    };
    for (const bool automatic : {true, false}) {
        viewer::Scene scene;
        auto& asset = scene.assets.emplace_back();
        asset.materials.resize(5);
        asset.materials[1].flags = kMaterialFlagAlphaTest | kMaterialFlagFoliage;
        asset.materials[3].flags = kMaterialFlagAlphaTest;
        asset.materials[4].flags = kMaterialFlagFoliage;
        // Slice 1 is fully opaque in the DDS but used for cutouts too.
        scene.assetDiffuseSlices = scene.assetNormalSlices = {{1, 1, 3, 2, 4}};
        GrassLod lod;
        const auto diffuse = viewer::PrepareDiffuseUpload(Source(5, AtlasKind::Diffuse), scene, {}, lod, automatic);
        auto normals = Source(5, AtlasKind::Normal);
        const viewer::SurfaceMasks masks(normals);
        const auto normal = viewer::PrepareNormalUpload(std::move(normals), scene, automatic);
        for (const auto* atlas : {&diffuse, &normal}) {
            const auto views = atlas->Upload(device.Get(), true);
            CHECK(width(views, atlas->DeviceSlice(1)) == (automatic ? side : side / 2));
            CHECK(width(views, atlas->DeviceSlice(2)) == (automatic ? side : side / 2));
            CHECK(width(views, atlas->DeviceSlice(3)) == side / 2);
            CHECK(width(views, atlas->DeviceSlice(4)) == (automatic ? side : side / 2));
        }
        const auto maskViews = masks.Upload(device.Get(), &normal);
        for (const auto slice : scene.assetNormalSlices[0]) CHECK(width(maskViews, slice) == side);
        CHECK(scene.assetNormalSlices[0][2] == normal.DeviceSlice(3));
        CHECK(scene.assetDiffuseSlices[0][2] == diffuse.DeviceSlice(3));
    }
}

TEST_CASE("Small-card ActiveCellWhitelist promotes rock/cliff/mountain slices into Bank 0 with exact VRAM accounting and cap safety",
          "[gpu][atlas-upload][active-cell-whitelist]")
{
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context, 0);
    const auto width = [](const AtlasViews& views, uint32_t slice) {
        const auto& srv = views.at(slice / kAtlasBankSize);
        REQUIRE(srv);
        ComPtr<ID3D11Resource> resource;
        srv->GetResource(&resource);
        ComPtr<ID3D11Texture2D> tex;
        REQUIRE(SUCCEEDED(resource.As(&tex)));
        D3D11_TEXTURE2D_DESC desc{};
        tex->GetDesc(&desc);
        REQUIRE(slice % kAtlasBankSize < desc.ArraySize);
        return desc.Width;
    };

    // Part A: keepWhitelistFull=false vs true on both diffuse and normal atlases.
    // Rock/cliff/mountain slices promote to full size; architecture & clutter stay half size (bounded VRAM, no mid-city cutoff).
    for (const bool keepWhitelist : {false, true}) {
        viewer::Scene scene;
        auto& asset = scene.assets.emplace_back();
        asset.materials.resize(5);
        asset.materials[4].flags = kMaterialFlagAlphaTest;
        scene.assetDiffuseSlices = scene.assetNormalSlices = {{1, 2, 3, 4, 5}};

        auto makeAtlas = [](AtlasKind kind) {
            auto a = Source(6, kind);
            a.paths[1] = "textures\\landscape\\mountains\\mountainslab01.dds";
            a.paths[2] = "textures\\landscape\\rocks\\rockcliff02.dds";
            a.paths[3] = "textures\\architecture\\whiterun\\wrstonewall01.dds";
            a.paths[4] = "textures\\clutter\\woodbarrel01.dds";
            a.paths[5] = "textures\\landscape\\trees\\treepine01.dds";
            return a;
        };

        GrassLod lod;
        viewer::WhitelistAtlasKeepStats diffStats{}, normStats{};
        const auto diffuse = viewer::PrepareDiffuseUpload(makeAtlas(AtlasKind::Diffuse), scene, {}, lod,
                                                          /*halfOpaque=*/true, keepWhitelist, &diffStats);
        const auto normal = viewer::PrepareNormalUpload(makeAtlas(AtlasKind::Normal), scene,
                                                        /*halfOpaque=*/true, keepWhitelist, &normStats);

        CHECK(diffStats.rockCliffKept == (keepWhitelist ? 2u : 0u));
        CHECK(normStats.rockCliffKept == (keepWhitelist ? 2u : 0u));
        CHECK((diffStats.addedBytes > 0u) == keepWhitelist);
        CHECK((normStats.addedBytes > 0u) == keepWhitelist);

        for (const auto* atlas : {&diffuse, &normal}) {
            const auto views = atlas->Upload(device.Get(), true);
            CHECK(width(views, atlas->DeviceSlice(1)) == (keepWhitelist ? side : side / 2)); // mountain
            CHECK(width(views, atlas->DeviceSlice(2)) == (keepWhitelist ? side : side / 2)); // rock/cliff
            CHECK(width(views, atlas->DeviceSlice(3)) == side / 2);                          // architecture stays half
            CHECK(width(views, atlas->DeviceSlice(4)) == side / 2);                          // clutter stays half
            CHECK(width(views, atlas->DeviceSlice(5)) == side);                              // cutout stays full
        }
    }

    // Part B: Bank-0 cap safety (<= 1536 slots, leaves Bank 1 intact for selective BC1 split).
    // Slice 0 fallback occupies 1 Bank-0 slot; 1532 cutouts + slice 0 = 1533 slots used, leaving 3 slots before 1536.
    {
        constexpr UINT kCutouts = 1532;
        constexpr UINT kRockCount = 5;
        constexpr UINT kClutterCount = 4;
        constexpr UINT kTotal = 1 + kCutouts + kRockCount + kClutterCount;
        auto source = Source(kTotal, AtlasKind::Diffuse);
        viewer::Scene scene;
        auto& asset = scene.assets.emplace_back();
        asset.materials.resize(kTotal - 1);
        scene.assetDiffuseSlices.emplace_back(kTotal - 1);
        for (UINT i = 1; i < kTotal; ++i) {
            scene.assetDiffuseSlices[0][i - 1] = i;
            if (i <= kCutouts) {
                asset.materials[i - 1].flags = kMaterialFlagAlphaTest;
                source.paths[i] = "textures\\landscape\\trees\\cutout_" + std::to_string(i) + ".dds";
            } else if (i <= kCutouts + kRockCount) {
                source.paths[i] = "textures\\landscape\\mountains\\mtn_" + std::to_string(i) + ".dds";
            } else {
                source.paths[i] = "textures\\clutter\\misc_" + std::to_string(i) + ".dds";
            }
        }
        GrassLod lod;
        viewer::WhitelistAtlasKeepStats stats{};
        const auto layout = viewer::PrepareDiffuseUpload(std::move(source), scene, {}, lod,
                                                         /*halfOpaque=*/true, /*keepWhitelistFull=*/true, &stats);
        CHECK(stats.existingFull == kCutouts);
        CHECK(stats.rockCliffKept == 3u); // capped strictly at 1536 Bank-0 slots (1 + 1532 + 3)
        CHECK(stats.addedBytes > 0u);
        for (UINT i = kCutouts + 1; i <= kCutouts + 3; ++i)
            CHECK(layout.DeviceSlice(i) < kAtlasBankSize);
        UINT bank1Count = 0u;
        for (UINT i = 1; i < kTotal; ++i)
            if (layout.DeviceSlice(i) >= kAtlasBankSize) ++bank1Count;
        CHECK(bank1Count >= 1u); // Bank 1 preserved for selective BC1 split
    }

    // Part C: keepWhitelistFull=true with halfOpaque=false is a clean no-op.
    {
        auto source = Source(3, AtlasKind::Diffuse);
        source.paths[1] = "textures\\landscape\\rocks\\rock01.dds";
        source.paths[2] = "textures\\landscape\\mountains\\mtn01.dds";
        viewer::Scene scene;
        GrassLod lod;
        viewer::WhitelistAtlasKeepStats stats{};
        (void)viewer::PrepareDiffuseUpload(std::move(source), scene, {}, lod,
                                           /*halfOpaque=*/false, /*keepWhitelistFull=*/true, &stats);
        CHECK(stats.rockCliffKept == 0u);
        CHECK(stats.addedBytes == 0u);
    }
}

TEST_CASE("Source photos upload the original DDS tail and retain the atlas for unsupported maps",
          "[gpu][photo][source-dds]")
{
    namespace fs = std::filesystem;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context, 0);
    const auto shaders = viewer::StandaloneShaders(fs::path(PROJECT_ROOT) / "src/viewer/Shaders");
    const auto root = fs::temp_directory_path() /
        ("snan-photo-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(GetTickCount64()));
    REQUIRE(fs::create_directory(root));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{root};
    REQUIRE(fs::create_directory(root / "textures"));
    world::VirtualFileSystem vfs;
    vfs.MountLooseRoot(root);
    viewer::PhotoCatalog catalog;
    catalog.paths.resize(viewer::kPhotoSlots);
    viewer::PhotoDemand demand{};
    auto dds = [&](UINT id, bool dx10, bool cube, bool truncated) {
        const auto name = "textures\\" + std::to_string(id) + ".dds";
        catalog.paths[id] = name;
        demand[id] = 64;
        std::ofstream out(root / name, std::ios::binary);
        UINT words[37]{};
        words[0] = 0x20534444; words[1] = 124; words[2] = 0xa1007;
        words[3] = 128; words[4] = 256; words[5] = dx10 ? 32768 : 16384; words[7] = 9;
        words[19] = 32; words[20] = 4; words[21] = dx10 ? 0x30315844 : 0x31545844;
        words[27] = 0x401008;
        words[32] = DXGI_FORMAT_BC7_UNORM_SRGB; words[33] = 3; words[34] = cube ? 4 : 0; words[35] = 1;
        out.write(reinterpret_cast<const char*>(words), dx10 ? 148 : 128);
        for (UINT level = 0; level < 9; ++level) {
            const auto bytes = std::max(1u, 64u >> level) * std::max(1u, 32u >> level) * (dx10 ? 16u : 8u);
            std::string data(bytes, char(level + 17));
            out.write(data.data(), bytes - (truncated && level == 8 ? 1 : 0));
        }
        REQUIRE(out.good());
    };
    dds(2049, false, false, false);
    dds(kMaxAtlasSlices + 7, true, false, false);
    dds(51, true, true, false);
    dds(52, false, false, true);
    catalog.paths[53] = "textures\\missing.dds";
    demand[53] = 4;
    dds(54, false, false, false);
    demand[54] = 0;
    constexpr auto budget = 1u << 20;
    viewer::PhotoSources sources;
    sources.Build(device.Get(), shaders, catalog, demand, vfs, budget);
    CHECK(sources.requested == 5);
    CHECK(sources.loaded == 2);
    CHECK(sources.unsupported == 3);
    CHECK(sources.fullChains == 0);
    CHECK(sources.normals == 1);
    REQUIRE(sources.draw.banks.size() == 2);
    CHECK(sources.draw.loaded == 2);
    CHECK(sources.draw.requested == 5);
    size_t bytes = 0;
    for (const auto& image : sources.draw.banks) {
        ComPtr<ID3D11Resource> resource;
        image->GetResource(&resource);
        ComPtr<ID3D11Texture2D> src, staging;
        REQUIRE(SUCCEEDED(resource.As(&src)));
        D3D11_TEXTURE2D_DESC desc{};
        src->GetDesc(&desc);
        REQUIRE(desc.Width == 128);
        REQUIRE(desc.Height == 64);
        REQUIRE(desc.ArraySize == 1);
        REQUIRE(desc.MipLevels == 8);
        REQUIRE((desc.Format == DXGI_FORMAT_BC1_UNORM || desc.Format == DXGI_FORMAT_BC7_UNORM));
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        REQUIRE(SUCCEEDED(device->CreateTexture2D(&desc, nullptr, &staging)));
        context->CopyResource(staging.Get(), src.Get());
        for (UINT i = 0; i < desc.MipLevels; ++i) {
            D3D11_MAPPED_SUBRESOURCE mapped{};
            REQUIRE(SUCCEEDED(context->Map(staging.Get(), i, D3D11_MAP_READ, 0, &mapped)));
            const auto pitch = std::max(1u, 32u >> i) * (desc.Format == DXGI_FORMAT_BC1_UNORM ? 8u : 16u);
            const auto rows = std::max(1u, 16u >> i);
            const std::string expected(pitch, char(i + 18));
            for (UINT row = 0; row < rows; ++row)
                CHECK(std::memcmp(static_cast<const char*>(mapped.pData) + row * mapped.RowPitch, expected.data(), pitch) == 0);
            bytes += size_t(pitch) * rows;
            context->Unmap(staging.Get(), i);
        }
    }
    CHECK(sources.payloadBytes == bytes);
    CHECK(sources.originalBytes == bytes + 128 + 148 + 16384 + 32768);
    CHECK(sources.readBytes == bytes + 4 * 148);
    // A valid sheet can still fit when a second one doesn't. The original
    // SATL binding remains available at every unpopulated lookup index.
    viewer::PhotoSources partial;
    partial.draw.ps = sources.draw.ps;
    partial.Build(device.Get(), root / "no-shaders", catalog, demand, vfs, bytes / 3);
    CHECK(partial.draw.ps[0].Get() == sources.draw.ps[0].Get());
    CHECK(partial.draw.ps[1].Get() == sources.draw.ps[1].Get());
    CHECK(partial.loaded == 1);
    CHECK(partial.normals == 0);
    CHECK(partial.requested == 5);
    CHECK(partial.payloadBytes == bytes / 3);
    CHECK(partial.readBytes == bytes / 3 + 4 * 148);
    CHECK(std::ranges::any_of(partial.report, [](const auto& line) { return line.contains("\tbudget\tatlas\t"); }));
    std::stop_source stop;
    stop.request_stop();
    REQUIRE_THROWS(viewer::PhotoSources{}.Build(device.Get(), shaders, catalog, demand, vfs, budget, stop.get_token()));
    REQUIRE_THROWS(viewer::PhotoSources{}.Build(device.Get(), shaders, catalog, demand, vfs, 1));
    demand[2049] = demand[kMaxAtlasSlices + 7] = 0;
    REQUIRE_THROWS(viewer::PhotoSources{}.Build(device.Get(), shaders, catalog, demand, vfs, budget));
}

TEST_CASE("Atlas upload preserves unsupported blocks and capacity limits", "[gpu][atlas-upload]")
{
    auto all = Source(2, AtlasKind::Diffuse);
    const AtlasUpload opaque(std::move(all));
    CHECK(opaque.BytesSaved() == stride);
    CHECK_FALSE(opaque.Remapped());

    for (const UINT color : {0xffff1234u, 0xbbbbbbbbU}) {
        auto src = Source(1, AtlasKind::Normal);
        auto* p = src.pixels.data() + stride - 8;
        std::memcpy(p, &color, 4);
        p[4] = 3; // BC1 selector 3 would produce transparency
        CHECK(AtlasUpload(std::move(src)).BytesSaved() == 0);
    }
    auto src = Source(kMaxAtlasSlices, AtlasKind::Diffuse);
    src.pixels[stride + 2] = 6; // alpha endpoints of 255, non-opaque selector
    const AtlasUpload full(std::move(src));
    CHECK_FALSE(full.Remapped());
    CHECK(full.BytesSaved() == 0);
    CHECK(full.DeviceSlice(kMaxAtlasSlices - 1) == kMaxAtlasSlices - 1);
    auto bad = Source(1, AtlasKind::Normal);
    bad.pixels.pop_back();
    CHECK_THROWS(AtlasUpload(std::move(bad)));
}

TEST_CASE("Diffuse remap follows scene materials, packed snow, and validated grass", "[gpu][atlas-upload]")
{
    viewer::Scene scene;
    scene.instances.resize(2);
    scene.assetDiffuseSlices = {{0, 1, 2}, {3, 2, 1, 3}};
    scene.instances[0].snow = {float((3u << 12) | 1581u), 71.f};
    std::vector<std::uint32_t> slices{0, 2, 3};
    GrassLod lod;
    lod.entries.push_back({2, 3, 8.f, 0.f, 4.f});
    lod.rgba.resize(GrassLod::sliceBytes);
    REQUIRE(lod.valid(slices));
    const auto upload = viewer::PrepareDiffuseUpload(Source(4, AtlasKind::Diffuse), scene, slices, lod);
    CHECK(upload.Paths()[3] == "3.dds");
    CHECK(upload.DeviceSlice(3) == 2049);
    CHECK(scene.assetDiffuseSlices == std::vector<std::vector<std::uint32_t>>{{0, 2048, 1}, {2049, 1, 2048, 2049}});
    CHECK(scene.instances[0].snow.x == float((2049u << 12) | 1581u));
    CHECK(scene.instances[0].snow.y == 71.f);
    CHECK(scene.instances[1].snow.x == 0.f);
    CHECK(slices == std::vector<std::uint32_t>{0, 1, 2049});
    CHECK(lod.valid(slices));
    CHECK_THROWS((void)viewer::PrepareDiffuseUpload(Source(4, AtlasKind::Normal), scene, slices, lod));
}

TEST_CASE("Only exclusively opaque diffuse consumers can drop nontrivial alpha", "[gpu][atlas-upload]")
{
    // Even nonzero slices in Source have a non-opaque final mip.
    viewer::Scene scene;
    scene.assets.resize(2);
    scene.assets[0].materials.resize(6);
    scene.assets[1].materials.resize(2);
    scene.assets[1].materials[0].flags = kMaterialFlagAlphaTest;
    scene.assets[1].materials[1].flags = kMaterialFlagAlphaBlend;
    scene.assetDiffuseSlices = {{2, 4, 6, 8, 10, 12}, {4, 6}};
    std::vector<std::uint32_t> grass{8};
    GrassLod lod;
    lod.entries.push_back({0, 10, 8.f, 0.f, 4.f});
    auto source = Source(15, AtlasKind::Diffuse);
    // Slice 12 uses selectors that would decode differently in BC1.
    const UINT ascending = 0xffff1234u;
    std::memcpy(source.pixels.data() + 12 * stride + 8, &ascending, sizeof(ascending));
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context, 0);
    const auto original = source.UploadToD3D11TextureArrays(device.Get());
    const auto upload = viewer::PrepareDiffuseUpload(std::move(source), scene, grass, lod);
    REQUIRE(upload.BytesSaved() == 8 * stride / 2);
    for (UINT i = 0; i < 15; ++i) CHECK(upload.DroppedAlpha(i) == (i == 2));
    CHECK(scene.assetDiffuseSlices[0][1] == scene.assetDiffuseSlices[1][0]);
    CHECK(scene.assetDiffuseSlices[0][2] == scene.assetDiffuseSlices[1][1]);
    CHECK(scene.assetDiffuseSlices[0][3] == grass[0]);
    CHECK(scene.assetDiffuseSlices[0][4] == lod.entries[0].diffuse);
    CheckDecoded(device.Get(), original, upload, upload.Upload(device.Get()), side, false);

    std::vector<std::uint8_t> usage(3, 1);
    CHECK_THROWS(AtlasUpload(Source(2, AtlasKind::Diffuse), usage));
    CHECK_THROWS(AtlasUpload(Source(3, AtlasKind::Normal), usage));
    // A full pair of banks can force eligible slices back into BC3.
    usage.assign(kMaxAtlasSlices, 0);
    usage[2] = 1;
    usage[kMaxAtlasSlices - 2] = 1;
    const AtlasUpload full(Source(kMaxAtlasSlices, AtlasKind::Diffuse), usage);
    CHECK(full.DroppedAlpha(2));
    CHECK_FALSE(full.DroppedAlpha(kMaxAtlasSlices - 2));
    CHECK_FALSE(full.DroppedAlpha(6));
}

TEST_CASE("Check actual world diffuse atlas against every sampled mip", "[.][gpu][world-atlas]")
{
    // Opt in explicitly. The original and packed GPU atlases coexist for this test.
    wchar_t path[32768]{};
    const DWORD length = GetEnvironmentVariableW(L"SNAN_TEST_ATLAS_CACHE", path, ARRAYSIZE(path));
    if (!length || length >= ARRAYSIZE(path)) SKIP("Set SNAN_TEST_ATLAS_CACHE to one cooked world directory");
    const std::filesystem::path dir(path);
    viewer::Scene scene;
    SnanTextureAtlas source;
    std::string error;
    viewer::RealTamrielLoadOptions options;
    options.diskBackedGeometry = true;
    INFO(error);
    REQUIRE(viewer::BuildRealTamrielScene(dir / "world.swld", dir / "world.sman", dir / "diffuse.satl",
                                          scene, &source, &error, options));
    std::vector<std::uint32_t> slices;
    GrassLod lod;
    if (std::filesystem::exists(dir / "grass.sgrs")) {
        SgrsGrassCache grass;
        REQUIRE(LoadSgrsFile(dir / "grass.sgrs", grass, &error));
        slices = viewer::ResolveGrassDiffuseSlices(grass, source);
        if (std::filesystem::exists(dir / "grass.slod"))
            lod = LoadGrassLod(dir / "grass.slod", grass, source, slices);
    }
    const auto oldSavings = AtlasUpload(SnanTextureAtlas(source)).BytesSaved();
    const auto total = source.pixels.size();
    const auto width = source.sliceSize;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    test::MakeDevice(device, context, 0);
    const auto original = source.UploadToD3D11TextureArrays(device.Get());
    const auto layout = viewer::PrepareDiffuseUpload(std::move(source), scene, slices, lod);
    const auto uploaded = layout.Upload(device.Get());
    std::size_t rgbOnly = 0;
    for (UINT i = 0; i < layout.Paths().size(); ++i) rgbOnly += layout.DroppedAlpha(i);
    std::printf("[world-atlas] %zu slices, %zu omitted alpha, %.2f -> %.2f MiB of diffuse texels\n",
                layout.Paths().size(), rgbOnly, (total - oldSavings) / 1048576., (total - layout.BytesSaved()) / 1048576.);
    CHECK(layout.BytesSaved() >= oldSavings);
    CheckDecoded(device.Get(), original, layout, uploaded, width, false);
}
