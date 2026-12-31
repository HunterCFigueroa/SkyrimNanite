// Milestone 1 — Unified SW + HW Visibility Buffer & 8x8 Tiled 4-Bin Material Resolve tests.
// Runs strictly on non-debug D3D11 WARP via tests/D3D11TestMain.cpp.

#include "TestDevice.h"
#include "TestHostShaders.inl"
#include "core/Quantization.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/SceneBuilder.h"

#include <DirectXMath.h>
#include <DirectXPackedVector.h>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace
{
using namespace DirectX;
using namespace snan;
using namespace snan::viewer;
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

struct UvTempDir
{
    fs::path path;
    explicit UvTempDir(const char* prefix)
    {
        do {
            path = fs::temp_directory_path() / (std::string(prefix) + "-" + std::to_string(std::random_device{}()));
        } while (!fs::create_directory(path));
    }
    ~UvTempDir()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct ColorSurface
{
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11ShaderResourceView> srv;
    UINT width = 0;
    UINT height = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
};

struct DepthSurface
{
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11DepthStencilView> dsv;
    ComPtr<ID3D11ShaderResourceView> srv;
};

ColorSurface MakeColorSurface(ID3D11Device* dev, UINT w, UINT h, DXGI_FORMAT fmt)
{
    ColorSurface out;
    out.width = w;
    out.height = h;
    out.format = fmt;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w;
    d.Height = h;
    d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.Format = fmt;
    d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &out.tex)));
    REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(out.tex.Get(), nullptr, &out.rtv)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(out.tex.Get(), nullptr, &out.srv)));
    return out;
}

DepthSurface MakeDepthSurface(ID3D11Device* dev, UINT w, UINT h)
{
    DepthSurface out;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w;
    d.Height = h;
    d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.Format = DXGI_FORMAT_R32_TYPELESS;
    d.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &out.tex)));
    D3D11_DEPTH_STENCIL_VIEW_DESC dsvDesc{};
    dsvDesc.Format = DXGI_FORMAT_D32_FLOAT;
    dsvDesc.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(out.tex.Get(), &dsvDesc, &out.dsv)));
    D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.Format = DXGI_FORMAT_R32_FLOAT;
    srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srvDesc.Texture2D.MipLevels = 1;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(out.tex.Get(), &srvDesc, &out.srv)));
    return out;
}

ComPtr<ID3D11ShaderResourceView> MakeCutoutAtlas(ID3D11Device* dev)
{
    // Slice 0: solid white opaque.
    // Slice 1: left half bright green opaque, right half fully transparent (for alpha cutout test).
    constexpr UINT w = 8, h = 8, slices = 2;
    std::vector<std::uint32_t> data(w * h * slices, 0xFFFFFFFFu);
    for (UINT y = 0; y < h; ++y) {
        for (UINT x = 0; x < w; ++x) {
            const UINT idx = w * h + y * w + x;
            data[idx] = (x < w / 2) ? 0xFF00FF00u : 0x00000000u;
        }
    }
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = slices;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init[slices]{
        { data.data(), w * 4u, w * h * 4u },
        { data.data() + w * h, w * 4u, w * h * 4u }
    };
    ComPtr<ID3D11Texture2D> tex;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, init, &tex)));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray.MipLevels = 1;
    sd.Texture2DArray.ArraySize = slices;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), &sd, &srv)));
    return srv;
}

std::vector<float> ReadbackSurfaceFloat4(ID3D11Device* dev, ID3D11DeviceContext* ctx, const ColorSurface& s)
{
    D3D11_TEXTURE2D_DESC d{};
    s.tex->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING;
    d.BindFlags = 0;
    d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> staging;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &staging)));
    ctx->CopyResource(staging.Get(), s.tex.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    REQUIRE(SUCCEEDED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &m)));
    std::vector<float> out(static_cast<std::size_t>(s.width) * s.height * 4u);
    for (UINT y = 0; y < s.height; ++y) {
        const auto* row = static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch;
        for (UINT x = 0; x < s.width; ++x) {
            const std::size_t dst = (static_cast<std::size_t>(y) * s.width + x) * 4u;
            if (s.format == DXGI_FORMAT_R16G16B16A16_FLOAT) {
                const auto* h4 = reinterpret_cast<const PackedVector::HALF*>(row) + x * 4u;
                for (int c = 0; c < 4; ++c) out[dst + c] = PackedVector::XMConvertHalfToFloat(h4[c]);
            } else if (s.format == DXGI_FORMAT_R8G8B8A8_UNORM) {
                const auto* u4 = row + x * 4u;
                for (int c = 0; c < 4; ++c) out[dst + c] = float(u4[c]) / 255.0f;
            } else {
                FAIL("Unsupported readback format");
            }
        }
    }
    ctx->Unmap(staging.Get(), 0);
    return out;
}

struct ParityMetrics
{
    double mae = 0.0;
    double maxAbs = 0.0;
    double within1Over255 = 1.0;
    std::size_t nonFiniteCount = 0;
};

ParityMetrics CompareFloat4(const std::vector<float>& a, const std::vector<float>& b)
{
    REQUIRE(a.size() == b.size());
    REQUIRE(!a.empty());
    ParityMetrics m;
    double sum = 0.0;
    const std::size_t pixels = a.size() / 4u;
    std::size_t okPixels = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        bool ok = true;
        for (int c = 0; c < 4; ++c) {
            const float va = a[i * 4u + c];
            const float vb = b[i * 4u + c];
            if (!std::isfinite(va) || !std::isfinite(vb)) {
                ++m.nonFiniteCount;
                ok = false;
                continue;
            }
            const double diff = std::abs(double(va) - double(vb));
            sum += diff;
            m.maxAbs = std::max(m.maxAbs, diff);
            if (diff > 1.0 / 255.0 + 1e-6) ok = false;
        }
        if (ok) ++okPixels;
    }
    m.mae = sum / static_cast<double>(a.size());
    m.within1Over255 = static_cast<double>(okPixels) / static_cast<double>(pixels);
    return m;
}

ParityMetrics CompareRgba8(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b)
{
    std::vector<float> fa(a.size() * 4u), fb(b.size() * 4u);
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (int c = 0; c < 4; ++c) {
            fa[i * 4u + c] = float((a[i] >> (c * 8)) & 0xFFu) / 255.0f;
            fb[i * 4u + c] = float((b[i] >> (c * 8)) & 0xFFu) / 255.0f;
        }
    }
    return CompareFloat4(fa, fb);
}

float MaxAbsDepthDiff(const std::vector<float>& a, const std::vector<float>& b)
{
    REQUIRE(a.size() == b.size());
    float maxDiff = 0.0f;
    std::size_t nonFinite = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++nonFinite;
            continue;
        }
        maxDiff = std::max(maxDiff, std::abs(a[i] - b[i]));
    }
    REQUIRE(nonFinite == 0u);
    return maxDiff;
}

XMFLOAT4X4 StoreM(XMMATRIX m)
{
    XMFLOAT4X4 out;
    XMStoreFloat4x4(&out, m);
    return out;
}

void FinishAssetBounds(SnanAsset& a)
{
    float mn[3] = { 1e30f, 1e30f, 1e30f };
    float mx[3] = { -1e30f, -1e30f, -1e30f };
    for (const auto& v : a.vertices) {
        for (int k = 0; k < 3; ++k) {
            mn[k] = std::min(mn[k], v.pos[k]);
            mx[k] = std::max(mx[k], v.pos[k]);
        }
    }
    float cx = 0.5f * (mn[0] + mx[0]);
    float cy = 0.5f * (mn[1] + mx[1]);
    float cz = 0.5f * (mn[2] + mx[2]);
    float r = 0.0f;
    for (const auto& v : a.vertices) {
        const float dx = v.pos[0] - cx, dy = v.pos[1] - cy, dz = v.pos[2] - cz;
        r = std::max(r, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    r = std::max(r, 1.0f);
    for (int k = 0; k < 3; ++k) {
        a.aabbMin[k] = mn[k];
        a.aabbMax[k] = mx[k];
    }
    a.boundingSphere[0] = cx;
    a.boundingSphere[1] = cy;
    a.boundingSphere[2] = cz;
    a.boundingSphere[3] = r;
    for (auto& g : a.groups) {
        g.center[0] = cx;
        g.center[1] = cy;
        g.center[2] = cz;
        g.radius = r;
    }
    for (auto& c : a.clusters) {
        c.center[0] = cx;
        c.center[1] = cy;
        c.center[2] = cz;
        c.radius = r;
        for (int k = 0; k < 3; ++k) {
            c.aabbMin[k] = mn[k];
            c.aabbMax[k] = mx[k];
        }
    }
}

SnanAsset MakeQuadAsset(float halfW, float halfH, const SnanMaterialRecord& mat,
                        std::uint32_t vertColor = 0xFFFFFFFFu, bool doubleSided = true,
                        std::uint32_t canopyAux = 0u)
{
    SnanAsset a;
    a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
    a.materials.push_back(mat);
    const std::array<std::array<float, 3>, 4> pts{{
        { -halfW, 0.0f, -halfH }, { halfW, 0.0f, -halfH },
        { halfW, 0.0f, halfH }, { -halfW, 0.0f, halfH }
    }};
    const std::array<std::array<float, 2>, 4> uvs{{
        { 0.0f, 1.0f }, { 1.0f, 1.0f }, { 1.0f, 0.0f }, { 0.0f, 0.0f }
    }};
    for (int i = 0; i < 4; ++i) {
        SnanGpuVertex v{};
        v.pos[0] = pts[i][0];
        v.pos[1] = pts[i][1];
        v.pos[2] = pts[i][2];
        v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
        v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
        v.uvHalf = PackHalf2(uvs[i][0], uvs[i][1]);
        v.colorRgba8 = vertColor;
        v.aux = canopyAux;
        a.vertices.push_back(v);
    }
    a.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
    a.packedTriangles.push_back(0u | (2u << 8) | (3u << 16));
    SnanGpuGroup g{};
    g.error = 1.0e20f;
    g.clusterOffset = 0u;
    g.clusterCount = 1u;
    g.depth = 0u;
    a.groups.push_back(g);
    SnanGpuCluster c{};
    c.refinedGroup = -1;
    c.parentGroup = 0u;
    c.vertexOffset = 0u;
    c.triangleOffset = 0u;
    c.packedCounts = PackClusterCounts(4u, 2u);
    c.packedMeta = PackClusterMeta(0u, 0u, doubleSided ? kClusterFlagDoubleSided : kClusterFlagNone);
    c.packedCone = 0x7F000000u;
    a.clusters.push_back(c);
    FinishAssetBounds(a);
    SnanSubmeshRecord sm{};
    sm.materialIndex = 0u;
    sm.groupOffset = 0u;
    sm.groupCount = 1u;
    sm.clusterOffset = 0u;
    sm.clusterCount = 1u;
    sm.levelCount = 1u;
    for (int k = 0; k < 3; ++k) {
        sm.aabbMin[k] = a.aabbMin[k];
        sm.aabbMax[k] = a.aabbMax[k];
    }
    a.submeshes.push_back(sm);
    return a;
}

SnanAsset MakeMicroGridAsset(float halfSpan, const SnanMaterialRecord& mat)
{
    constexpr unsigned side = 8;
    SnanAsset a;
    a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
    a.materials.push_back(mat);
    for (unsigned z = 0; z < side; ++z) {
        for (unsigned x = 0; x < side; ++x) {
            const float u = float(x) / float(side - 1);
            const float v = float(z) / float(side - 1);
            SnanGpuVertex vert{};
            vert.pos[0] = (u * 2.0f - 1.0f) * halfSpan;
            vert.pos[1] = 0.0f;
            vert.pos[2] = (v * 2.0f - 1.0f) * halfSpan;
            vert.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
            vert.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
            vert.uvHalf = PackHalf2(u, v);
            vert.colorRgba8 = 0xFFC0D0E0u;
            a.vertices.push_back(vert);
        }
    }
    for (unsigned z = 0; z + 1 < side; ++z) {
        for (unsigned x = 0; x + 1 < side; ++x) {
            const std::uint32_t i0 = z * side + x;
            const std::uint32_t i1 = i0 + 1u;
            const std::uint32_t i2 = i0 + side;
            const std::uint32_t i3 = i2 + 1u;
            a.packedTriangles.push_back(i0 | (i1 << 8) | (i3 << 16));
            a.packedTriangles.push_back(i0 | (i3 << 8) | (i2 << 16));
        }
    }
    SnanGpuGroup g{};
    g.clusterOffset = 0u;
    g.clusterCount = 1u;
    g.error = 1.0e20f;
    a.groups.push_back(g);
    SnanGpuCluster c{};
    c.parentGroup = 0u;
    c.refinedGroup = -1;
    c.vertexOffset = 0u;
    c.triangleOffset = 0u;
    c.packedCounts = PackClusterCounts(side * side, (side - 1) * (side - 1) * 2);
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u;
    a.clusters.push_back(c);
    FinishAssetBounds(a);
    SnanSubmeshRecord sm{};
    sm.materialIndex = 0u;
    sm.groupCount = 1u;
    sm.clusterCount = 1u;
    sm.levelCount = 1u;
    for (int k = 0; k < 3; ++k) {
        sm.aabbMin[k] = a.aabbMin[k];
        sm.aabbMax[k] = a.aabbMax[k];
    }
    a.submeshes.push_back(sm);
    return a;
}

SnanAsset MakeNearPlaneStraddlingAsset()
{
    SnanMaterialRecord m;
    m.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    m.baseColor[0] = 1.0f;
    m.baseColor[1] = 1.0f;
    m.baseColor[2] = 1.0f;
    m.baseColor[3] = 1.0f;
    SnanAsset a;
    a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
    a.materials.push_back(m);
    // Placed at world origin with camera at (0, -100, 0) looking +Y, zNear = 10.
    // Vertex 0 is at y = -120 -> clip.w = -20 < 0 (behind camera plane!).
    const std::array<std::array<float, 3>, 3> pos{{
        { -90.0f, -120.0f, -35.0f },
        { 110.0f, 120.0f, -35.0f },
        { -40.0f, 120.0f, 80.0f }
    }};
    const std::array<std::uint32_t, 3> colors{{ 0xFF0000FFu, 0xFF00FF00u, 0xFFFF0000u }};
    const std::array<std::array<float, 2>, 3> uvs{{ { 0.0f, 0.0f }, { 1.0f, 0.0f }, { 0.0f, 1.0f } }};
    for (int i = 0; i < 3; ++i) {
        SnanGpuVertex v{};
        v.pos[0] = pos[i][0];
        v.pos[1] = pos[i][1];
        v.pos[2] = pos[i][2];
        v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
        v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
        v.uvHalf = PackHalf2(uvs[i][0], uvs[i][1]);
        v.colorRgba8 = colors[i];
        a.vertices.push_back(v);
    }
    a.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
    SnanGpuGroup g{};
    g.clusterOffset = 0u;
    g.clusterCount = 1u;
    g.error = 1.0e20f;
    a.groups.push_back(g);
    SnanGpuCluster c{};
    c.parentGroup = 0u;
    c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(3u, 1u);
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u;
    a.clusters.push_back(c);
    FinishAssetBounds(a);
    SnanSubmeshRecord sm{};
    sm.groupCount = 1u;
    sm.clusterCount = 1u;
    sm.levelCount = 1u;
    for (int k = 0; k < 3; ++k) {
        sm.aabbMin[k] = a.aabbMin[k];
        sm.aabbMax[k] = a.aabbMax[k];
    }
    a.submeshes.push_back(sm);
    return a;
}

void PopulateFourBinScene(D3D11NaniteRenderer& r, bool shiftBin0Color = false, bool includeAlphaCard = true)
{
    // Non-overlapping layout from camera (0, -100, 0) looking +Y, fovY = 60 deg, 320x240.
    // Top row (z = +75, y = 220, d = 320): Bin 0 (+alpha cutout), Bin 1, Bin 2, Bin 3.
    SnanMaterialRecord m0;
    m0.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    m0.baseColor[0] = shiftBin0Color ? 0.95f : 0.25f;
    m0.baseColor[1] = shiftBin0Color ? 0.10f : 0.45f;
    m0.baseColor[2] = 0.70f;
    m0.baseColor[3] = 1.0f;
    const auto a0 = r.AddAsset(MakeQuadAsset(32.0f, 32.0f, m0, 0xFFE0D0C0u));
    r.AddInstance(a0, StoreM(XMMatrixTranslation(-150.0f, 220.0f, 75.0f)));

    // Bin 1: Directional snow (snow.y != 0)
    SnanMaterialRecord m1;
    m1.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    m1.baseColor[0] = 0.40f;
    m1.baseColor[1] = 0.42f;
    m1.baseColor[2] = 0.45f;
    m1.baseColor[3] = 1.0f;
    const auto a1 = r.AddAsset(MakeQuadAsset(32.0f, 32.0f, m1, 0xFFFFFFFFu));
    r.AddInstance(a1, StoreM(XMMatrixTranslation(-50.0f, 220.0f, 75.0f)), kInvalidCell, XMFLOAT2{ 512.0f, 256.0f });

    // Bin 2: Emissive (OWN_EMIT + EXTERNAL_GLOW)
    SnanMaterialRecord m2;
    m2.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor | kMaterialFlagOwnEmit;
    m2.emissiveMultiple = 2.0f;
    m2.baseColor[0] = 1.0f;
    m2.baseColor[1] = 0.55f;
    m2.baseColor[2] = 0.15f;
    m2.baseColor[3] = 1.0f;
    const auto a2 = r.AddAsset(MakeQuadAsset(32.0f, 32.0f, m2, 0xFFFFFFFFu));
    r.AddInstance(a2, StoreM(XMMatrixTranslation(50.0f, 220.0f, 75.0f)));

    SnanMaterialRecord m2b;
    m2b.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor | kMaterialFlagExternalGlow;
    m2b.emissiveMultiple = 1.5f;
    m2b.baseColor[0] = 0.30f;
    m2b.baseColor[1] = 0.30f;
    m2b.baseColor[2] = 0.35f;
    m2b.baseColor[3] = 1.0f;
    const std::uint32_t glowSlice = 1u;
    const auto a2b = r.AddAsset(MakeQuadAsset(30.0f, 30.0f, m2b, 0xFFFFFFFFu), {}, {}, {}, { &glowSlice, 1 });
    r.AddInstance(a2b, StoreM(XMMatrixTranslation(50.0f, 220.0f, -75.0f)));

    // Bin 3: Complex (OWN_EMIT + directional snow hits hasEmit && hasSnow, plus a TreeCanopy-eligible asset)
    SnanMaterialRecord m3;
    m3.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor | kMaterialFlagOwnEmit;
    m3.emissiveMultiple = 1.25f;
    m3.baseColor[0] = 0.48f;
    m3.baseColor[1] = 0.36f;
    m3.baseColor[2] = 0.24f;
    m3.baseColor[3] = 1.0f;
    const auto a3 = r.AddAsset(MakeQuadAsset(32.0f, 32.0f, m3, 0xFFFFFFFFu));
    r.AddInstance(a3, StoreM(XMMatrixTranslation(150.0f, 220.0f, 75.0f)), kInvalidCell, XMFLOAT2{ 512.0f, 256.0f });

    // Second Bin 3 instance with real TreeCanopy density > 0 (opaque trunk quad + 3D leaf card behind it).
    {
        SnanMaterialRecord bark;
        bark.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        bark.baseColor[0] = 0.42f;
        bark.baseColor[1] = 0.30f;
        bark.baseColor[2] = 0.18f;
        bark.baseColor[3] = 1.0f;
        SnanMaterialRecord leaf;
        leaf.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        leaf.alphaThreshold = 0.5f;
        leaf.baseColor[0] = 0.2f;
        leaf.baseColor[1] = 0.6f;
        leaf.baseColor[2] = 0.2f;
        leaf.baseColor[3] = 1.0f;
        SnanAsset tree = MakeQuadAsset(28.0f, 28.0f, bark);
        tree.materials.push_back(leaf);
        const std::uint32_t lv = static_cast<std::uint32_t>(tree.vertices.size());
        const std::uint32_t lt = static_cast<std::uint32_t>(tree.packedTriangles.size());
        const std::array<std::array<float, 3>, 3> lp{{ { -12.0f, 4.0f, -12.0f }, { 12.0f, 4.0f, -12.0f }, { 0.0f, 12.0f, 18.0f } }};
        for (int i = 0; i < 3; ++i) {
            SnanGpuVertex v{};
            v.pos[0] = lp[i][0]; v.pos[1] = lp[i][1]; v.pos[2] = lp[i][2];
            v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
            v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
            v.uvHalf = PackHalf2(0.1f, 0.1f);
            v.colorRgba8 = 0xFFFFFFFFu;
            tree.vertices.push_back(v);
        }
        tree.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
        SnanGpuGroup lg{};
        lg.clusterOffset = 1u; lg.clusterCount = 1u; lg.error = 1.0e20f;
        tree.groups.push_back(lg);
        SnanGpuCluster lc{};
        lc.refinedGroup = -1; lc.parentGroup = 1u; lc.vertexOffset = lv; lc.triangleOffset = lt;
        lc.packedCounts = PackClusterCounts(3u, 1u);
        lc.packedMeta = PackClusterMeta(1u, 0u, kClusterFlagDoubleSided | kClusterFlagAlphaTest | kClusterFlagFoliage);
        lc.packedCone = 0x7F000000u;
        tree.clusters.push_back(lc);
        FinishAssetBounds(tree);
        const std::uint32_t treeSlices[2] = { 0u, 1u };
        const auto aTree = r.AddAsset(std::move(tree), { treeSlices, 2 });
        r.AddInstance(aTree, StoreM(XMMatrixTranslation(150.0f, 220.0f, -55.0f)), kInvalidCell, {}, 0u, true);
    }

    // SW micro-triangle cluster (SmallOpaque eligible), bottom-right quadrant cleanly clear of all other meshes.
    SnanMaterialRecord mSw;
    mSw.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    mSw.baseColor[0] = 0.70f;
    mSw.baseColor[1] = 0.30f;
    mSw.baseColor[2] = 0.60f;
    mSw.baseColor[3] = 1.0f;
    const auto aSw = r.AddAsset(MakeMicroGridAsset(16.0f, mSw));
    r.AddInstance(aSw, StoreM(XMMatrixTranslation(320.0f, 620.0f, -180.0f)));

    // Near-plane straddling triangle (vertex 0 has clip.w < 0), bottom-left quadrant.
    {
        auto straddle = MakeNearPlaneStraddlingAsset();
        straddle.vertices[0].pos[0] = -180.0f; straddle.vertices[0].pos[1] = -120.0f; straddle.vertices[0].pos[2] = -90.0f;
        straddle.vertices[1].pos[0] = -40.0f;  straddle.vertices[1].pos[1] = 160.0f;  straddle.vertices[1].pos[2] = -90.0f;
        straddle.vertices[2].pos[0] = -120.0f; straddle.vertices[2].pos[1] = 160.0f;  straddle.vertices[2].pos[2] = -10.0f;
        FinishAssetBounds(straddle);
        const auto aStraddle = r.AddAsset(std::move(straddle));
        r.AddInstance(aStraddle, StoreM(XMMatrixIdentity()));
    }

    if (includeAlphaCard) {
        SnanMaterialRecord mAlpha;
        mAlpha.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        mAlpha.alphaThreshold = 0.5f;
        mAlpha.baseColor[0] = 1.0f;
        mAlpha.baseColor[1] = 1.0f;
        mAlpha.baseColor[2] = 1.0f;
        mAlpha.baseColor[3] = 1.0f;
        const std::uint32_t cutoutSlice = 1u;
        const auto aAlpha = r.AddAsset(MakeQuadAsset(28.0f, 28.0f, mAlpha, 0xFFFFFFFFu), { &cutoutSlice, 1 });
        // Placed in front of Bin 0 opaque quad to test cutout + opaque coexistence.
        r.AddInstance(aAlpha, StoreM(XMMatrixTranslation(-150.0f, 180.0f, 75.0f)));
    }
}

} // namespace

TEST_CASE("Unified VisBuffer defaults OFF across renderer configs and shipped INI", "[stage1][unified-vis][default-off]")
{
    const RendererConfig rcfg{};
    const RenderSettings rs{};
    const ExternalRenderParams ep{};
    CHECK_FALSE(rcfg.unifiedVisBuffer);
    CHECK_FALSE(rs.unifiedVisBuffer);
    CHECK_FALSE(ep.unifiedVisBuffer);

    const fs::path iniPath = fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini";
    std::ifstream in(iniPath);
    REQUIRE(in.is_open());
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(content.find("UnifiedVisBuffer=false") != std::string::npos);
}

TEST_CASE("Unified VisBuffer matches 0.3.1 baseline across standalone, ENB G-buffer, and CS 5-MRT", "[stage1][gpu][unified-vis]")
{
    constexpr UINT w = 320, h = 240;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx, 0u);
    REQUIRE(test::IsSoftware(dev.Get()));

    const auto cutoutAtlas = MakeCutoutAtlas(dev.Get());

    // 1. Standalone parity (HW-only and SW+HW SM5)
    for (bool withSw : { false, true }) {
        CAPTURE(withSw);
        auto runStandalone = [&](bool unified, bool shiftColor, bool includeAlpha) {
            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = w;
            cfg.height = h;
            cfg.unifiedVisBuffer = unified;
            std::string err;
            test::CheckInitialized(r.Initialize(cfg, &err), err);
            const auto localAtlas = MakeCutoutAtlas(r.Device());
            r.SetDiffuseAtlas(localAtlas.Get());
            PopulateFourBinScene(r, shiftColor, includeAlpha);
            REQUIRE(r.CommitScene(&err));

            Camera cam;
            cam.position = { 0.0f, -100.0f, 0.0f };
            cam.forward = { 0.0f, 1.0f, 0.0f };
            cam.zNear = 10.0f;
            cam.zFar = 100000.0f;

            RenderSettings rs;
            rs.reverseZ = true;
            rs.enableHiZ = false;
            rs.softwareRaster = withSw;
            rs.forceSm5Raster = withSw;
            rs.unifiedVisBuffer = unified;
            rs.windowGlowColor = { 1.0f, 0.6f, 0.2f };

            r.RenderFrame(cam, rs);
            const auto stats = r.ReadbackLastFrameStats();
            REQUIRE(stats.valid);
            REQUIRE(stats.OverflowFlags() == 0u);
            REQUIRE(r.UsingUnifiedVisBuffer() == unified);
            if (withSw) {
                CHECK(stats.raw[kStatSoftwareClusters] >= 1u);
            }
            std::vector<std::uint32_t> color;
            std::vector<float> depth;
            REQUIRE(r.ReadbackColorRgba8(color));
            REQUIRE(r.ReadbackDepth(depth));
            const auto visStats = r.ReadbackUnifiedVisStats();
            return std::tuple{ std::move(color), std::move(depth), visStats };
        };

        auto [baseColor, baseDepth, baseVis] = runStandalone(false, false, true);
        auto [uniColor, uniDepth, uniVis] = runStandalone(true, false, true);

        const auto colorMetrics = CompareRgba8(baseColor, uniColor);
        const float depthDiff = MaxAbsDepthDiff(baseDepth, uniDepth);
        INFO("MAE=" << colorMetrics.mae << " maxAbs=" << colorMetrics.maxAbs
             << " within1/255=" << colorMetrics.within1Over255 << " depthDiff=" << depthDiff
             << " nonFinite=" << colorMetrics.nonFiniteCount);
        std::printf("[unified-vis] standalone sw=%d MAE=%.6e maxAbs=%.6e within1/255=%.4f depthDiff=%.6e tiles=%u/%u bins=[%u,%u,%u,%u] px=(sw=%u,hw=%u)\n",
            int(withSw), colorMetrics.mae, colorMetrics.maxAbs, colorMetrics.within1Over255, depthDiff,
            uniVis.nonEmptyTiles, uniVis.totalTiles, uniVis.binTiles[0], uniVis.binTiles[1], uniVis.binTiles[2], uniVis.binTiles[3],
            uniVis.swPixels, uniVis.hwPixels);
        CHECK(colorMetrics.nonFiniteCount == 0u);
        CHECK(colorMetrics.mae < 1e-3);
        CHECK(colorMetrics.within1Over255 >= 0.995);
        if (!withSw) {
            CHECK(depthDiff == 0.0f);
        } else {
            CHECK(depthDiff <= 1e-6f);
            CHECK(uniVis.swPixels > 0u);
        }
        CHECK(uniVis.active);
        CHECK(uniVis.hwPixels > 0u);
        CHECK(uniVis.binTiles[0] > 0u);
        CHECK(uniVis.binTiles[1] > 0u);
        CHECK(uniVis.binTiles[2] > 0u);
        CHECK(uniVis.binTiles[3] > 0u);

        // Negative Control 2: deliberately broken color or missing alpha card must fail parity.
        if (!withSw) {
            auto [badColor, badDepth, badVis] = runStandalone(true, true, true);
            (void)badDepth;
            (void)badVis;
            const auto badMetrics = CompareRgba8(baseColor, badColor);
            std::printf("[unified-vis] neg-ctrl shiftedColor MAE=%.6e maxAbs=%.6e\n", badMetrics.mae, badMetrics.maxAbs);
            CHECK(badMetrics.mae > 2e-3);
            CHECK(badMetrics.maxAbs > 0.1);

            auto [noAlphaColor, noAlphaDepth, noAlphaVis] = runStandalone(true, false, false);
            (void)noAlphaDepth;
            (void)noAlphaVis;
            const auto alphaMetrics = CompareRgba8(baseColor, noAlphaColor);
            std::printf("[unified-vis] neg-ctrl noAlphaCard MAE=%.6e maxAbs=%.6e\n", alphaMetrics.mae, alphaMetrics.maxAbs);
            CHECK(alphaMetrics.mae > 2e-3);
            CHECK(alphaMetrics.maxAbs > 0.1);
        }
    }

    // 2. External ENB G-buffer and Community Shaders 5-MRT parity
    UvTempDir host("snan_unified_vis_host");
    WriteTestHostShaders(host.path / "Common");
    for (bool useNative : { false, true }) {
        CAPTURE(useNative);
        std::array<ColorSurface, 8> targets;
        NativeLightingInputs native;
        for (std::size_t i = 0; i < targets.size(); ++i) {
            targets[i] = MakeColorSurface(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
            native.targets[i] = targets[i].rtv.Get();
        }
        const float shared[37 * 4]{};
        const D3D11_BUFFER_DESC cbd{ sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
        const D3D11_SUBRESOURCE_DATA initData{ shared, 0, 0 };
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&cbd, &initData, &native.constants[5])));
        const auto depth = MakeDepthSurface(dev.Get(), w, h);

        auto runExt = [&](bool unified) {
            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = w;
            cfg.height = h;
            cfg.unifiedVisBuffer = unified;
            std::string err;
            REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, SNAN_SHADER_DIR, &err));
            r.SetDiffuseAtlas(cutoutAtlas.Get());
            PopulateFourBinScene(r);
            REQUIRE(r.CommitScene(&err));
            if (useNative) {
                REQUIRE(r.LoadNativeLighting(fs::path(PROJECT_ROOT) / "src/viewer", host.path, &err));
            }
            const float clear[4]{ 0.0f, 0.0f, 0.0f, 0.0f };
            for (const auto& t : targets) ctx->ClearRenderTargetView(t.rtv.Get(), clear);
            ctx->ClearDepthStencilView(depth.dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);

            ExternalRenderParams p;
            p.rtWidth = w;
            p.rtHeight = h;
            p.viewport = { 0.0f, 0.0f, float(w), float(h), 0.0f, 1.0f };
            const auto view = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
            const auto proj = XMMatrixPerspectiveFovRH(XM_PI / 3.0f, float(w) / float(h), 10.0f, 100000.0f);
            p.cameraWorldPos = p.posAdjust = p.prevPosAdjust = { 0.0f, -100.0f, 0.0f };
            p.view = StoreM(view);
            p.viewProj = p.viewProjUnjittered = p.prevViewProj = p.prevViewProjUnjittered = StoreM(view * proj);
            p.projY = XMVectorGetY(proj.r[1]);
            p.zNear = 10.0f;
            p.zFar = 100000.0f;
            p.mainRTV = targets[0].rtv.Get();
            p.skyrimDSV = depth.dsv.Get();
            p.skyrimDepthSRV = depth.srv.Get();
            p.nativeLighting = useNative ? &native : nullptr;
            p.enableHiZ = false;
            p.enableGrass = false;
            p.softwareRaster = true;
            p.forceSm5Raster = true;
            p.unifiedVisBuffer = unified;
            p.windowGlowColor = { 1.0f, 0.6f, 0.2f };

            REQUIRE(r.RenderIntoExternalTargets(p));
            REQUIRE(r.UsingUnifiedVisBuffer() == unified);
            if (useNative) REQUIRE(r.NativeLightingResolved());
            const auto stats = r.ReadbackLastFrameStats();
            REQUIRE(stats.valid);
            REQUIRE(stats.OverflowFlags() == 0u);
            std::array<std::vector<float>, 8> readbacks;
            const std::size_t count = useNative ? 8u : 1u;
            for (std::size_t i = 0; i < count; ++i) {
                readbacks[i] = ReadbackSurfaceFloat4(dev.Get(), ctx.Get(), targets[i]);
            }
            return readbacks;
        };

        const auto base = runExt(false);
        const auto uni = runExt(true);
        const std::size_t count = useNative ? 8u : 1u;
        for (std::size_t i = 0; i < count; ++i) {
            CAPTURE(i);
            const auto m = CompareFloat4(base[i], uni[i]);
            INFO("MRT[" << i << "] MAE=" << m.mae << " maxAbs=" << m.maxAbs << " within1/255=" << m.within1Over255);
            std::printf("[unified-vis] ext native=%d mrt=%zu MAE=%.6e maxAbs=%.6e within1/255=%.4f nonFinite=%zu\n",
                int(useNative), i, m.mae, m.maxAbs, m.within1Over255, m.nonFiniteCount);
            CHECK(m.nonFiniteCount == 0u);
            CHECK(m.mae < 1e-3);
            CHECK(m.within1Over255 >= 0.995);
        }
    }
}

TEST_CASE("Unified VisBuffer collapses 8x opaque overdraw to 1x shading and skips empty tiles", "[stage1][gpu][unified-vis][overdraw]")
{
    constexpr UINT w = 256, h = 256;
    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.unifiedVisBuffer = true;
    std::string err;
    test::CheckInitialized(r.Initialize(cfg, &err), err);

    SnanMaterialRecord m0;
    m0.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    m0.baseColor[0] = 0.2f;
    m0.baseColor[1] = 0.6f;
    m0.baseColor[2] = 0.9f;
    m0.baseColor[3] = 1.0f;
    const auto a = r.AddAsset(MakeQuadAsset(64.0f, 64.0f, m0));
    for (int layer = 0; layer < 8; ++layer) {
        r.AddInstance(a, StoreM(XMMatrixTranslation(0.0f, float(layer) * 1.5f, 0.0f)));
    }
    REQUIRE(r.CommitScene(&err));

    Camera cam;
    cam.position = { 0.0f, -256.0f, 0.0f };
    cam.forward = { 0.0f, 1.0f, 0.0f };
    cam.fovYRadians = XM_PIDIV2;
    cam.zNear = 10.0f;
    cam.zFar = 10000.0f;

    RenderSettings rs;
    rs.reverseZ = true;
    rs.enableHiZ = false;
    rs.unifiedVisBuffer = true;

    r.RenderFrame(cam, rs);
    REQUIRE(r.UsingUnifiedVisBuffer());
    const auto vis = r.ReadbackUnifiedVisStats();
    REQUIRE(vis.active);
    std::printf("[unified-vis] overdraw 8x->1x opaquePx=%u tiles=%u/%u bins=[%u,%u,%u,%u]\n",
        vis.opaquePixels, vis.nonEmptyTiles, vis.totalTiles, vis.binTiles[0], vis.binTiles[1], vis.binTiles[2], vis.binTiles[3]);
    CHECK(vis.totalTiles == 32u * 32u);
    CHECK(vis.opaquePixels >= 62u * 62u);
    CHECK(vis.opaquePixels <= 66u * 66u);
    CHECK(vis.hwPixels == vis.opaquePixels);
    CHECK(vis.swPixels == 0u);
    CHECK(vis.nonEmptyTiles < 128u);
    CHECK(vis.binTiles[0] == vis.nonEmptyTiles);
    CHECK(vis.binTiles[1] == 0u);
    CHECK(vis.binTiles[2] == 0u);
    CHECK(vis.binTiles[3] == 0u);
}

struct CoveredMetrics
{
    std::size_t coveredPixels = 0;
    double mae = 0.0;
    double maxAbs = 0.0;
    std::size_t nonFiniteCount = 0;
};

CoveredMetrics CompareCoveredRgba8(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b,
                                    const std::vector<float>& da, const std::vector<float>& db)
{
    REQUIRE(a.size() == b.size());
    REQUIRE(da.size() == a.size());
    REQUIRE(db.size() == a.size());
    CoveredMetrics m;
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (da[i] <= 0.0f && db[i] <= 0.0f) continue;
        ++m.coveredPixels;
        for (int c = 0; c < 4; ++c) {
            const float va = float((a[i] >> (c * 8)) & 0xFFu) / 255.0f;
            const float vb = float((b[i] >> (c * 8)) & 0xFFu) / 255.0f;
            if (!std::isfinite(va) || !std::isfinite(vb)) {
                ++m.nonFiniteCount;
                continue;
            }
            const double diff = std::abs(double(va) - double(vb));
            sum += diff;
            m.maxAbs = std::max(m.maxAbs, diff);
        }
    }
    if (m.coveredPixels > 0u) {
        m.mae = sum / static_cast<double>(m.coveredPixels * 4u);
    }
    return m;
}

ComPtr<ID3D11ShaderResourceView> MakeNormalAtlas(ID3D11Device* dev)
{
    // Slice 0: flat (0,0,1). Slice 1: tilted tangent-space normal pattern.
    constexpr UINT w = 8, h = 8, slices = 2;
    std::vector<std::uint32_t> data(w * h * slices, 0xFFFF8080u);
    for (UINT y = 0; y < h; ++y) {
        for (UINT x = 0; x < w; ++x) {
            const float nx = 0.35f * (float(x) / float(w - 1) * 2.0f - 1.0f);
            const float ny = 0.35f * (float(y) / float(h - 1) * 2.0f - 1.0f);
            const float nz = std::sqrt(std::max(0.01f, 1.0f - nx * nx - ny * ny));
            const auto r8 = static_cast<std::uint32_t>(std::clamp((nx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            const auto g8 = static_cast<std::uint32_t>(std::clamp((ny * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            const auto b8 = static_cast<std::uint32_t>(std::clamp((nz * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            data[w * h + y * w + x] = r8 | (g8 << 8) | (b8 << 16) | 0xFF000000u;
        }
    }
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = slices;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init[slices]{
        { data.data(), w * 4u, w * h * 4u },
        { data.data() + w * h, w * 4u, w * h * 4u }
    };
    ComPtr<ID3D11Texture2D> tex;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, init, &tex)));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray.MipLevels = 1;
    sd.Texture2DArray.ArraySize = slices;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), &sd, &srv)));
    return srv;
}

TEST_CASE("Unified VisBuffer matches 0.3.1 under CompactIndexWindows and Phase 2 Hi-Z rescues", "[stage1][gpu][unified-vis][compact]")
{
    constexpr UINT w = 256, h = 256;
    auto runTwoFrames = [&](bool unified) {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        // 32 logical tris across 4 windows = 8 tris per window; scene puts 22 HW tris across windows 0..2 plus 8 SW tris.
        cfg.visibleTriangleCapacity = 32u;
        cfg.compactWorkBuffers = true;
        cfg.compactIndexWindows = 4u;
        cfg.unifiedVisBuffer = unified;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto cutoutAtlas = MakeCutoutAtlas(r.Device());
        r.SetDiffuseAtlas(cutoutAtlas.Get());

        // Bucket 0: single-sided opaque occluder (2 tris) + 5 single-sided opaque quads (10 tris) = 12 tris.
        SnanMaterialRecord ssMat;
        ssMat.flags = kMaterialFlagVertexColor;
        ssMat.baseColor[0] = 0.3f; ssMat.baseColor[1] = 0.35f; ssMat.baseColor[2] = 0.45f;
        const auto occAsset = r.AddAsset(MakeQuadAsset(35.0f, 40.0f, ssMat, 0xFFFFFFFFu, false));
        r.AddInstance(occAsset, StoreM(XMMatrixTranslation(0.0f, 120.0f, 0.0f)));

        SnanMaterialRecord farSsMat;
        farSsMat.flags = kMaterialFlagVertexColor;
        farSsMat.baseColor[0] = 0.9f; farSsMat.baseColor[1] = 0.4f; farSsMat.baseColor[2] = 0.2f;
        const auto farSsAsset = r.AddAsset(MakeQuadAsset(22.0f, 22.0f, farSsMat, 0xFFFFFFFFu, false));
        // Behind occluder in frame 1, disoccluded in frame 2.
        r.AddInstance(farSsAsset, StoreM(XMMatrixTranslation(45.0f, 300.0f, 0.0f)));
        // Visible in frame 1 & 2 across screen to span index windows 0..1.
        for (int i = 0; i < 4; ++i) {
            r.AddInstance(farSsAsset, StoreM(XMMatrixTranslation(-110.0f + float(i) * 28.0f, 290.0f, 65.0f)));
        }

        // Bucket 1: double-sided opaque quads (4 * 2 = 8 tris) crossing into window 2.
        SnanMaterialRecord dsMat;
        dsMat.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        dsMat.baseColor[0] = 0.25f; dsMat.baseColor[1] = 0.75f; dsMat.baseColor[2] = 0.45f;
        const auto dsAsset = r.AddAsset(MakeQuadAsset(20.0f, 20.0f, dsMat, 0xFFFFFFFFu, true));
        for (int i = 0; i < 4; ++i) {
            r.AddInstance(dsAsset, StoreM(XMMatrixTranslation(-90.0f + float(i) * 52.0f, 310.0f, -65.0f)));
        }

        // Bucket 2: alpha-tested cutout card (2 tris) in final window.
        SnanMaterialRecord alphaMat;
        alphaMat.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
        alphaMat.alphaThreshold = 0.5f;
        const std::uint32_t cutoutSlice = 1u;
        const auto alphaAsset = r.AddAsset(MakeQuadAsset(18.0f, 18.0f, alphaMat), { &cutoutSlice, 1 });
        r.AddInstance(alphaAsset, StoreM(XMMatrixTranslation(90.0f, 240.0f, 60.0f)));

        // SW micro-grid (8x8 = 98 tris, SmallOpaque eligible) kept clear of occluder.
        SnanMaterialRecord swMat;
        swMat.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        swMat.baseColor[0] = 0.85f; swMat.baseColor[1] = 0.25f; swMat.baseColor[2] = 0.75f;
        const auto swAsset = r.AddAsset(MakeMicroGridAsset(14.0f, swMat));
        r.AddInstance(swAsset, StoreM(XMMatrixTranslation(280.0f, 900.0f, -340.0f)));

        REQUIRE(r.CommitScene(&err));

        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = true;
        rs.softwareRaster = true;
        rs.forceSm5Raster = true;
        rs.unifiedVisBuffer = unified;

        // Frame 1: occluder hides farSsAsset[0] and seeds Hi-Z.
        Camera cam1;
        cam1.position = { -15.0f, 0.0f, 0.0f };
        cam1.forward = { 0.0f, 1.0f, 0.0f };
        cam1.zNear = 10.0f;
        cam1.zFar = 10000.0f;
        r.RenderFrame(cam1, rs);
        (void)r.ReadbackLastFrameStats();

        // Frame 2: slide right so Phase 2 rescues the disoccluded distant quad.
        Camera cam2 = cam1;
        cam2.position = { 90.0f, 0.0f, 0.0f };
        r.RenderFrame(cam2, rs);
        const auto stats = r.ReadbackLastFrameStats();
        const auto vis = r.ReadbackUnifiedVisStats();
        std::vector<std::uint32_t> color;
        std::vector<float> depth;
        REQUIRE(r.ReadbackColorRgba8(color));
        REQUIRE(r.ReadbackDepth(depth));
        return std::tuple{ std::move(color), std::move(depth), stats, vis };
    };

    auto [baseColor, baseDepth, baseStats, baseVis] = runTwoFrames(false);
    auto [uniColor, uniDepth, uniStats, uniVis] = runTwoFrames(true);
    (void)baseVis;
    REQUIRE(baseStats.valid);
    REQUIRE(uniStats.valid);
    CHECK(uniStats.OverflowFlags() == 0u);
    CHECK(uniStats.VisibleTriangles() - uniStats.raw[kStatSoftwareTriangles] > 16u); // Strictly spans HW windows 0, 1, and 2 (8 tris/window).
    CHECK(uniVis.active);
    CHECK(uniVis.phaseCount == 2u);
    CHECK(uniVis.swPixels > 0u);
    CHECK(uniStats.Phase2RescuedClusters() > 0u);
    CHECK(uniStats.Phase2RescuedClusters() == baseStats.Phase2RescuedClusters());
    const auto m = CompareCoveredRgba8(baseColor, uniColor, baseDepth, uniDepth);
    const float dDiff = MaxAbsDepthDiff(baseDepth, uniDepth);
    std::printf("[unified-vis] compact4+p2+sw phases=%u visTris=%u rescued=%u/%u swPx=%u covPx=%zu covMAE=%.6e covMaxAbs=%.6e depthDiff=%.6e\n",
        uniVis.phaseCount, uniStats.VisibleTriangles(), uniStats.Phase2RescuedClusters(), baseStats.Phase2RescuedClusters(),
        uniVis.swPixels, m.coveredPixels, m.mae, m.maxAbs, dDiff);
    CHECK(m.nonFiniteCount == 0u);
    CHECK(m.mae < 1e-3);
    CHECK(dDiff <= 1e-6f);
}

TEST_CASE("Unified VisBuffer matches 0.3.1 on large-w sub-pixel SW clusters across two frames with CCW alpha tail", "[stage1][gpu][unified-vis][sw-large-w]")
{
    constexpr UINT w = 640, h = 360;
    auto runTwoFrames = [&](bool unified) {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.unifiedVisBuffer = unified;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto cutoutAtlas = MakeCutoutAtlas(r.Device());
        r.SetDiffuseAtlas(cutoutAtlas.Get());

        // 8x8 grid of 64 sub-pixel SW micro-clusters at w ~= 45,000 with varying per-vertex colors.
        SnanMaterialRecord mSw;
        mSw.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        mSw.baseColor[0] = 1.0f; mSw.baseColor[1] = 1.0f; mSw.baseColor[2] = 1.0f;
        SnanAsset swAsset = MakeMicroGridAsset(650.0f, mSw);
        for (std::size_t vi = 0; vi < swAsset.vertices.size(); ++vi) {
            const unsigned gx = static_cast<unsigned>(vi % 8u);
            const unsigned gz = static_cast<unsigned>(vi / 8u);
            const std::uint32_t cr = 40u + gx * 30u;
            const std::uint32_t cg = 40u + gz * 30u;
            const std::uint32_t cb = 220u - gx * 20u;
            swAsset.vertices[vi].colorRgba8 = cr | (cg << 8) | (cb << 16) | 0xFF000000u;
        }
        const auto aSw = r.AddAsset(std::move(swAsset));
        for (int gz = 0; gz < 8; ++gz) {
            for (int gx = 0; gx < 8; ++gx) {
                const float x = (float(gx) - 3.5f) * 1800.0f;
                const float z = (float(gz) - 3.5f) * 1800.0f;
                r.AddInstance(aSw, StoreM(XMMatrixTranslation(x, 45000.0f, z)));
            }
        }

        // Single-sided CCW alpha-tested quad so frame 1 ends on m_rsCullBackCCWAlpha (catches H1).
        SnanMaterialRecord alphaMat;
        alphaMat.flags = kMaterialFlagAlphaTest | kMaterialFlagFoliage;
        alphaMat.alphaThreshold = 0.5f;
        const std::uint32_t cutoutSlice = 1u;
        const auto aAlpha = r.AddAsset(MakeQuadAsset(2800.0f, 2800.0f, alphaMat, 0xFFFFFFFFu, false), { &cutoutSlice, 1 });
        r.AddInstance(aAlpha, StoreM(XMMatrixTranslation(-16000.0f, 45000.0f, 0.0f)));
        REQUIRE(r.CommitScene(&err));

        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f;
        cam.zFar = 100000.0f;

        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = false;
        rs.softwareRaster = true;
        rs.forceSm5Raster = true;
        rs.unifiedVisBuffer = unified;

        // Frame 1 ends with m_rsCullBackCCWAlpha bound; Frame 2 catches any missing RSSetState in MergeSoftwareToUnifiedVis.
        r.RenderFrame(cam, rs);
        (void)r.ReadbackLastFrameStats();
        r.RenderFrame(cam, rs);
        const auto stats = r.ReadbackLastFrameStats();
        const auto vis = r.ReadbackUnifiedVisStats();
        std::vector<std::uint32_t> color;
        std::vector<float> depth;
        REQUIRE(r.ReadbackColorRgba8(color));
        REQUIRE(r.ReadbackDepth(depth));
        return std::tuple{ std::move(color), std::move(depth), stats, vis };
    };

    auto [baseColor, baseDepth, baseStats, baseVis] = runTwoFrames(false);
    auto [uniColor, uniDepth, uniStats, uniVis] = runTwoFrames(true);
    (void)baseVis;
    REQUIRE(baseStats.valid);
    REQUIRE(uniStats.valid);
    REQUIRE(uniVis.active);
    REQUIRE(uniVis.swPixels >= 1000u);
    const auto cm = CompareCoveredRgba8(baseColor, uniColor, baseDepth, uniDepth);
    const float dDiff = MaxAbsDepthDiff(baseDepth, uniDepth);
    std::printf("[unified-vis] sw-large-w(45k) 2f swPx=%u covPx=%zu covMAE=%.6e covMaxAbs=%.6e depthDiff=%.6e\n",
        uniVis.swPixels, cm.coveredPixels, cm.mae, cm.maxAbs, dDiff);
    REQUIRE(cm.coveredPixels > 0u);
    CHECK(cm.nonFiniteCount == 0u);
    CHECK(cm.mae < 5e-4);
    CHECK(cm.maxAbs <= 2.0 / 255.0 + 1e-4);
    CHECK(dDiff <= 1e-6f);
}

TEST_CASE("Unified VisBuffer matches 0.3.1 on non-multiple-of-8 viewports, Resize, ReloadShaders, normal maps, and single-sided opaque", "[stage1][gpu][unified-vis][resize-reload]")
{
    auto setupRenderer = [](bool unified, UINT w, UINT h) {
        auto r = std::make_unique<D3D11NaniteRenderer>();
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.unifiedVisBuffer = unified;
        std::string err;
        test::CheckInitialized(r->Initialize(cfg, &err), err);
        return r;
    };
    auto buildScene = [](D3D11NaniteRenderer& r) {
        SnanMaterialRecord ss;
        ss.flags = kMaterialFlagVertexColor;
        ss.baseColor[0] = 0.65f; ss.baseColor[1] = 0.55f; ss.baseColor[2] = 0.45f;
        ss.specularStrength = 0.5f; ss.glossiness = 16.0f;
        const std::uint32_t normSlice = 1u;
        const auto aSs = r.AddAsset(MakeQuadAsset(40.0f, 40.0f, ss, 0xFFFFFFFFu, false), {}, {}, { &normSlice, 1 });
        r.AddInstance(aSs, StoreM(XMMatrixTranslation(-45.0f, 200.0f, 0.0f)));

        SnanMaterialRecord ds;
        ds.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        ds.baseColor[0] = 0.35f; ds.baseColor[1] = 0.65f; ds.baseColor[2] = 0.55f;
        const auto aDs = r.AddAsset(MakeQuadAsset(40.0f, 40.0f, ds, 0xFFFFFFFFu, true), {}, {}, { &normSlice, 1 });
        r.AddInstance(aDs, StoreM(XMMatrixTranslation(45.0f, 200.0f, 0.0f)));
        std::string err;
        REQUIRE(r.CommitScene(&err));
    };

    auto rBase = setupRenderer(false, 317u, 235u);
    auto rUni = setupRenderer(true, 317u, 235u);
    const auto normBase = MakeNormalAtlas(rBase->Device());
    const auto normUni = MakeNormalAtlas(rUni->Device());
    rBase->SetNormalAtlas(normBase.Get());
    rUni->SetNormalAtlas(normUni.Get());
    buildScene(*rBase);
    buildScene(*rUni);

    Camera cam;
    cam.position = { 0.0f, 0.0f, 0.0f };
    cam.forward = { 0.0f, 1.0f, 0.0f };
    cam.zNear = 10.0f;
    cam.zFar = 5000.0f;
    RenderSettings rs;
    rs.reverseZ = true;
    rs.enableHiZ = false;

    auto verify = [&](const char* label) {
        std::string err;
        rs.unifiedVisBuffer = false;
        rBase->RenderFrame(cam, rs);
        rs.unifiedVisBuffer = true;
        rUni->RenderFrame(cam, rs);
        REQUIRE(rUni->UsingUnifiedVisBuffer());
        std::vector<std::uint32_t> cb, cu;
        std::vector<float> db, du;
        REQUIRE(rBase->ReadbackColorRgba8(cb));
        REQUIRE(rUni->ReadbackColorRgba8(cu));
        REQUIRE(rBase->ReadbackDepth(db));
        REQUIRE(rUni->ReadbackDepth(du));
        const auto cm = CompareCoveredRgba8(cb, cu, db, du);
        const float dDiff = MaxAbsDepthDiff(db, du);
        std::printf("[unified-vis] %s covPx=%zu covMAE=%.6e covMaxAbs=%.6e depthDiff=%.6e\n",
            label, cm.coveredPixels, cm.mae, cm.maxAbs, dDiff);
        REQUIRE(cm.coveredPixels > 1000u);
        CHECK(cm.nonFiniteCount == 0u);
        CHECK(cm.mae < 5e-4);
        CHECK(cm.maxAbs <= 1.0 / 255.0 + 1e-4);
        CHECK(dDiff == 0.0f);
    };

    verify("317x235");
    std::string err;
    REQUIRE(rBase->Resize(253u, 191u, &err));
    REQUIRE(rUni->Resize(253u, 191u, &err));
    verify("253x191-no-reload");
    REQUIRE(rUni->ReloadShaders(&err));
    verify("253x191+reload");
}

TEST_CASE("Unified VisBuffer GPU per-pixel parity on near-plane straddling triangle (clip.w < 0)", "[stage1][gpu][unified-vis][near-plane]")
{
    constexpr UINT w = 320, h = 240;
    auto runOnce = [&](bool unified) {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.unifiedVisBuffer = unified;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto a = r.AddAsset(MakeNearPlaneStraddlingAsset());
        r.AddInstance(a, StoreM(XMMatrixIdentity()));
        REQUIRE(r.CommitScene(&err));
        Camera cam;
        cam.position = { 0.0f, -100.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f;
        cam.zFar = 100000.0f;
        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = false;
        rs.unifiedVisBuffer = unified;
        r.RenderFrame(cam, rs);
        REQUIRE(r.UsingUnifiedVisBuffer() == unified);
        std::vector<std::uint32_t> color;
        std::vector<float> depth;
        REQUIRE(r.ReadbackColorRgba8(color));
        REQUIRE(r.ReadbackDepth(depth));
        return std::pair{ std::move(color), std::move(depth) };
    };

    auto [bc, bd] = runOnce(false);
    auto [uc, ud] = runOnce(true);
    const auto cm = CompareCoveredRgba8(bc, uc, bd, ud);
    const float dDiff = MaxAbsDepthDiff(bd, ud);
    std::printf("[unified-vis] gpu-near-plane(w0=-20) covPx=%zu covMAE=%.6e covMaxAbs=%.6e depthDiff=%.6e\n",
        cm.coveredPixels, cm.mae, cm.maxAbs, dDiff);
    REQUIRE(cm.coveredPixels > 500u);
    CHECK(cm.nonFiniteCount == 0u);
    CHECK(cm.mae < 5e-4);
    CHECK(cm.maxAbs <= 1.0 / 255.0 + 1e-4);
    CHECK(dDiff == 0.0f);
}

TEST_CASE("Negative control: homogeneous barycentrics match ground truth on near-plane straddling triangle while 2D ScreenPoint diverges", "[stage1][unified-vis][negative-control]")
{
    constexpr UINT w = 320, h = 240;
    const auto view = XMMatrixLookToRH(XMVectorSet(0.0f, -100.0f, 0.0f, 1.0f), XMVectorSet(0, 1, 0, 0), XMVectorSet(0, 0, 1, 0));
    const auto proj = XMMatrixPerspectiveFovRH(XM_PI / 3.0f, float(w) / float(h), 10.0f, 100000.0f);
    const auto vp = view * proj;
    // Place vertex 0 strictly on the camera plane (clip.w == 0) to catch division by clip.w in 2D ScreenPoint.
    auto asset = MakeNearPlaneStraddlingAsset();
    asset.vertices[0].pos[1] = -100.0f;
    std::array<XMFLOAT4, 3> clip{};
    for (int i = 0; i < 3; ++i) {
        const auto p = XMVectorSet(asset.vertices[i].pos[0], asset.vertices[i].pos[1], asset.vertices[i].pos[2], 1.0f);
        XMStoreFloat4(&clip[i], XMVector4Transform(p, vp));
    }
    REQUIRE(clip[0].w == 0.0f);
    REQUIRE(clip[1].w > 0.0f);
    REQUIRE(clip[2].w > 0.0f);

    auto cross3 = [](XMFLOAT3 a, XMFLOAT3 b) {
        return XMFLOAT3{ a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
    };
    auto dot3 = [](XMFLOAT3 a, XMFLOAT3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
    auto cross2 = [](XMFLOAT2 a, XMFLOAT2 b) { return a.x * b.y - a.y * b.x; };

    const XMFLOAT3 h0{ clip[0].x, clip[0].y, clip[0].w };
    const XMFLOAT3 h1{ clip[1].x, clip[1].y, clip[1].w };
    const XMFLOAT3 h2{ clip[2].x, clip[2].y, clip[2].w };
    const XMFLOAT3 e0 = cross3(h1, h2), e1 = cross3(h2, h0), e2 = cross3(h0, h1);

    // Broken 2D ScreenPoint formula mirroring NaniteVisResolve.hlsl (clip.xy * rcp(clip.w)).
    std::array<XMFLOAT2, 3> sp{};
    for (int i = 0; i < 3; ++i) {
        const float iw = 1.0f / clip[i].w;
        const float sx = std::round((clip[i].x * iw * 0.5f + 0.5f) * float(w) * 256.0f) * (1.0f / 256.0f);
        const float sy = std::round((0.5f - clip[i].y * iw * 0.5f) * float(h) * 256.0f) * (1.0f / 256.0f);
        sp[i] = { sx, sy };
    }

    const auto invVp = XMMatrixInverse(nullptr, vp);
    const XMVECTOR v0 = XMVectorSet(asset.vertices[0].pos[0], asset.vertices[0].pos[1], asset.vertices[0].pos[2], 1.0f);
    const XMVECTOR v1 = XMVectorSet(asset.vertices[1].pos[0], asset.vertices[1].pos[1], asset.vertices[1].pos[2], 1.0f);
    const XMVECTOR v2 = XMVectorSet(asset.vertices[2].pos[0], asset.vertices[2].pos[1], asset.vertices[2].pos[2], 1.0f);
    const XMVECTOR triE1 = v1 - v0, triE2 = v2 - v0;
    const XMVECTOR camEye = XMVectorSet(0.0f, -100.0f, 0.0f, 1.0f);

    UINT visiblePixels = 0;
    UINT homNonFinite = 0;
    UINT brokenBadPixels = 0;
    double homMaxErr = 0.0;
    for (UINT y = 0; y < h; ++y) {
        for (UINT x = 0; x < w; ++x) {
            const float px = float(x) + 0.5f, py = float(y) + 0.5f;
            const float nx = px * (2.0f / float(w)) - 1.0f;
            const float ny = 1.0f - py * (2.0f / float(h));
            const XMVECTOR farW = XMVector3TransformCoord(XMVectorSet(nx, ny, 0.9f, 1.0f), invVp);
            const XMVECTOR dir = XMVector3Normalize(farW - camEye);
            // Moller-Trumbore exact world-space ground truth.
            const XMVECTOR pvec = XMVector3Cross(dir, triE2);
            const float det = XMVectorGetX(XMVector3Dot(triE1, pvec));
            if (std::abs(det) < 1e-6f) continue;
            const float invDet = 1.0f / det;
            const XMVECTOR tvec = camEye - v0;
            const float u = XMVectorGetX(XMVector3Dot(tvec, pvec)) * invDet;
            const XMVECTOR qvec = XMVector3Cross(tvec, triE1);
            const float v = XMVectorGetX(XMVector3Dot(dir, qvec)) * invDet;
            const float t = XMVectorGetX(XMVector3Dot(triE2, qvec)) * invDet;
            if (t <= 10.0f || u < 0.0f || v < 0.0f || u + v > 1.0f) continue;
            ++visiblePixels;

            // Homogeneous clip-space barycentrics (zero division by clip.w).
            const XMFLOAT3 pNdc{ nx, ny, 1.0f };
            const float hw0 = dot3(e0, pNdc), hw1 = dot3(e1, pNdc), hw2 = dot3(e2, pNdc);
            const float hSum = hw0 + hw1 + hw2;
            const double hu = double(hw1) / double(hSum), hv = double(hw2) / double(hSum);
            if (!std::isfinite(hu) || !std::isfinite(hv)) {
                ++homNonFinite;
            } else {
                homMaxErr = std::max({ homMaxErr, std::abs(hu - u), std::abs(hv - v) });
            }

            // Broken 2D ScreenPoint formula.
            const float bw0 = cross2({ sp[2].x - sp[1].x, sp[2].y - sp[1].y }, { px - sp[1].x, py - sp[1].y }) / clip[0].w;
            const float bw1 = cross2({ sp[0].x - sp[2].x, sp[0].y - sp[2].y }, { px - sp[2].x, py - sp[2].y }) / clip[1].w;
            const float bw2 = cross2({ sp[1].x - sp[0].x, sp[1].y - sp[0].y }, { px - sp[0].x, py - sp[0].y }) / clip[2].w;
            const float bSum = bw0 + bw1 + bw2;
            const double bu = double(bw1) / double(bSum), bv = double(bw2) / double(bSum);
            if (!std::isfinite(bu) || !std::isfinite(bv) || std::max(std::abs(bu - u), std::abs(bv - v)) > 0.05) {
                ++brokenBadPixels;
            }
        }
    }
    std::printf("[unified-vis] neg-ctrl nearPlane w0=%.1f visiblePx=%u homMaxErr=%.3e homNonFinite=%u brokenBadPx=%u/%u\n",
        clip[0].w, visiblePixels, homMaxErr, homNonFinite, brokenBadPixels, visiblePixels);
    REQUIRE(visiblePixels > 100u);
    CHECK(homNonFinite == 0u);
    CHECK(homMaxErr < 1e-4);
    CHECK(brokenBadPixels == visiblePixels);
}

TEST_CASE("Negative control: alpha-tested card in front of opaque blue wall preserves solid green and cutout blue pixels", "[stage1][gpu][unified-vis][alpha]")
{
    constexpr UINT w = 256, h = 256;
    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = w;
    cfg.height = h;
    cfg.unifiedVisBuffer = true;
    std::string err;
    test::CheckInitialized(r.Initialize(cfg, &err), err);
    const auto cutoutAtlas = MakeCutoutAtlas(r.Device());
    r.SetDiffuseAtlas(cutoutAtlas.Get());

    SnanMaterialRecord blueWall;
    blueWall.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    blueWall.baseColor[0] = 0.0f;
    blueWall.baseColor[1] = 0.0f;
    blueWall.baseColor[2] = 1.0f;
    const auto wallAsset = r.AddAsset(MakeQuadAsset(80.0f, 80.0f, blueWall));
    r.AddInstance(wallAsset, StoreM(XMMatrixTranslation(0.0f, 200.0f, 0.0f)));

    SnanMaterialRecord greenCard;
    greenCard.flags = kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage;
    greenCard.alphaThreshold = 0.5f;
    greenCard.baseColor[0] = 0.0f;
    greenCard.baseColor[1] = 1.0f;
    greenCard.baseColor[2] = 0.0f;
    const std::uint32_t cutoutSlice = 1u;
    const auto cardAsset = r.AddAsset(MakeQuadAsset(50.0f, 50.0f, greenCard), { &cutoutSlice, 1 });
    r.AddInstance(cardAsset, StoreM(XMMatrixTranslation(0.0f, 150.0f, 0.0f)));
    REQUIRE(r.CommitScene(&err));

    Camera cam;
    cam.position = { 0.0f, 0.0f, 0.0f };
    cam.forward = { 0.0f, 1.0f, 0.0f };
    cam.zNear = 10.0f;
    cam.zFar = 5000.0f;
    RenderSettings rs;
    rs.reverseZ = true;
    rs.enableHiZ = false;
    rs.unifiedVisBuffer = true;

    r.RenderFrame(cam, rs);
    REQUIRE(r.UsingUnifiedVisBuffer());
    std::vector<std::uint32_t> color;
    REQUIRE(r.ReadbackColorRgba8(color));
    // Sample left (solid green) and right (cutout revealing blue wall) of center row.
    const auto leftPx = color[128u * w + 108u];
    const auto rightPx = color[128u * w + 148u];
    const int lg = int((leftPx >> 8) & 0xFFu), lb = int((leftPx >> 16) & 0xFFu);
    const int rg = int((rightPx >> 8) & 0xFFu), rb = int((rightPx >> 16) & 0xFFu);
    CHECK(lg > lb + 30);
    CHECK(rb > rg + 30);
}

TEST_CASE("Unified VisBuffer clamps center barycentrics on extreme slivers (N2)", "[stage1][gpu][unified-vis][sliver]")
{
    constexpr UINT w = 256, h = 256;
    auto runSliver = [&](bool unified) {
        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w;
        cfg.height = h;
        cfg.unifiedVisBuffer = unified;
        std::string err;
        test::CheckInitialized(r.Initialize(cfg, &err), err);

        // Long thin near-edge-on triangles spanning ~12 px with sub-0.01 px altitude.
        SnanMaterialRecord mat;
        mat.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        mat.baseColor[0] = 1.0f; mat.baseColor[1] = 1.0f; mat.baseColor[2] = 1.0f;
        SnanAsset a;
        a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
        a.materials.push_back(mat);
        // 64 long thin near-edge-on slivers stepped by sub-pixel offsets so several hit pixel centers.
        for (int i = 0; i < 64; ++i) {
            const float zOff = (float(i) - 31.5f) * 0.43f;
            const float alt = 0.002f + float(i % 4) * 0.002f;
            const float tilt = 0.65f + float(i % 3) * 0.12f;
            const std::uint32_t base = static_cast<std::uint32_t>(a.vertices.size());
            const std::array<std::array<float, 3>, 3> pts{{
                { -10.0f, 120.0f, zOff },
                {  10.0f, 120.0f, zOff + tilt },
                {   0.0f, 120.0f, zOff + 0.5f * tilt + alt }
            }};
            const std::array<std::uint32_t, 3> cols{{ 0xFF2020E0u, 0xFF20E020u, 0xFFE02020u }};
            for (int k = 0; k < 3; ++k) {
                SnanGpuVertex v{};
                v.pos[0] = pts[k][0]; v.pos[1] = pts[k][1]; v.pos[2] = pts[k][2];
                v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
                v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
                v.uvHalf = PackHalf2(float(k & 1), float(k >> 1));
                v.colorRgba8 = cols[k];
                a.vertices.push_back(v);
            }
            a.packedTriangles.push_back(base | ((base + 1u) << 8) | ((base + 2u) << 16));
        }
        SnanGpuGroup g{}; g.clusterCount = 1u; g.error = 1.0e20f; a.groups.push_back(g);
        SnanGpuCluster c{}; c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(192u, 64u);
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u;
        a.clusters.push_back(c);
        FinishAssetBounds(a);
        const auto asset = r.AddAsset(std::move(a));
        r.AddInstance(asset, StoreM(XMMatrixIdentity()));
        REQUIRE(r.CommitScene(&err));

        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f;
        cam.zFar = 5000.0f;
        RenderSettings rs;
        rs.reverseZ = true;
        rs.enableHiZ = false;
        rs.unifiedVisBuffer = unified;
        r.RenderFrame(cam, rs);
        std::vector<std::uint32_t> color;
        std::vector<float> depth;
        REQUIRE(r.ReadbackColorRgba8(color));
        REQUIRE(r.ReadbackDepth(depth));
        return std::pair{ std::move(color), std::move(depth) };
    };

    auto [bc, bd] = runSliver(false);
    auto [uc, ud] = runSliver(true);
    const auto cm = CompareCoveredRgba8(bc, uc, bd, ud);
    const float dDiff = MaxAbsDepthDiff(bd, ud);
    std::printf("[unified-vis] sliver(N2) covPx=%zu covMAE=%.6e covMaxAbs=%.6e depthDiff=%.6e\n",
        cm.coveredPixels, cm.mae, cm.maxAbs, dDiff);
    REQUIRE(cm.coveredPixels > 0u);
    CHECK(cm.nonFiniteCount == 0u);
    CHECK(dDiff == 0.0f);
    CHECK(cm.mae < 2e-2);
    CHECK(cm.maxAbs < 0.15);

    // CPU math check (N2 + L1): on an extreme 0.001 px sliver, raw barycentrics go outside [0,1],
    // clamped wCenter stays strictly inside [0,1], and the L1 shift preserves exact forward differences.
    {
        const XMFLOAT2 p0{ 0.0f, 10.0f }, p1{ 12.0f, 10.0f }, p2{ 6.0f, 10.001f };
        const XMFLOAT2 px{ 6.0f, 10.005f };
        auto cross2 = [](XMFLOAT2 u, XMFLOAT2 v) { return u.x * v.y - u.y * v.x; };
        const XMFLOAT3 wRaw{
            cross2({ p2.x - p1.x, p2.y - p1.y }, { px.x - p1.x, px.y - p1.y }),
            cross2({ p0.x - p2.x, p0.y - p2.y }, { px.x - p2.x, px.y - p2.y }),
            cross2({ p1.x - p0.x, p1.y - p0.y }, { px.x - p0.x, px.y - p0.y })
        };
        const float sum = wRaw.x + wRaw.y + wRaw.z;
        const float sgn = sum < 0.0f ? -1.0f : 1.0f;
        const float r0 = (sgn * wRaw.x) / std::abs(sum);
        const float r1 = (sgn * wRaw.y) / std::abs(sum);
        const float r2 = (sgn * wRaw.z) / std::abs(sum);
        REQUIRE(std::min({ r0, r1, r2 }) < -0.1f); // Unclamped goes well outside triangle!

        const float c0 = std::max(0.0f, r0), c1 = std::max(0.0f, r1), c2 = std::max(0.0f, r2);
        const float cSum = c0 + c1 + c2;
        const float uC = c1 / cSum, vC = c2 / cSum;
        CHECK(uC >= 0.0f); CHECK(vC >= 0.0f); CHECK(uC + vC <= 1.0001f);

        // L1 shift check: nx = nxRaw + (vClamped - vRaw) => nx - vClamped == nxRaw - vRaw.
        const XMFLOAT2 uvA{ 0.0f, 0.0f }, uvB{ 1.0f, 0.0f }, uvC{ 0.5f, 1.0f };
        auto interp = [&](float u, float v) {
            return XMFLOAT2{ uvA.x + (uvB.x - uvA.x) * u + (uvC.x - uvA.x) * v,
                             uvA.y + (uvB.y - uvA.y) * u + (uvC.y - uvA.y) * v };
        };
        const XMFLOAT2 uvRaw = interp(r1, r2);
        const XMFLOAT2 uvClamp = interp(uC, vC);
        const XMFLOAT2 uvNxRaw = interp(r1 + 0.05f, r2 - 0.02f);
        const XMFLOAT2 uvNxShifted{ uvNxRaw.x + (uvClamp.x - uvRaw.x), uvNxRaw.y + (uvClamp.y - uvRaw.y) };
        const double rawGradX = uvNxRaw.x - uvRaw.x;
        const double shiftedGradX = uvNxShifted.x - uvClamp.x;
        CHECK(std::abs(shiftedGradX - rawGradX) < 1e-6);
    }
}
