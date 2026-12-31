// Milestone 2 — Pure D3D11.0 SM5.0 demand-streamed material page cache tests.
// Runs strictly on non-debug D3D11 WARP via tests/D3D11TestMain.cpp.

#include "TestDevice.h"
#include "TestHostShaders.inl"
#include "core/DagBuilder.h"
#include "core/Quantization.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/MaterialStreamCache.h"
#include "viewer/PhotoTextures.h"

#include <DirectXMath.h>
#include <DirectXPackedVector.h>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
using namespace DirectX;
using namespace snan;
using namespace snan::viewer;
using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

struct SmTempDir
{
    fs::path path;
    explicit SmTempDir(const char* prefix)
    {
        do {
            path = fs::temp_directory_path() / (std::string(prefix) + "-" + std::to_string(std::random_device{}()));
        } while (!fs::create_directory(path));
    }
    ~SmTempDir()
    {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void WriteU32(std::vector<std::uint8_t>& buf, std::size_t off, std::uint32_t v)
{
    std::memcpy(buf.data() + off, &v, 4u);
}

std::vector<std::uint8_t> MakeDdsHeader(DXGI_FORMAT fmt, UINT w, UINT h, UINT mips, bool useDx10)
{
    std::vector<std::uint8_t> hdr(useDx10 ? 148u : 128u, 0u);
    WriteU32(hdr, 0u, 0x20534444u); // "DDS "
    WriteU32(hdr, 4u, 124u);
    WriteU32(hdr, 8u, 0x00021007u); // CAPS | HEIGHT | WIDTH | PIXELFORMAT | MIPMAPCOUNT
    WriteU32(hdr, 12u, h);
    WriteU32(hdr, 16u, w);
    WriteU32(hdr, 28u, mips);
    WriteU32(hdr, 76u, 32u); // DDPF size
    if (useDx10) {
        WriteU32(hdr, 80u, 0x4u); // DDPF_FOURCC
        WriteU32(hdr, 84u, 0x30315844u); // "DX10"
        WriteU32(hdr, 108u, 0x00401008u); // COMPLEX | MIPMAP | TEXTURE
        WriteU32(hdr, 128u, static_cast<std::uint32_t>(fmt));
        WriteU32(hdr, 132u, 3u); // TEXTURE2D
        WriteU32(hdr, 140u, 1u); // arraySize
    } else if (fmt == DXGI_FORMAT_BC1_UNORM || fmt == DXGI_FORMAT_BC3_UNORM || fmt == DXGI_FORMAT_BC5_SNORM) {
        WriteU32(hdr, 80u, 0x4u);
        const std::uint32_t fourcc = fmt == DXGI_FORMAT_BC1_UNORM ? 0x31545844u :
                                     fmt == DXGI_FORMAT_BC3_UNORM ? 0x35545844u : 0x53354342u;
        WriteU32(hdr, 84u, fourcc);
        WriteU32(hdr, 108u, 0x00401008u);
    } else {
        // RGBA8 UNORM
        WriteU32(hdr, 80u, 0x41u); // RGB | ALPHAPIXELS
        WriteU32(hdr, 88u, 32u);
        WriteU32(hdr, 92u, 0x000000FFu);
        WriteU32(hdr, 96u, 0x0000FF00u);
        WriteU32(hdr, 100u, 0x00FF0000u);
        WriteU32(hdr, 104u, 0xFF000000u);
        WriteU32(hdr, 108u, 0x00401008u);
    }
    return hdr;
}

// High-frequency black/white/accent checkerboard mip chain in RGBA8 UNORM.
// 512x512 top mip down to 1x1 preserves crisp 1-texel stripes; 128x128 downsample averages them out dramatically.
std::vector<std::uint8_t> MakeCheckerRgba8Dds(UINT dim, UINT mips, std::uint32_t colorA, std::uint32_t colorB,
                                              std::vector<std::uint32_t>* outTopMip = nullptr,
                                              std::vector<std::uint32_t>* outMip2 = nullptr,
                                              std::vector<std::vector<std::uint32_t>>* outAllMips = nullptr)
{
    auto dds = MakeDdsHeader(DXGI_FORMAT_R8G8B8A8_UNORM, dim, dim, mips, false);
    std::vector<std::uint32_t> level(dim * dim);
    for (UINT y = 0; y < dim; ++y) {
        for (UINT x = 0; x < dim; ++x) {
            const bool hi = (((x / 2u) + (y / 2u)) & 1u) != 0u;
            level[y * dim + x] = hi ? colorA : colorB;
        }
    }
    if (outTopMip) *outTopMip = level;
    if (outAllMips) outAllMips->clear();
    UINT curW = dim, curH = dim;
    for (UINT m = 0; m < mips; ++m) {
        const std::size_t off = dds.size();
        dds.resize(off + static_cast<std::size_t>(curW) * curH * 4u);
        std::memcpy(dds.data() + off, level.data(), static_cast<std::size_t>(curW) * curH * 4u);
        if (outAllMips) outAllMips->push_back(level);
        if (m == 2u && outMip2) *outMip2 = level;
        if (m + 1u < mips) {
            const UINT nw = std::max(1u, curW / 2u);
            const UINT nh = std::max(1u, curH / 2u);
            std::vector<std::uint32_t> next(nw * nh);
            for (UINT y = 0; y < nh; ++y) {
                for (UINT x = 0; x < nw; ++x) {
                    std::uint32_t r = 0, g = 0, b = 0, a = 0;
                    for (UINT dy = 0; dy < 2u; ++dy) {
                        for (UINT dx = 0; dx < 2u; ++dx) {
                            const UINT sx = std::min(curW - 1u, x * 2u + dx);
                            const UINT sy = std::min(curH - 1u, y * 2u + dy);
                            const std::uint32_t p = level[sy * curW + sx];
                            r += (p & 0xFFu);
                            g += ((p >> 8) & 0xFFu);
                            b += ((p >> 16) & 0xFFu);
                            a += ((p >> 24) & 0xFFu);
                        }
                    }
                    next[y * nw + x] = (r / 4u) | ((g / 4u) << 8) | ((b / 4u) << 16) | ((a / 4u) << 24);
                }
            }
            level = std::move(next);
            curW = nw;
            curH = nh;
        }
    }
    return dds;
}

// Valid BC5_SNORM DDS whose normal tilts sharply across X/Y so sharpness vs flat (0,0,1) .satl is unmistakable.
std::vector<std::uint8_t> MakeTiltedBc5SnormDds(UINT dim, UINT mips, std::int8_t nxBase, std::int8_t nyBase)
{
    auto dds = MakeDdsHeader(DXGI_FORMAT_BC5_SNORM, dim, dim, mips, true);
    UINT cw = dim, ch = dim;
    for (UINT m = 0; m < mips; ++m) {
        const UINT bw = (cw + 3u) / 4u;
        const UINT bh = (ch + 3u) / 4u;
        const std::size_t off = dds.size();
        dds.resize(off + static_cast<std::size_t>(bw) * bh * 16u, 0u);
        for (UINT by = 0; by < bh; ++by) {
            for (UINT bx = 0; bx < bw; ++bx) {
                auto* blk = dds.data() + off + (static_cast<std::size_t>(by) * bw + bx) * 16u;
                // Alternating sign per block adds crisp normal micro-relief.
                const std::int8_t nx = static_cast<std::int8_t>((bx & 1u) ? nxBase : -nxBase);
                const std::int8_t ny = static_cast<std::int8_t>((by & 1u) ? nyBase : -nyBase);
                blk[0] = static_cast<std::uint8_t>(nx);
                blk[1] = static_cast<std::uint8_t>(nx);
                blk[8] = static_cast<std::uint8_t>(ny);
                blk[9] = static_cast<std::uint8_t>(ny);
            }
        }
        cw = std::max(1u, cw / 2u);
        ch = std::max(1u, ch / 2u);
    }
    return dds;
}

// Valid BC3_UNORM constant-color blocks (alpha=255, RGB565 endpoints).
std::vector<std::uint8_t> MakeSolidBc3Dds(UINT dim, UINT mips, std::uint16_t rgb565)
{
    auto dds = MakeDdsHeader(DXGI_FORMAT_BC3_UNORM, dim, dim, mips, false);
    UINT cw = dim, ch = dim;
    for (UINT m = 0; m < mips; ++m) {
        const UINT bw = (cw + 3u) / 4u;
        const UINT bh = (ch + 3u) / 4u;
        const std::size_t off = dds.size();
        dds.resize(off + static_cast<std::size_t>(bw) * bh * 16u, 0u);
        for (std::size_t i = 0; i < static_cast<std::size_t>(bw) * bh; ++i) {
            auto* blk = dds.data() + off + i * 16u;
            blk[0] = 255u; blk[1] = 255u;
            std::memcpy(blk + 8u, &rgb565, 2u);
            std::memcpy(blk + 10u, &rgb565, 2u);
        }
        cw = std::max(1u, cw / 2u);
        ch = std::max(1u, ch / 2u);
    }
    return dds;
}

ComPtr<ID3D11ShaderResourceView> MakeRgba8ArraySrv(ID3D11Device* dev, UINT w, UINT h,
                                                   const std::vector<std::vector<std::uint32_t>>& slices)
{
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = static_cast<UINT>(slices.size());
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<D3D11_SUBRESOURCE_DATA> init(slices.size());
    for (std::size_t i = 0; i < slices.size(); ++i) {
        REQUIRE(slices[i].size() == static_cast<std::size_t>(w) * h);
        init[i] = { slices[i].data(), w * 4u, w * h * 4u };
    }
    ComPtr<ID3D11Texture2D> tex;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, init.data(), &tex)));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray.MipLevels = 1;
    sd.Texture2DArray.ArraySize = td.ArraySize;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), &sd, &srv)));
    return srv;
}

ComPtr<ID3D11ShaderResourceView> MakeRgba8MipChainArraySrv(
    ID3D11Device* dev, UINT w, UINT h, UINT mips,
    const std::vector<std::vector<std::vector<std::uint32_t>>>& sliceMips)
{
    D3D11_TEXTURE2D_DESC td{};
    td.Width = w;
    td.Height = h;
    td.MipLevels = mips;
    td.ArraySize = static_cast<UINT>(sliceMips.size());
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc.Count = 1;
    td.Usage = D3D11_USAGE_IMMUTABLE;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    std::vector<D3D11_SUBRESOURCE_DATA> init(static_cast<std::size_t>(td.ArraySize) * mips);
    for (std::size_t s = 0; s < sliceMips.size(); ++s) {
        REQUIRE(sliceMips[s].size() == mips);
        UINT mw = w, mh = h;
        for (UINT m = 0; m < mips; ++m) {
            REQUIRE(sliceMips[s][m].size() == static_cast<std::size_t>(mw) * mh);
            init[D3D11CalcSubresource(m, static_cast<UINT>(s), mips)] = {
                sliceMips[s][m].data(), mw * 4u, mw * mh * 4u
            };
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }
    }
    ComPtr<ID3D11Texture2D> tex;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&td, init.data(), &tex)));
    D3D11_SHADER_RESOURCE_VIEW_DESC sd{};
    sd.Format = td.Format;
    sd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    sd.Texture2DArray.MipLevels = mips;
    sd.Texture2DArray.ArraySize = td.ArraySize;
    ComPtr<ID3D11ShaderResourceView> srv;
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(tex.Get(), &sd, &srv)));
    return srv;
}

MaterialSourceLoader MakeMemoryLoader(
    std::shared_ptr<const std::unordered_map<std::string, std::vector<std::uint8_t>>> files,
    std::shared_ptr<std::atomic<std::uint64_t>> callCounter = nullptr)
{
    return [files = std::move(files), callCounter = std::move(callCounter)](
               const std::string& path,
               std::span<std::uint8_t> headBuf,
               const std::function<std::pair<std::uint64_t, std::uint64_t>(std::span<const std::uint8_t>, std::uint64_t)>& choose,
               std::vector<std::uint8_t>& outBytes,
               std::uint64_t& outTransferred) -> bool {
        if (callCounter) callCounter->fetch_add(1u, std::memory_order_relaxed);
        const auto it = files->find(path);
        if (it == files->end()) return false;
        const auto& blob = it->second;
        const std::size_t headLen = std::min(headBuf.size(), blob.size());
        if (headLen > 0u) std::memcpy(headBuf.data(), blob.data(), headLen);
        const auto [off, len] = choose(std::span<const std::uint8_t>(headBuf.data(), headLen), blob.size());
        if (len == 0u || off > blob.size() || len > blob.size() - off) return false;
        outBytes.assign(blob.begin() + static_cast<std::ptrdiff_t>(off),
                        blob.begin() + static_cast<std::ptrdiff_t>(off + len));
        outTransferred = len;
        return true;
    };
}

SnanAsset MakeTexturedQuad(float halfW, float halfH, bool doubleSided = true)
{
    SnanMaterialRecord m;
    m.flags = (doubleSided ? kMaterialFlagDoubleSided : kMaterialFlagNone) | kMaterialFlagVertexColor;
    m.baseColor[0] = 1.0f; m.baseColor[1] = 1.0f; m.baseColor[2] = 1.0f; m.baseColor[3] = 1.0f;
    SnanAsset a;
    a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
    a.materials.push_back(m);
    const std::array<std::array<float, 3>, 4> pts{{
        { -halfW, 0.0f, -halfH }, { halfW, 0.0f, -halfH },
        { halfW, 0.0f, halfH }, { -halfW, 0.0f, halfH }
    }};
    const std::array<std::array<float, 2>, 4> uvs{{
        { 0.0f, 1.0f }, { 1.0f, 1.0f }, { 1.0f, 0.0f }, { 0.0f, 0.0f }
    }};
    for (int i = 0; i < 4; ++i) {
        SnanGpuVertex v{};
        v.pos[0] = pts[i][0]; v.pos[1] = pts[i][1]; v.pos[2] = pts[i][2];
        v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
        v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
        v.uvHalf = PackHalf2(uvs[i][0], uvs[i][1]);
        v.colorRgba8 = 0xFFFFFFFFu;
        a.vertices.push_back(v);
    }
    a.packedTriangles.push_back(0u | (1u << 8) | (2u << 16));
    a.packedTriangles.push_back(0u | (2u << 8) | (3u << 16));
    SnanGpuGroup g{}; g.error = 1.0e20f; g.clusterCount = 1u; a.groups.push_back(g);
    SnanGpuCluster c{}; c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(4u, 2u);
    c.packedMeta = PackClusterMeta(0u, 0u, doubleSided ? kClusterFlagDoubleSided : kClusterFlagNone);
    c.packedCone = 0x7F000000u;
    a.clusters.push_back(c);
    for (int k = 0; k < 3; ++k) {
        a.aabbMin[k] = k == 1 ? -1.0f : (k == 0 ? -halfW : -halfH);
        a.aabbMax[k] = k == 1 ? 1.0f : (k == 0 ? halfW : halfH);
    }
    a.boundingSphere[3] = std::sqrt(halfW * halfW + halfH * halfH + 1.0f);
    g.radius = a.boundingSphere[3];
    c.radius = a.boundingSphere[3];
    for (int k = 0; k < 3; ++k) { c.aabbMin[k] = a.aabbMin[k]; c.aabbMax[k] = a.aabbMax[k]; }
    a.groups[0] = g;
    a.clusters[0] = c;
    SnanSubmeshRecord sm{}; sm.groupCount = 1u; sm.clusterCount = 1u; sm.levelCount = 1u;
    for (int k = 0; k < 3; ++k) { sm.aabbMin[k] = a.aabbMin[k]; sm.aabbMax[k] = a.aabbMax[k]; }
    a.submeshes.push_back(sm);
    return a;
}

XMFLOAT4X4 StoreM(XMMATRIX m)
{
    XMFLOAT4X4 out;
    XMStoreFloat4x4(&out, m);
    return out;
}

struct ColorDiff
{
    double mae = 0.0;
    double maxAbs = 0.0;
    std::size_t covered = 0;
    std::size_t nonFinite = 0;
};

ColorDiff DiffCoveredRgba8(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b,
                           const std::vector<float>& da, const std::vector<float>& db)
{
    REQUIRE(a.size() == b.size());
    ColorDiff out;
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (da[i] <= 0.0f && db[i] <= 0.0f) continue;
        ++out.covered;
        for (int c = 0; c < 4; ++c) {
            const float va = float((a[i] >> (c * 8)) & 0xFFu) / 255.0f;
            const float vb = float((b[i] >> (c * 8)) & 0xFFu) / 255.0f;
            if (!std::isfinite(va) || !std::isfinite(vb)) { ++out.nonFinite; continue; }
            const double d = std::abs(double(va) - double(vb));
            sum += d;
            out.maxAbs = std::max(out.maxAbs, d);
        }
    }
    if (out.covered > 0u) out.mae = sum / static_cast<double>(out.covered * 4u);
    return out;
}

struct ExtSurface
{
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11RenderTargetView> rtv;
    ComPtr<ID3D11ShaderResourceView> srv;
};

ExtSurface MakeExtSurface(ID3D11Device* dev, UINT w, UINT h, DXGI_FORMAT fmt)
{
    ExtSurface s;
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w; d.Height = h; d.MipLevels = d.ArraySize = d.SampleDesc.Count = 1;
    d.Format = fmt;
    d.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &s.tex)));
    REQUIRE(SUCCEEDED(dev->CreateRenderTargetView(s.tex.Get(), nullptr, &s.rtv)));
    REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(s.tex.Get(), nullptr, &s.srv)));
    return s;
}

std::vector<float> ReadbackHalf4(ID3D11Device* dev, ID3D11DeviceContext* ctx, const ExtSurface& s, UINT w, UINT h)
{
    D3D11_TEXTURE2D_DESC d{};
    s.tex->GetDesc(&d);
    d.Usage = D3D11_USAGE_STAGING; d.BindFlags = 0; d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> stg;
    REQUIRE(SUCCEEDED(dev->CreateTexture2D(&d, nullptr, &stg)));
    ctx->CopyResource(stg.Get(), s.tex.Get());
    D3D11_MAPPED_SUBRESOURCE m{};
    REQUIRE(SUCCEEDED(ctx->Map(stg.Get(), 0, D3D11_MAP_READ, 0, &m)));
    std::vector<float> out(static_cast<std::size_t>(w) * h * 4u);
    for (UINT y = 0; y < h; ++y) {
        const auto* row = reinterpret_cast<const PackedVector::HALF*>(
            static_cast<const std::uint8_t*>(m.pData) + static_cast<std::size_t>(y) * m.RowPitch);
        for (UINT x = 0; x < w * 4u; ++x)
            out[(static_cast<std::size_t>(y) * w * 4u) + x] = PackedVector::XMConvertHalfToFloat(row[x]);
    }
    ctx->Unmap(stg.Get(), 0);
    return out;
}

} // namespace

TEST_CASE("StreamedMaterials defaults OFF across renderer configs and shipped INI", "[stage1][streamed-mat][default-off]")
{
    const RendererConfig rcfg{};
    const RenderSettings rs{};
    const ExternalRenderParams ep{};
    CHECK_FALSE(rcfg.streamedMaterials);
    CHECK(rcfg.materialStreamPoolMB == 256u);
    CHECK(rcfg.materialStreamBudgetMBPerFrame == 4u);
    CHECK_FALSE(rs.streamedMaterials);
    CHECK_FALSE(ep.streamedMaterials);

    const fs::path iniPath = fs::path(PROJECT_ROOT) / "package/SKSE/Plugins/SkyrimNanite.ini";
    std::ifstream in(iniPath);
    REQUIRE(in.is_open());
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(content.find("StreamedMaterials=false") != std::string::npos);
    CHECK(content.find("MaterialStreamPoolMB=256") != std::string::npos);
    CHECK(content.find("MaterialStreamBudgetMBPerFrame=4") != std::string::npos);
}

TEST_CASE("MaterialStreamCache computes exact compressed BC byte sizes and mip-0 drop savings", "[stage1][streamed-mat][dds-math]")
{
    // Exact block byte accounting (never RGBA inflation!).
    CHECK(ComputeDdsMipBytes(DXGI_FORMAT_BC1_UNORM, 1024u, 1024u) == 524288ull);
    CHECK(ComputeDdsMipBytes(DXGI_FORMAT_BC3_UNORM, 1024u, 1024u) == 1048576ull);
    CHECK(ComputeDdsMipBytes(DXGI_FORMAT_BC5_UNORM, 1024u, 1024u) == 1048576ull);
    CHECK(ComputeDdsMipBytes(DXGI_FORMAT_BC5_SNORM, 1024u, 1024u) == 1048576ull);
    CHECK(ComputeDdsMipBytes(DXGI_FORMAT_BC7_UNORM, 1024u, 1024u) == 1048576ull);
    CHECK(ComputeDdsMipBytes(DXGI_FORMAT_R8G8B8A8_UNORM, 1024u, 1024u) == 4194304ull);
    // Dropping mip 0 reclaims exactly 75% of mip-0 footprint.
    const auto fullBc7 = ComputeDdsMipBytes(DXGI_FORMAT_BC7_UNORM, 1024u, 1024u);
    const auto dropBc7 = ComputeDdsMipBytes(DXGI_FORMAT_BC7_UNORM, 512u, 512u);
    CHECK(dropBc7 * 4ull == fullBc7);
    const auto fullBc1 = ComputeDdsMipBytes(DXGI_FORMAT_BC1_UNORM, 512u, 512u);
    const auto dropBc1 = ComputeDdsMipBytes(DXGI_FORMAT_BC1_UNORM, 256u, 256u);
    CHECK(dropBc1 * 4ull == fullBc1);

    // DX10 BC7_UNORM_SRGB strips to BC7_UNORM; demand=512 drops mip 0 from 1024->512 cleanly.
    const auto bc7SrgbHdr = MakeDdsHeader(DXGI_FORMAT_BC7_UNORM_SRGB, 1024u, 1024u, 11u, true);
    const auto total1024 = 148ull + ComputeDdsMipChainBytes(DXGI_FORMAT_BC7_UNORM, 1024u, 1024u, 11u);
    const auto plan512 = ParseDdsMipPlan(bc7SrgbHdr, total1024, 512u);
    REQUIRE(plan512.valid);
    CHECK(plan512.format == DXGI_FORMAT_BC7_UNORM);
    CHECK(plan512.topWidth == 512u);
    CHECK(plan512.topHeight == 512u);
    CHECK(plan512.topLevels == 10u);
    CHECK(plan512.fileOffset == 148ull + fullBc7);
    CHECK(plan512.payloadBytes == ComputeDdsMipChainBytes(DXGI_FORMAT_BC7_UNORM, 512u, 512u, 10u));
    CHECK_FALSE(plan512.isSnorm);

    // BC5_SNORM sets isSnorm flag.
    const auto bc5Hdr = MakeDdsHeader(DXGI_FORMAT_BC5_SNORM, 512u, 512u, 10u, true);
    const auto bc5Plan = ParseDdsMipPlan(bc5Hdr, 148ull + ComputeDdsMipChainBytes(DXGI_FORMAT_BC5_SNORM, 512u, 512u, 10u), 512u);
    REQUIRE(bc5Plan.valid);
    CHECK(bc5Plan.isSnorm);
    CHECK(bc5Plan.format == DXGI_FORMAT_BC5_SNORM);

    // Negative controls: bad magic, truncated fileSize, zero demand.
    auto badHdr = bc5Hdr; badHdr[0] = 'X';
    CHECK_FALSE(ParseDdsMipPlan(badHdr, total1024, 512u).valid);
    CHECK_FALSE(ParseDdsMipPlan(bc7SrgbHdr, 200ull, 512u).valid);
    CHECK_FALSE(ParseDdsMipPlan(bc7SrgbHdr, total1024, 0u).valid);
}

TEST_CASE("StreamedMaterials breaks 128x128 ceiling with zero-pop-in fallback across legacy, UnifiedVis, ENB, and CS 5-MRT", "[stage1][gpu][streamed-mat][sharpness]")
{
    constexpr UINT w = 256, h = 256;
    std::vector<std::uint32_t> top512, low128;
    std::vector<std::vector<std::uint32_t>> checkerMips;
    auto diffuseDds = MakeCheckerRgba8Dds(512u, 10u, 0xFF10F020u, 0xFFF010E0u, &top512, &low128, &checkerMips);
    auto normalDds = MakeTiltedBc5SnormDds(256u, 9u, 90, 45);
    REQUIRE(top512.size() == 512u * 512u);
    REQUIRE(low128.size() == 128u * 128u);
    REQUIRE(checkerMips.size() == 10u);

    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\crisp_checker.dds", diffuseDds);
    files->emplace("textures\\test\\crisp_checker_n.dds", normalDds);
    auto catalog = std::make_shared<PhotoCatalog>();
    catalog->paths.resize(kPhotoSlots);
    catalog->paths[1u] = "textures\\test\\crisp_checker.dds";
    catalog->paths[pipeline::kMaxAtlasSlices + 1u] = "textures\\test\\crisp_checker_n.dds";

    const std::vector<std::uint32_t> white(128u * 128u, 0xFFFFFFFFu);
    std::vector<std::vector<std::uint32_t>> whiteMips(10u);
    for (UINT m = 0, mw = 512u; m < 10u; ++m, mw = std::max(1u, mw / 2u))
        whiteMips[m].assign(static_cast<std::size_t>(mw) * mw, 0xFFFFFFFFu);
    const std::vector<std::uint32_t> flatNorm(128u * 128u, 0xFFFF8080u);

    for (bool unified : { false, true }) {
        CAPTURE(unified);
        auto makeScene = [&](bool streamEnabled, const std::vector<std::uint32_t>& diffSlice, UINT diffDim,
                             const std::vector<std::uint32_t>& normSlice, UINT normDim,
                             bool mipChainTruth = false) {
            auto r = std::make_unique<D3D11NaniteRenderer>();
            RendererConfig cfg;
            cfg.width = w; cfg.height = h;
            cfg.unifiedVisBuffer = unified;
            cfg.streamedMaterials = streamEnabled;
            cfg.materialStreamPoolMB = 16u;
            cfg.materialStreamBudgetMBPerFrame = 8u;
            std::string err;
            test::CheckInitialized(r->Initialize(cfg, &err), err);
            const auto diffSrv = mipChainTruth
                ? MakeRgba8MipChainArraySrv(r->Device(), 512u, 512u, 10u, { whiteMips, checkerMips })
                : MakeRgba8ArraySrv(r->Device(), diffDim, diffDim, { white, diffSlice });
            const auto normSrv = MakeRgba8ArraySrv(r->Device(), normDim, normDim, { flatNorm, normSlice });
            r->SetDiffuseAtlas(diffSrv.Get());
            r->SetNormalAtlas(normSrv.Get());
            const std::uint32_t dIdx = 1u, nIdx = 1u;
            const auto a = r->AddAsset(MakeTexturedQuad(80.0f, 80.0f), { &dIdx, 1 }, {}, { &nIdx, 1 });
            r->AddInstance(a, StoreM(XMMatrixTranslation(0.0f, 150.0f, 0.0f)));
            REQUIRE(r->CommitScene(&err));
            return std::tuple{ std::move(r), diffSrv, normSrv };
        };

        // Ground truth: matching 10-mip 512x512 chain directly in .satl (flat normal -> isolates diffuse sharpness).
        auto [rTruth, tD, tN] = makeScene(false, top512, 512u, flatNorm, 128u, true);
        // Blurry baseline: 128x128 .satl.
        auto [rBlurry, bD, bN] = makeScene(false, low128, 128u, flatNorm, 128u);
        // Diffuse-only streamed: starts on blurry 128x128 .satl + streams ONLY 512x512 diffuse.
        auto diffOnlyCatalog = std::make_shared<PhotoCatalog>();
        diffOnlyCatalog->paths.resize(kPhotoSlots);
        diffOnlyCatalog->paths[1u] = "textures\\test\\crisp_checker.dds";
        auto [rDiffStream, sdD, sdN] = makeScene(true, low128, 128u, flatNorm, 128u);
        rDiffStream->SetMaterialStreamCatalog(diffOnlyCatalog, MakeMemoryLoader(files));

        Camera cam;
        cam.position = { 0.0f, 0.0f, 0.0f };
        cam.forward = { 0.0f, 1.0f, 0.0f };
        cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs;
        rs.reverseZ = true; rs.enableHiZ = false;
        rs.unifiedVisBuffer = unified;
        rs.streamedMaterials = false;

        rTruth->RenderFrame(cam, rs);
        rBlurry->RenderFrame(cam, rs);
        rs.streamedMaterials = true;
        // Frame 0 (cold start): zero-pop-in fallback must match blurry .satl exactly before async read arrives!
        rDiffStream->RenderFrame(cam, rs);
        REQUIRE(rDiffStream->UsingStreamedMaterials());
        std::vector<std::uint32_t> truthC, blurryC, coldC, warmDiffC;
        std::vector<float> truthD, blurryD, coldD, warmDiffD;
        REQUIRE(rTruth->ReadbackColorRgba8(truthC)); REQUIRE(rTruth->ReadbackDepth(truthD));
        REQUIRE(rBlurry->ReadbackColorRgba8(blurryC)); REQUIRE(rBlurry->ReadbackDepth(blurryD));
        REQUIRE(rDiffStream->ReadbackColorRgba8(coldC)); REQUIRE(rDiffStream->ReadbackDepth(coldD));

        const auto coldVsBlurry = DiffCoveredRgba8(blurryC, coldC, blurryD, coldD);
        CHECK(coldVsBlurry.nonFinite == 0u);
        CHECK(coldVsBlurry.mae == 0.0);

        // Flush async demand readback + upload, then re-render settled diffuse-only frame.
        rDiffStream->FlushMaterialStreamingSync(8u);
        rDiffStream->RenderFrame(cam, rs);
        rDiffStream->FlushMaterialStreamingSync(8u);
        rDiffStream->RenderFrame(cam, rs);
        REQUIRE(rDiffStream->ReadbackColorRgba8(warmDiffC)); REQUIRE(rDiffStream->ReadbackDepth(warmDiffD));

        const auto stD = rDiffStream->MaterialStreamingStats();
        std::string invErr;
        const bool invOk = rDiffStream->ValidateMaterialStreamingInvariants(&invErr);
        INFO("invariant=" << invErr << " resident=" << stD.residentKeys << " bankBytes=" << stD.bankAllocatedBytes);
        CHECK(invOk);
        CHECK(stD.residentDiffuseKeys == 1u);
        CHECK(stD.residentNormalKeys == 0u);
        CHECK(stD.bankAllocatedBytes <= stD.poolBudgetBytes);
        CHECK(rDiffStream->MeasureVideoMemory().diffuse >= stD.bankAllocatedBytes);

        const auto blurryVsTruth = DiffCoveredRgba8(truthC, blurryC, truthD, blurryD);
        const auto warmVsTruth = DiffCoveredRgba8(truthC, warmDiffC, truthD, warmDiffD);
        const auto warmVsBlurry = DiffCoveredRgba8(blurryC, warmDiffC, blurryD, warmDiffD);
        auto edgeEnergy = [&](const std::vector<std::uint32_t>& img, const std::vector<float>& dep) {
            double sum = 0.0;
            std::size_t n = 0;
            for (UINT y = 1; y < h; ++y) {
                for (UINT x = 1; x < w; ++x) {
                    const std::size_t i = static_cast<std::size_t>(y) * w + x;
                    if (dep[i] <= 0.0f || dep[i - 1u] <= 0.0f) continue;
                    for (int c = 0; c < 3; ++c) {
                        sum += std::abs(double((img[i] >> (c * 8)) & 0xFFu) - double((img[i - 1u] >> (c * 8)) & 0xFFu)) / 255.0;
                    }
                    ++n;
                }
            }
            return n ? sum / double(n * 3u) : 0.0;
        };
        const double eTruth = edgeEnergy(truthC, truthD);
        const double eBlurry = edgeEnergy(blurryC, blurryD);
        const double eWarm = edgeEnergy(warmDiffC, warmDiffD);
        std::printf("[streamed-mat] diffuse-only unified=%d resident=%u(d=%u,n=%u) banks=%u bankMB=%.2f edge(blur=%.4f,stream=%.4f,truth=%.4f) blurryVsTruthMAE=%.4f warmVsTruthMAE=%.4f warmVsBlurryMAE=%.4f\n",
            int(unified), stD.residentKeys, stD.residentDiffuseKeys, stD.residentNormalKeys, stD.activeBanks,
            double(stD.bankAllocatedBytes) / 1048576.0, eBlurry, eWarm, eTruth, blurryVsTruth.mae, warmVsTruth.mae, warmVsBlurry.mae);
        CHECK(blurryVsTruth.mae > 0.03);  // Negative control: blurry 128x128 clearly loses crisp detail.
        CHECK(warmVsBlurry.mae > 0.03);   // Streamed high-res clearly departs from blurry .satl.
        CHECK(warmVsTruth.mae < 0.01);    // Isolated 10-mip diffuse matches 10-mip 512x512 ground truth directly!
        CHECK(eWarm > 0.08);              // Quantitatively sharp high-frequency detail after mip filtering.
        CHECK(eWarm > eBlurry * 10.0);

        // Separate BC5_SNORM normal-decode verification (flat white diffuse + tilted BC5_SNORM normal map).
        auto normOnlyCatalog = std::make_shared<PhotoCatalog>();
        normOnlyCatalog->paths.resize(kPhotoSlots);
        normOnlyCatalog->paths[pipeline::kMaxAtlasSlices + 1u] = "textures\\test\\crisp_checker_n.dds";
        auto [rNormStream, snD, snN] = makeScene(true, white, 128u, flatNorm, 128u);
        rNormStream->SetMaterialStreamCatalog(normOnlyCatalog, MakeMemoryLoader(files));
        rNormStream->RenderFrame(cam, rs);
        std::vector<std::uint32_t> normColdC, normWarmC;
        std::vector<float> normColdD, normWarmD;
        REQUIRE(rNormStream->ReadbackColorRgba8(normColdC)); REQUIRE(rNormStream->ReadbackDepth(normColdD));
        rNormStream->FlushMaterialStreamingSync(8u);
        rNormStream->RenderFrame(cam, rs);
        rNormStream->FlushMaterialStreamingSync(8u);
        rNormStream->RenderFrame(cam, rs);
        REQUIRE(rNormStream->ReadbackColorRgba8(normWarmC)); REQUIRE(rNormStream->ReadbackDepth(normWarmD));
        const auto stN = rNormStream->MaterialStreamingStats();
        const auto normDiff = DiffCoveredRgba8(normColdC, normWarmC, normColdD, normWarmD);
        std::printf("[streamed-mat] bc5-snorm unified=%d resident=%u(d=%u,n=%u) normalVsFlatMAE=%.4f maxAbs=%.4f\n",
            int(unified), stN.residentKeys, stN.residentDiffuseKeys, stN.residentNormalKeys, normDiff.mae, normDiff.maxAbs);
        CHECK(stN.residentDiffuseKeys == 0u);
        CHECK(stN.residentNormalKeys == 1u);
        CHECK(normDiff.nonFinite == 0u);
        CHECK(normDiff.mae > 0.04);       // Confirms BC5_SNORM normal (0x8000u) actually decoded & perturbed lighting!
    }

    // External ENB G-buffer and Community Shaders 5-MRT compatibility smoke + sharpness parity.
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx, 0u);
    REQUIRE(test::IsSoftware(dev.Get()));
    SmTempDir host("snan_stream_mat_host");
    WriteTestHostShaders(host.path / "Common");
    const auto extDiff = MakeRgba8ArraySrv(dev.Get(), 128u, 128u, { white, low128 });
    const auto extNorm = MakeRgba8ArraySrv(dev.Get(), 128u, 128u, { flatNorm, flatNorm });

    for (bool useNative : { false, true }) {
        CAPTURE(useNative);
        std::array<ExtSurface, 8> targets;
        NativeLightingInputs native{};
        for (std::size_t i = 0; i < targets.size(); ++i) {
            targets[i] = MakeExtSurface(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
            native.targets[i] = targets[i].rtv.Get();
        }
        const float shared[37 * 4]{};
        const D3D11_BUFFER_DESC cbd{ sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
        const D3D11_SUBRESOURCE_DATA initData{ shared, 0, 0 };
        REQUIRE(SUCCEEDED(dev->CreateBuffer(&cbd, &initData, &native.constants[5])));
        ComPtr<ID3D11Texture2D> dTex;
        D3D11_TEXTURE2D_DESC dd{}; dd.Width = w; dd.Height = h; dd.MipLevels = dd.ArraySize = dd.SampleDesc.Count = 1;
        dd.Format = DXGI_FORMAT_R32_TYPELESS; dd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
        REQUIRE(SUCCEEDED(dev->CreateTexture2D(&dd, nullptr, &dTex)));
        D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{}; dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
        ComPtr<ID3D11DepthStencilView> dsv;
        REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(dTex.Get(), &dsvd, &dsv)));
        D3D11_SHADER_RESOURCE_VIEW_DESC dsrvd{}; dsrvd.Format = DXGI_FORMAT_R32_FLOAT; dsrvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; dsrvd.Texture2D.MipLevels = 1;
        ComPtr<ID3D11ShaderResourceView> dsrv;
        REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(dTex.Get(), &dsrvd, &dsrv)));

        D3D11NaniteRenderer r;
        RendererConfig cfg;
        cfg.width = w; cfg.height = h;
        cfg.unifiedVisBuffer = true;
        cfg.streamedMaterials = true;
        cfg.materialStreamPoolMB = 16u;
        cfg.materialStreamBudgetMBPerFrame = 8u;
        std::string err;
        REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, SNAN_SHADER_DIR, &err));
        r.SetDiffuseAtlas(extDiff.Get());
        r.SetNormalAtlas(extNorm.Get());
        const std::uint32_t dIdx = 1u, nIdx = 1u;
        const auto a = r.AddAsset(MakeTexturedQuad(80.0f, 80.0f), { &dIdx, 1 }, {}, { &nIdx, 1 });
        r.AddInstance(a, StoreM(XMMatrixTranslation(0.0f, 150.0f, 0.0f)));
        REQUIRE(r.CommitScene(&err));
        r.SetMaterialStreamCatalog(catalog, MakeMemoryLoader(files));
        if (useNative) REQUIRE(r.LoadNativeLighting(fs::path(PROJECT_ROOT) / "src/viewer", host.path, &err));

        const float clear[4]{ 0.0f, 0.0f, 0.0f, 0.0f };
        auto submit = [&]() {
            for (auto& t : targets) ctx->ClearRenderTargetView(t.rtv.Get(), clear);
            ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
            ExternalRenderParams ep;
            ep.mainRTV = targets[0].rtv.Get();
            ep.skyrimDSV = dsv.Get();
            ep.skyrimDepthSRV = dsrv.Get();
            ep.rtWidth = w; ep.rtHeight = h;
            ep.viewport = { 0.0f, 0.0f, float(w), float(h), 0.0f, 1.0f };
            ep.zNear = 10.0f; ep.zFar = 5000.0f;
            ep.cameraWorldPos = ep.posAdjust = ep.prevPosAdjust = { 0.0f, 0.0f, 0.0f };
            const XMMATRIX v = XMMatrixLookToRH(XMVectorZero(), XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f), XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f));
            const XMMATRIX p = XMMatrixPerspectiveFovRH(1.0471976f, 1.0f, 10.0f, 5000.0f);
            ep.view = StoreM(v);
            ep.viewProj = ep.viewProjUnjittered = ep.prevViewProj = ep.prevViewProjUnjittered = StoreM(XMMatrixMultiply(v, p));
            ep.projY = XMVectorGetY(p.r[1]);
            ep.sunDir = { 0.45f, -0.35f, 0.82f };
            ep.sunColor = { 1.0f, 1.0f, 1.0f };
            ep.enableHiZ = false;
            ep.enableGrass = false;
            ep.unifiedVisBuffer = true;
            ep.streamedMaterials = true;
            ep.nativeLighting = useNative ? &native : nullptr;
            REQUIRE(r.RenderIntoExternalTargets(ep));
        };
        submit();
        const auto coldPx = ReadbackHalf4(dev.Get(), ctx.Get(), targets[0], w, h);
        r.FlushMaterialStreamingSync(8u);
        submit();
        r.FlushMaterialStreamingSync(8u);
        submit();
        const auto st = r.MaterialStreamingStats();
        CHECK(st.residentDiffuseKeys >= 1u);
        CHECK(r.ValidateMaterialStreamingInvariants());
        const auto px = ReadbackHalf4(dev.Get(), ctx.Get(), targets[0], w, h);
        std::size_t nonFinite = 0;
        double diffSum = 0.0;
        std::size_t diffCount = 0;
        for (std::size_t i = 0; i < px.size(); ++i) {
            if (!std::isfinite(px[i]) || !std::isfinite(coldPx[i])) ++nonFinite;
            else if (px[i] != 0.0f || coldPx[i] != 0.0f) { diffSum += std::abs(double(px[i]) - double(coldPx[i])); ++diffCount; }
        }
        const double warmVsColdMAE = diffCount ? diffSum / double(diffCount) : 0.0;
        CHECK(nonFinite == 0u);
        CHECK(warmVsColdMAE > 0.03);
        std::printf("[streamed-mat] ext native=%d resident=%u nonFinite=%zu warmVsColdMAE=%.4f\n",
            int(useNative), st.residentKeys, nonFinite, warmVsColdMAE);
    }
}

TEST_CASE("MaterialStreamCache enforces strict 2 MiB VRAM cap with BC3 eviction, mip-0 demotion, and invariants", "[stage1][gpu][streamed-mat][budget]")
{
    constexpr UINT w = 256, h = 256;
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    auto catalog = std::make_shared<PhotoCatalog>();
    catalog->paths.resize(kPhotoSlots);
    std::vector<std::vector<std::uint32_t>> satlSlices;
    satlSlices.emplace_back(16u * 16u, 0xFFFFFFFFu);

    // 16 distinct 1024x1024 BC3 DDS files (~1.33 MiB each at full res) inside a strict 2 MiB pool!
    // Quads sit close so requestedDim forces 512-1024 mips, overflowing 2 MiB and driving real eviction + mip-0 demotion.
    for (UINT i = 1; i <= 16u; ++i) {
        const auto p = "textures\\test\\budget_" + std::to_string(i) + ".dds";
        catalog->paths[i] = p;
        files->emplace(p, MakeSolidBc3Dds(1024u, 11u, static_cast<std::uint16_t>(0x0841u * i)));
        satlSlices.emplace_back(16u * 16u, 0xFF404040u | (i * 12u));
    }

    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = w; cfg.height = h;
    cfg.unifiedVisBuffer = false;
    cfg.streamedMaterials = true;
    cfg.materialStreamPoolMB = 2u;
    cfg.materialStreamBudgetMBPerFrame = 2u;
    std::string err;
    test::CheckInitialized(r.Initialize(cfg, &err), err);
    const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 16u, 16u, satlSlices);
    r.SetDiffuseAtlas(diffSrv.Get());

    for (UINT i = 1; i <= 16u; ++i) {
        const std::uint32_t dIdx = i;
        const auto a = r.AddAsset(MakeTexturedQuad(42.0f, 42.0f), { &dIdx, 1 });
        // Group A (1..8) in front (+Y), Group B (9..16) behind (-Y) to churn working set.
        const UINT local = (i - 1u) % 8u;
        const float x = (float(local % 4u) - 1.5f) * 32.0f;
        const float z = (local < 4u ? -24.0f : 24.0f);
        const float y = i <= 8u ? 72.0f : -72.0f;
        r.AddInstance(a, StoreM(XMMatrixTranslation(x, y, z)));
    }
    REQUIRE(r.CommitScene(&err));
    r.SetMaterialStreamCatalog(catalog, MakeMemoryLoader(files));

    Camera camA; camA.position = { 0.0f, 0.0f, 0.0f }; camA.forward = { 0.0f, 1.0f, 0.0f }; camA.zNear = 10.0f; camA.zFar = 5000.0f;
    Camera camB = camA; camB.forward = { 0.0f, -1.0f, 0.0f };
    RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.streamedMaterials = true;

    for (int f = 0; f < 6; ++f) {
        r.RenderFrame(camA, rs);
        r.FlushMaterialStreamingSync(4u);
        const auto st = r.MaterialStreamingStats();
        CHECK(st.bankAllocatedBytes <= st.poolBudgetBytes);
        std::string invErr;
        const bool invOk = r.ValidateMaterialStreamingInvariants(&invErr);
        INFO("frame=" << f << " " << invErr);
        CHECK(invOk);
    }
    for (int f = 0; f < 16; ++f) {
        r.RenderFrame(camB, rs);
        r.FlushMaterialStreamingSync(4u);
        const auto st = r.MaterialStreamingStats();
        CHECK(st.bankAllocatedBytes <= st.poolBudgetBytes);
        std::string invErr;
        const bool invOk = r.ValidateMaterialStreamingInvariants(&invErr);
        INFO("frameB=" << f << " " << invErr);
        CHECK(invOk);
    }

    const auto st = r.MaterialStreamingStats();
    std::printf("[streamed-mat] budget2MB streamed=%llu evicted=%llu demotedMip0=%llu banksRel=%llu bankBytes=%llu/%llu\n",
        static_cast<unsigned long long>(st.streamedInTotal),
        static_cast<unsigned long long>(st.evictedTotal),
        static_cast<unsigned long long>(st.demotedMip0Total),
        static_cast<unsigned long long>(st.banksReleasedTotal),
        static_cast<unsigned long long>(st.bankAllocatedBytes),
        static_cast<unsigned long long>(st.poolBudgetBytes));
    CHECK(st.streamedInTotal >= 4u);
    CHECK((st.evictedTotal + st.demotedMip0Total) >= 1u);
    CHECK(st.demotedMip0Total >= 1u);
    CHECK(st.bankAllocatedBytes <= st.poolBudgetBytes);
}

TEST_CASE("MaterialStreamCache falls back cleanly on corrupt/missing DDS with bounded backoff", "[stage1][gpu][streamed-mat][neg-ctrl]")
{
    constexpr UINT w = 128, h = 128;
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\corrupt.dds", std::vector<std::uint8_t>(200u, 0xABu));
    auto calls = std::make_shared<std::atomic<std::uint64_t>>(0u);

    auto catalog = std::make_shared<PhotoCatalog>();
    catalog->paths.resize(kPhotoSlots);
    catalog->paths[1u] = "textures\\test\\corrupt.dds";

    const std::vector<std::uint32_t> fallback(16u * 16u, 0xFF3399CCu);
    auto setup = [&](bool stream) {
        auto r = std::make_unique<D3D11NaniteRenderer>();
        RendererConfig cfg;
        cfg.width = w; cfg.height = h;
        cfg.streamedMaterials = stream;
        cfg.materialStreamPoolMB = 8u;
        std::string err;
        test::CheckInitialized(r->Initialize(cfg, &err), err);
        const auto diffSrv = MakeRgba8ArraySrv(r->Device(), 16u, 16u, { fallback, fallback });
        r->SetDiffuseAtlas(diffSrv.Get());
        const std::uint32_t dIdx = 1u;
        const auto a = r->AddAsset(MakeTexturedQuad(60.0f, 60.0f), { &dIdx, 1 });
        r->AddInstance(a, StoreM(XMMatrixTranslation(0.0f, 150.0f, 0.0f)));
        REQUIRE(r->CommitScene(&err));
        if (stream) r->SetMaterialStreamCatalog(catalog, MakeMemoryLoader(files, calls));
        return std::pair{ std::move(r), diffSrv };
    };

    auto [rBase, bSrv] = setup(false);
    auto [rStream, sSrv] = setup(true);
    Camera cam; cam.position = { 0.0f, 0.0f, 0.0f }; cam.forward = { 0.0f, 1.0f, 0.0f }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
    RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false;
    rs.streamedMaterials = false;
    rBase->RenderFrame(cam, rs);
    rs.streamedMaterials = true;
    for (int f = 0; f < 10; ++f) {
        rStream->RenderFrame(cam, rs);
        rStream->FlushMaterialStreamingSync(2u);
    }
    std::vector<std::uint32_t> cb, cs;
    std::vector<float> db, ds;
    REQUIRE(rBase->ReadbackColorRgba8(cb)); REQUIRE(rBase->ReadbackDepth(db));
    REQUIRE(rStream->ReadbackColorRgba8(cs)); REQUIRE(rStream->ReadbackDepth(ds));
    const auto diff = DiffCoveredRgba8(cb, cs, db, ds);
    const auto st = rStream->MaterialStreamingStats();
    std::printf("[streamed-mat] neg-ctrl corruptDDS MAE=%.6e calls=%llu errors=%llu denied=%u resident=%u\n",
        diff.mae, static_cast<unsigned long long>(calls->load()),
        static_cast<unsigned long long>(st.readErrorsTotal), st.deniedKeys, st.residentKeys);
    CHECK(diff.nonFinite == 0u);
    CHECK(diff.mae == 0.0);
    CHECK(st.residentKeys == 0u);
    CHECK(st.deniedKeys == 1u);
    CHECK(calls->load() == 1u); // Permanent format rejection stops retry spam immediately.
    CHECK(rStream->ValidateMaterialStreamingInvariants());
}

TEST_CASE("Streaming accepts 128px diffuse and normal mips over a 64px second bank", "[stage1][gpu][streamed-mat][h1-floor]")
{
    D3D11NaniteRenderer r;
    RendererConfig cfg;
    cfg.width = cfg.height = 256;
    cfg.streamedMaterials = true;
    cfg.materialStreamPoolMB = 8;
    std::string err;
    test::CheckInitialized(r.Initialize(cfg, &err), err);
    const auto full = MakeRgba8ArraySrv(r.Device(), 128, 128, { std::vector<std::uint32_t>(128 * 128, 0xFFFF8080u) });
    const auto half = MakeRgba8ArraySrv(r.Device(), 64, 64, { std::vector<std::uint32_t>(64 * 64, 0xFFFF8080u) });
    r.SetDiffuseAtlas(full.Get(), half.Get());
    r.SetNormalAtlas(full.Get(), half.Get());
    constexpr std::uint32_t slice = pipeline::kAtlasBankSize;
    const auto asset = r.AddAsset(MakeTexturedQuad(80.f, 80.f), { &slice, 1 }, {}, { &slice, 1 });
    r.AddInstance(asset, StoreM(XMMatrixTranslation(0.f, 150.f, 0.f)));
    REQUIRE(r.CommitScene(&err));

    auto cat = std::make_shared<PhotoCatalog>();
    cat->paths.resize(kPhotoSlots);
    cat->paths[slice] = "textures\\test\\opaque.dds";
    cat->paths[pipeline::kMaxAtlasSlices + slice] = "textures\\test\\opaque_n.dds";
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace(cat->paths[slice], MakeSolidBc3Dds(128, 8, 0xF800u));
    files->emplace(cat->paths[pipeline::kMaxAtlasSlices + slice], MakeTiltedBc5SnormDds(128, 8, 90, 45));
    r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));
    Camera cam;
    cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.f; cam.zFar = 5000.f;
    RenderSettings rs;
    rs.reverseZ = true; rs.enableHiZ = false; rs.streamedMaterials = true;
    for (int i = 0; i < 3; ++i) {
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(8u);
    }
    const auto stats = r.MaterialStreamingStats();
    CHECK(stats.residentDiffuseKeys == 1u);
    CHECK(stats.residentNormalKeys == 1u);
}

TEST_CASE("MaterialStreamCache enforces .satl resolution floor (H1) and never demotes to or below fallback", "[stage1][gpu][streamed-mat][h1-floor]")
{
    constexpr UINT w = 256, h = 256;
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\same128.dds", MakeSolidBc3Dds(128u, 8u, 0xF800u));
    files->emplace("textures\\test\\up256_a.dds", MakeSolidBc3Dds(256u, 9u, 0x07E0u));
    files->emplace("textures\\test\\up256_b.dds", MakeSolidBc3Dds(256u, 9u, 0x001Fu));
    const std::vector<std::uint32_t> satl128(128u * 128u, 0xFF808080u);

    // Sub-test 1: 128x128 DDS with 128x128 .satl must NEVER stream or override.
    {
        auto cat = std::make_shared<PhotoCatalog>();
        cat->paths.resize(kPhotoSlots);
        cat->paths[1u] = "textures\\test\\same128.dds";
        D3D11NaniteRenderer r;
        RendererConfig cfg; cfg.width = w; cfg.height = h; cfg.streamedMaterials = true; cfg.materialStreamPoolMB = 8u;
        std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 128u, 128u, { satl128, satl128 });
        r.SetDiffuseAtlas(diffSrv.Get());
        const std::uint32_t dIdx = 1u;
        const auto a = r.AddAsset(MakeTexturedQuad(80.0f, 80.0f), { &dIdx, 1 });
        r.AddInstance(a, StoreM(XMMatrixTranslation(0.0f, 150.0f, 0.0f)));
        REQUIRE(r.CommitScene(&err));
        r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));
        Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.streamedMaterials = true;
        r.RenderFrame(cam, rs); r.FlushMaterialStreamingSync(4u); r.RenderFrame(cam, rs);
        const auto st = r.MaterialStreamingStats();
        std::printf("[streamed-mat] h1-same128 resident=%u streamed=%llu\n", st.residentKeys, (unsigned long long)st.streamedInTotal);
        CHECK(st.residentKeys == 0u);
        CHECK(st.streamedInTotal == 0u);
    }

    // Sub-test 2: 256x256 DDS over 128x128 .satl may stream, but pressure must evict to .satl (never demote to 128x128).
    {
        auto cat = std::make_shared<PhotoCatalog>();
        cat->paths.resize(kPhotoSlots);
        std::vector<std::vector<std::uint32_t>> slices;
        slices.push_back(satl128);
        for (UINT i = 1u; i <= 16u; ++i) {
            const auto p = "textures\\test\\up256_" + std::to_string(i) + ".dds";
            cat->paths[i] = p;
            files->emplace(p, MakeSolidBc3Dds(256u, 9u, static_cast<std::uint16_t>(0x07E0u ^ (i * 0x0841u))));
            slices.push_back(satl128);
        }
        D3D11NaniteRenderer r;
        RendererConfig cfg; cfg.width = w; cfg.height = h; cfg.streamedMaterials = true;
        cfg.materialStreamPoolMB = 1u; cfg.materialStreamBudgetMBPerFrame = 1u;
        std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 128u, 128u, slices);
        r.SetDiffuseAtlas(diffSrv.Get());
        for (UINT i = 1u; i <= 16u; ++i) {
            const std::uint32_t dIdx = i;
            const UINT local = (i - 1u) % 8u;
            const float x = (float(local % 4u) - 1.5f) * 32.0f;
            const float z = (local < 4u ? -24.0f : 24.0f);
            const float y = i <= 8u ? 72.0f : -72.0f;
            r.AddInstance(r.AddAsset(MakeTexturedQuad(42.0f, 42.0f), { &dIdx, 1 }), StoreM(XMMatrixTranslation(x, y, z)));
        }
        REQUIRE(r.CommitScene(&err));
        r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));
        Camera camA; camA.position = { 0, 0, 0 }; camA.forward = { 0, 1, 0 }; camA.zNear = 10.0f; camA.zFar = 5000.0f;
        Camera camB = camA; camB.forward = { 0, -1, 0 };
        RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.streamedMaterials = true;
        for (int f = 0; f < 4; ++f) { r.RenderFrame(camA, rs); r.FlushMaterialStreamingSync(4u); }
        for (int f = 0; f < 8; ++f) { r.RenderFrame(camB, rs); r.FlushMaterialStreamingSync(4u); }
        const auto st = r.MaterialStreamingStats();
        std::printf("[streamed-mat] h1-256floor streamed=%llu evicted=%llu demotedMip0=%llu\n",
            (unsigned long long)st.streamedInTotal, (unsigned long long)st.evictedTotal, (unsigned long long)st.demotedMip0Total);
        CHECK(st.streamedInTotal >= 1u);
        CHECK(st.evictedTotal >= 1u);
        CHECK(st.demotedMip0Total == 0u);
        CHECK(r.ValidateMaterialStreamingInvariants());
    }
}

TEST_CASE("StreamedMaterials [earlydepthstencil] prevents occluded opaque pixels from requesting demand (H2)", "[stage1][gpu][streamed-mat][h2-earlyz]")
{
    constexpr UINT w = 256, h = 256;
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\front.dds", MakeSolidBc3Dds(256u, 9u, 0xF800u));
    files->emplace("textures\\test\\back.dds", MakeSolidBc3Dds(256u, 9u, 0x001Fu));
    auto cat = std::make_shared<PhotoCatalog>();
    cat->paths.resize(kPhotoSlots);
    cat->paths[1u] = "textures\\test\\front.dds";
    cat->paths[2u] = "textures\\test\\back.dds";
    // 16x16 .satl so the ~19 px SW front wall (demand ~23 px > 16) deterministically populates D32 first
    // 8x8 .satl so BOTH front SW wall (demand ~24 > 8) and back HW quad (demand ~13 > 8) clear the H1 floor.
    const std::vector<std::uint32_t> satl8(8u * 8u, 0xFF808080u);

    auto makeMicroWall = [](float halfExtent) {
        SnanMaterialRecord mat;
        mat.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
        mat.baseColor[0] = 1.0f; mat.baseColor[1] = 1.0f; mat.baseColor[2] = 1.0f;
        SnanAsset a;
        a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
        a.materials.push_back(mat);
        constexpr int N = 7; // 64 verts <= 255, 98 tris (SmallOpaque allows up to 392 px^2).
        for (int z = 0; z <= N; ++z) {
            for (int x = 0; x <= N; ++x) {
                SnanGpuVertex v{};
                v.pos[0] = (float(x) / N - 0.5f) * 2.0f * halfExtent;
                v.pos[1] = 0.0f;
                v.pos[2] = (float(z) / N - 0.5f) * 2.0f * halfExtent;
                v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
                v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
                v.uvHalf = PackHalf2(float(x) / N, float(z) / N);
                v.colorRgba8 = 0xFFFFFFFFu;
                a.vertices.push_back(v);
            }
        }
        for (int z = 0; z < N; ++z) {
            for (int x = 0; x < N; ++x) {
                const std::uint32_t i0 = z * (N + 1) + x, i1 = i0 + 1u, i2 = i0 + (N + 1), i3 = i2 + 1u;
                a.packedTriangles.push_back(i0 | (i1 << 8) | (i3 << 16));
                a.packedTriangles.push_back(i0 | (i3 << 8) | (i2 << 16));
            }
        }
        const float r = halfExtent * 1.5f;
        SnanGpuGroup g{}; g.error = 1.0e20f; g.clusterCount = 1u; g.radius = r; a.groups.push_back(g);
        SnanGpuCluster c{}; c.refinedGroup = -1;
        c.packedCounts = PackClusterCounts(static_cast<std::uint16_t>(a.vertices.size()),
                                           static_cast<std::uint16_t>(a.packedTriangles.size()));
        c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
        c.packedCone = 0x7F000000u; c.radius = r;
        c.aabbMin[0] = -halfExtent; c.aabbMin[1] = -1.0f; c.aabbMin[2] = -halfExtent;
        c.aabbMax[0] = halfExtent; c.aabbMax[1] = 1.0f; c.aabbMax[2] = halfExtent;
        a.clusters.push_back(c);
        for (int k = 0; k < 3; ++k) { a.aabbMin[k] = c.aabbMin[k]; a.aabbMax[k] = c.aabbMax[k]; }
        a.boundingSphere[3] = r;
        SnanSubmeshRecord sm{}; sm.groupCount = 1u; sm.clusterCount = 1u; sm.levelCount = 1u;
        for (int k = 0; k < 3; ++k) { sm.aabbMin[k] = c.aabbMin[k]; sm.aabbMax[k] = c.aabbMax[k]; }
        a.submeshes.push_back(sm);
        return a;
    };

    auto runCase = [&](bool includeFront) {
        D3D11NaniteRenderer r;
        RendererConfig cfg; cfg.width = w; cfg.height = h;
        cfg.unifiedVisBuffer = false;
        cfg.visibilityOnly = true; // Pin ResolveSoftware -> DrawWindow ordering deterministically.
        cfg.streamedMaterials = true;
        cfg.materialStreamPoolMB = 16u;
        std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
        const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 8u, 8u, { satl8, satl8, satl8 });
        r.SetDiffuseAtlas(diffSrv.Get());
        const std::uint32_t dFront = 1u, dBack = 2u;
        if (includeFront) {
            r.AddInstance(r.AddAsset(makeMicroWall(8.0f), { &dFront, 1 }), StoreM(XMMatrixTranslation(0.0f, 190.0f, 0.0f)));
        }
        r.AddInstance(r.AddAsset(MakeTexturedQuad(5.0f, 5.0f), { &dBack, 1 }), StoreM(XMMatrixTranslation(0.0f, 230.0f, 0.0f)));
        REQUIRE(r.CommitScene(&err));
        r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));

        Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
        RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.softwareRaster = true; rs.forceSm5Raster = true; rs.streamedMaterials = true;
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(8u);
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(8u);
        return r.MaterialStreamingStats();
    };

    // Unoccluded control: prove the back quad genuinely requests & streams when front wall is absent.
    const auto stCtrl = runCase(false);
    // Occluded case: SW front wall writes D32 first; HW back quad must NOT request demand under [earlydepthstencil].
    const auto stOcc = runCase(true);
    std::printf("[streamed-mat] h2-earlyz ctrl(noFront)=%u/%llu occ(withFront)=%u/%llu\n",
        stCtrl.residentDiffuseKeys, (unsigned long long)stCtrl.streamedInTotal,
        stOcc.residentDiffuseKeys, (unsigned long long)stOcc.streamedInTotal);
    CHECK(stCtrl.residentDiffuseKeys == 1u);
    CHECK(stCtrl.streamedInTotal == 1u);
    CHECK(stOcc.residentDiffuseKeys == 1u);
    CHECK(stOcc.streamedInTotal == 1u);
}

TEST_CASE("MaterialStreamCache bank sizing fills 256 MiB and 512 MiB pools across BC formats (H3)", "[stage1][streamed-mat][h3-banks]")
{
    const std::array<std::pair<DXGI_FORMAT, UINT>, 6> cases{{
        { DXGI_FORMAT_BC1_UNORM, 1024u },
        { DXGI_FORMAT_BC3_UNORM, 512u },
        { DXGI_FORMAT_BC5_SNORM, 1024u },
        { DXGI_FORMAT_BC7_UNORM, 1024u },
        { DXGI_FORMAT_BC7_UNORM, 2048u },
        { DXGI_FORMAT_BC3_UNORM, 256u },
    }};
    for (std::uint64_t poolMB : { 256ull, 512ull }) {
        const std::uint64_t poolBytes = poolMB << 20;
        for (const auto& [fmt, dim] : cases) {
            UINT levels = 1u;
            for (UINT d = dim; d > 1u; d >>= 1u) ++levels;
            const std::uint64_t sliceBytes = ComputeDdsMipChainBytes(fmt, dim, dim, levels);
            const std::uint32_t cap = ComputeMaterialBankSliceCapacity(sliceBytes, poolBytes, poolBytes, false, 0u);
            REQUIRE(cap >= 1u);
            const std::uint64_t maxPoolCapacity = static_cast<std::uint64_t>(kStreamMatBanks) * cap * sliceBytes;
            std::printf("[streamed-mat] h3 pool=%lluMiB fmt=%d dim=%u slice=%.2fMiB cap=%u max32=%.1fMiB\n",
                (unsigned long long)poolMB, int(fmt), dim, double(sliceBytes) / 1048576.0, cap, double(maxPoolCapacity) / 1048576.0);
            CHECK(maxPoolCapacity >= poolBytes);
        }
    }
}

TEST_CASE("StreamedMaterials streams and samples through legacy software raster resolve (M5)", "[stage1][gpu][streamed-mat][m5-legacy-sw]")
{
    constexpr UINT w = 256, h = 256;
    // 16x16 gray .satl so the ~19 px SW micro-grid (demand ~24 > 16) actually streams green sw_hi.dds.
    std::vector<std::uint32_t> low16(16u * 16u, 0xFF808080u);
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\sw_hi.dds", MakeSolidBc3Dds(256u, 9u, 0x07E0u));
    auto cat = std::make_shared<PhotoCatalog>();
    cat->paths.resize(kPhotoSlots);
    cat->paths[1u] = "textures\\test\\sw_hi.dds";

    // Build a dense tiny-triangle grid so SW raster actually owns pixels in the legacy resolve path.
    SnanMaterialRecord mat;
    mat.flags = kMaterialFlagDoubleSided | kMaterialFlagVertexColor;
    mat.baseColor[0] = 1.0f; mat.baseColor[1] = 1.0f; mat.baseColor[2] = 1.0f;
    SnanAsset a;
    a.flags = kAssetFlagHasTangents | kAssetFlagHasVertexColors;
    a.materials.push_back(mat);
    constexpr int N = 7; // 8x8 = 64 verts <= 255, 7x7x2 = 98 tris.
    for (int z = 0; z <= N; ++z) {
        for (int x = 0; x <= N; ++x) {
            SnanGpuVertex v{};
            v.pos[0] = (float(x) / N - 0.5f) * 32.0f;
            v.pos[1] = 0.0f;
            v.pos[2] = (float(z) / N - 0.5f) * 32.0f;
            v.octNormal = EncodeOctahedralSnorm16(0.0f, -1.0f, 0.0f);
            v.octTangent = EncodeOctahedralSnorm16(1.0f, 0.0f, 0.0f);
            v.uvHalf = PackHalf2(float(x) / N, float(z) / N);
            v.colorRgba8 = 0xFFFFFFFFu;
            a.vertices.push_back(v);
        }
    }
    for (int z = 0; z < N; ++z) {
        for (int x = 0; x < N; ++x) {
            const std::uint32_t i0 = z * (N + 1) + x, i1 = i0 + 1u, i2 = i0 + (N + 1), i3 = i2 + 1u;
            a.packedTriangles.push_back(i0 | (i1 << 8) | (i3 << 16));
            a.packedTriangles.push_back(i0 | (i3 << 8) | (i2 << 16));
        }
    }
    SnanGpuGroup g{}; g.error = 1.0e20f; g.clusterCount = 1u; g.radius = 25.0f; a.groups.push_back(g);
    SnanGpuCluster c{}; c.refinedGroup = -1;
    c.packedCounts = PackClusterCounts(static_cast<std::uint16_t>(a.vertices.size()),
                                       static_cast<std::uint16_t>(a.packedTriangles.size()));
    c.packedMeta = PackClusterMeta(0u, 0u, kClusterFlagDoubleSided);
    c.packedCone = 0x7F000000u; c.radius = 25.0f;
    c.aabbMin[0] = -16.0f; c.aabbMin[1] = -1.0f; c.aabbMin[2] = -16.0f;
    c.aabbMax[0] = 16.0f; c.aabbMax[1] = 1.0f; c.aabbMax[2] = 16.0f;
    a.clusters.push_back(c);
    for (int k = 0; k < 3; ++k) { a.aabbMin[k] = c.aabbMin[k]; a.aabbMax[k] = c.aabbMax[k]; }
    a.boundingSphere[3] = 25.0f;
    SnanSubmeshRecord sm{}; sm.groupCount = 1u; sm.clusterCount = 1u; sm.levelCount = 1u;
    for (int k = 0; k < 3; ++k) { sm.aabbMin[k] = c.aabbMin[k]; sm.aabbMax[k] = c.aabbMax[k]; }
    a.submeshes.push_back(sm);

    D3D11NaniteRenderer r;
    RendererConfig cfg; cfg.width = w; cfg.height = h;
    cfg.unifiedVisBuffer = false;
    cfg.visibilityOnly = true;
    cfg.streamedMaterials = true;
    cfg.materialStreamPoolMB = 8u;
    std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
    const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 16u, 16u, { low16, low16 });
    r.SetDiffuseAtlas(diffSrv.Get());
    const std::uint32_t dIdx = 1u;
    r.AddInstance(r.AddAsset(std::move(a), { &dIdx, 1 }), StoreM(XMMatrixTranslation(0.0f, 380.0f, 0.0f)));
    REQUIRE(r.CommitScene(&err));
    r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));

    Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
    RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.softwareRaster = true; rs.forceSm5Raster = true; rs.streamedMaterials = true;
    r.RenderFrame(cam, rs);
    REQUIRE(r.UsingStreamedMaterials());
    std::vector<std::uint32_t> coldC, warmC; std::vector<float> coldD, warmD;
    REQUIRE(r.ReadbackColorRgba8(coldC)); REQUIRE(r.ReadbackDepth(coldD));
    r.FlushMaterialStreamingSync(8u);
    r.RenderFrame(cam, rs);
    r.FlushMaterialStreamingSync(8u);
    r.RenderFrame(cam, rs);
    REQUIRE(r.ReadbackColorRgba8(warmC)); REQUIRE(r.ReadbackDepth(warmD));
    const auto st = r.MaterialStreamingStats();
    const auto diff = DiffCoveredRgba8(coldC, warmC, coldD, warmD);
    CHECK(diff.covered > 50u);
    CHECK(diff.nonFinite == 0u);
    CHECK(st.residentDiffuseKeys == 1u);
    CHECK(diff.mae > 0.05);
    CHECK(r.ValidateMaterialStreamingInvariants());
    std::printf("[streamed-mat] m5-legacy-sw covPx=%zu resident=%u warmVsColdMAE=%.4f\n",
        diff.covered, st.residentDiffuseKeys, diff.mae);
}

TEST_CASE("MaterialStreamCache protects visible textures across late readbacks (M1)", "[stage1][gpu][streamed-mat][m1-late-readback]")
{
    constexpr UINT w = 512, h = 512;
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\m1_a.dds", MakeSolidBc3Dds(1024u, 11u, 0xF800u));
    files->emplace("textures\\test\\m1_b.dds", MakeSolidBc3Dds(1024u, 11u, 0x001Fu));
    auto cat = std::make_shared<PhotoCatalog>();
    cat->paths.resize(kPhotoSlots);
    cat->paths[1u] = "textures\\test\\m1_a.dds";
    cat->paths[2u] = "textures\\test\\m1_b.dds";
    const std::vector<std::uint32_t> satl128(128u * 128u, 0xFF808080u);

    D3D11NaniteRenderer r;
    RendererConfig cfg; cfg.width = w; cfg.height = h;
    cfg.unifiedVisBuffer = false;
    cfg.streamedMaterials = true;
    cfg.materialStreamPoolMB = 2u;
    cfg.materialStreamBudgetMBPerFrame = 2u;
    std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
    const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 128u, 128u, { satl128, satl128, satl128 });
    r.SetDiffuseAtlas(diffSrv.Get());
    const std::uint32_t d1 = 1u, d2 = 2u;
    // At 512x512, y=38, halfW=19.5 -> calibrated M6 demand > 512 px, forcing 1024x1024 (~1.33 MiB each > 2 MiB pool together).
    r.AddInstance(r.AddAsset(MakeTexturedQuad(19.5f, 19.5f), { &d1, 1 }), StoreM(XMMatrixTranslation(-20.0f, 38.0f, 0.0f)));
    r.AddInstance(r.AddAsset(MakeTexturedQuad(19.5f, 19.5f), { &d2, 1 }), StoreM(XMMatrixTranslation(20.0f, 38.0f, 0.0f)));
    REQUIRE(r.CommitScene(&err));
    r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));

    Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
    RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.streamedMaterials = true;
    // Render once so both m1_a and m1_b register demand in the same feedback snapshot, then flush without
    // issuing another EndFrame. m1_a uploads first; when m1_b arrives on the next BeginFrame iteration
    // (no new feedback), M1 must protect visible m1_a from eviction/demotion.
    r.RenderFrame(cam, rs);
    r.FlushMaterialStreamingSync(8u);
    const auto st = r.MaterialStreamingStats();
    std::printf("[streamed-mat] m1-late-readback resident=%u streamed=%llu evicted=%llu demotedMip0=%llu\n",
        st.residentKeys, (unsigned long long)st.streamedInTotal, (unsigned long long)st.evictedTotal, (unsigned long long)st.demotedMip0Total);
    CHECK(st.residentDiffuseKeys == 1u);
    CHECK(st.evictedTotal == 0u);
    CHECK(st.demotedMip0Total == 0u);
    CHECK(r.ValidateMaterialStreamingInvariants());
}

TEST_CASE("MaterialStreamCache rejects unmipped DDS to prevent shimmering (M-2)", "[stage1][gpu][streamed-mat][m2-unmipped]")
{
    constexpr UINT w = 256, h = 256;
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\unmipped512.dds", MakeSolidBc3Dds(512u, 1u, 0xF800u));
    auto cat = std::make_shared<PhotoCatalog>();
    cat->paths.resize(kPhotoSlots);
    cat->paths[1u] = "textures\\test\\unmipped512.dds";
    const std::vector<std::uint32_t> satl128(128u * 128u, 0xFF808080u);

    D3D11NaniteRenderer r;
    RendererConfig cfg; cfg.width = w; cfg.height = h; cfg.streamedMaterials = true; cfg.materialStreamPoolMB = 8u;
    std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
    const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 128u, 128u, { satl128, satl128 });
    r.SetDiffuseAtlas(diffSrv.Get());
    const std::uint32_t dIdx = 1u;
    r.AddInstance(r.AddAsset(MakeTexturedQuad(80.0f, 80.0f), { &dIdx, 1 }), StoreM(XMMatrixTranslation(0.0f, 150.0f, 0.0f)));
    REQUIRE(r.CommitScene(&err));
    r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));

    Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
    RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.streamedMaterials = true;
    r.RenderFrame(cam, rs);
    r.FlushMaterialStreamingSync(4u);
    r.RenderFrame(cam, rs);
    const auto st = r.MaterialStreamingStats();
    std::printf("[streamed-mat] m2-unmipped resident=%u denied=%u\n", st.residentKeys, st.deniedKeys);
    CHECK(st.residentKeys == 0u);
    CHECK(st.deniedKeys >= 1u);
    CHECK(r.ValidateMaterialStreamingInvariants());
}

TEST_CASE("MaterialStreamCache throttles budget-denied re-reads on a saturated pool (M-3)", "[stage1][gpu][streamed-mat][m3-reread-throttle]")
{
    constexpr UINT w = 512, h = 512;
    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\m3_a.dds", MakeSolidBc3Dds(1024u, 11u, 0xF800u));
    files->emplace("textures\\test\\m3_b.dds", MakeSolidBc3Dds(1024u, 11u, 0x07E0u));
    files->emplace("textures\\test\\m3_c.dds", MakeSolidBc3Dds(1024u, 11u, 0x001Fu));
    auto cat = std::make_shared<PhotoCatalog>();
    cat->paths.resize(kPhotoSlots);
    cat->paths[1u] = "textures\\test\\m3_a.dds";
    cat->paths[2u] = "textures\\test\\m3_b.dds";
    cat->paths[3u] = "textures\\test\\m3_c.dds";
    const std::vector<std::uint32_t> satl128(128u * 128u, 0xFF808080u);

    D3D11NaniteRenderer r;
    RendererConfig cfg; cfg.width = w; cfg.height = h;
    cfg.unifiedVisBuffer = false;
    cfg.streamedMaterials = true;
    cfg.materialStreamPoolMB = 2u;
    cfg.materialStreamBudgetMBPerFrame = 2u;
    std::string err; test::CheckInitialized(r.Initialize(cfg, &err), err);
    const auto diffSrv = MakeRgba8ArraySrv(r.Device(), 128u, 128u, { satl128, satl128, satl128, satl128 });
    r.SetDiffuseAtlas(diffSrv.Get());
    const std::uint32_t d1 = 1u, d2 = 2u, d3 = 3u;
    // m3_a sits forward (+Y); m3_b and m3_c sit forward on the right so all 3 compete in a 2 MiB pool (1.33 MiB each).
    r.AddInstance(r.AddAsset(MakeTexturedQuad(19.5f, 19.5f), { &d1, 1 }), StoreM(XMMatrixTranslation(-20.0f, 38.0f, 0.0f)));
    r.AddInstance(r.AddAsset(MakeTexturedQuad(19.5f, 19.5f), { &d2, 1 }), StoreM(XMMatrixTranslation(20.0f, 38.0f, 0.0f)));
    r.AddInstance(r.AddAsset(MakeTexturedQuad(19.5f, 19.5f), { &d3, 1 }), StoreM(XMMatrixTranslation(0.0f, 38.0f, 20.0f)));
    REQUIRE(r.CommitScene(&err));
    r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));

    Camera cam; cam.position = { 0, 0, 0 }; cam.forward = { 0, 1, 0 }; cam.zNear = 10.0f; cam.zFar = 5000.0f;
    RenderSettings rs; rs.reverseZ = true; rs.enableHiZ = false; rs.streamedMaterials = true;
    // Warm up and saturate the 2 MiB pool (1 resident, 2 denied).
    for (int f = 0; f < 4; ++f) {
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(8u);
    }
    const auto stBefore = r.MaterialStreamingStats();
    REQUIRE(stBefore.residentDiffuseKeys == 1u);
    REQUIRE(stBefore.deniedKeys >= 1u);

    // 60 steady frames while saturated: M-3 must prevent wasted re-reads!
    for (int f = 0; f < 60; ++f) {
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(4u);
    }
    const auto stSteady = r.MaterialStreamingStats();
    std::printf("[streamed-mat] m3-throttle beforeBytes=%llu steadyBytes=%llu resident=%u denied=%u\n",
        (unsigned long long)stBefore.readBytesTotal, (unsigned long long)stSteady.readBytesTotal,
        stSteady.residentDiffuseKeys, stSteady.deniedKeys);
    CHECK(stSteady.readBytesTotal == stBefore.readBytesTotal);
    CHECK(r.ValidateMaterialStreamingInvariants());

    // NEW-1 receding-camera check: slow retreat inside the same mip band (512, 1024] must NOT defeat M-3 throttling.
    for (int f = 1; f <= 10; ++f) {
        cam.position.y = -0.2f * float(f);
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(4u);
    }
    const auto stRecede = r.MaterialStreamingStats();
    std::printf("[streamed-mat] m3-recede-same-band beforeBytes=%llu recedeBytes=%llu resident=%u\n",
        (unsigned long long)stBefore.readBytesTotal, (unsigned long long)stRecede.readBytesTotal,
        stRecede.residentDiffuseKeys);
    CHECK(stRecede.readBytesTotal == stBefore.readBytesTotal);
    CHECK(r.ValidateMaterialStreamingInvariants());

    // MEDIUM-1 wake check: back away so demand drops from 1024 -> 512 (0.33 MiB fits in remaining 0.67 MiB!).
    cam.position.y = -50.0f;
    for (int f = 0; f < 4; ++f) {
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(8u);
    }
    const auto stAfterDrop = r.MaterialStreamingStats();
    std::printf("[streamed-mat] m3-wake-on-demand-drop resident=%u bytes=%llu\n",
        stAfterDrop.residentDiffuseKeys, (unsigned long long)stAfterDrop.readBytesTotal);
    CHECK(stAfterDrop.residentDiffuseKeys >= 2u);
    CHECK(r.ValidateMaterialStreamingInvariants());

    // M-4 dynamic shrink check: shrink pool from 2 MiB -> 1 MiB and confirm safe eviction within cap.
    r.SetMaterialStreamingMB(1u, 1u);
    for (int f = 0; f < 8; ++f) {
        r.RenderFrame(cam, rs);
        r.FlushMaterialStreamingSync(4u);
    }
    const auto stShrunk = r.MaterialStreamingStats();
    std::printf("[streamed-mat] m4-shrink bankBytes=%llu/%llu resident=%u evicted=%llu\n",
        (unsigned long long)stShrunk.bankAllocatedBytes, (unsigned long long)stShrunk.poolBudgetBytes,
        stShrunk.residentKeys, (unsigned long long)stShrunk.evictedTotal);
    CHECK(stShrunk.bankAllocatedBytes <= 1048576ull);
    CHECK(r.ValidateMaterialStreamingInvariants());
}

TEST_CASE("All-4-ON coexistence: UnifiedVisBuffer + StreamedMaterials + GpuBvhCull + CompactStreamingPool on ENB and CS 5-MRT", "[stage1][gpu][all-four-on]")
{
    constexpr UINT w = 256, h = 256;
    auto makeTexturedSphere = [](float radius, int rings, int segs, std::uint32_t matFlags) {
        RawSubmeshInput sm;
        sm.name = "all4_sphere";
        sm.material.flags = matFlags;
        sm.material.baseColor[0] = 1.0f; sm.material.baseColor[1] = 1.0f; sm.material.baseColor[2] = 1.0f; sm.material.baseColor[3] = 1.0f;
        sm.material.alphaThreshold = (matFlags & kMaterialFlagAlphaTest) ? 0.5f : 0.0f;
        for (int y = 0; y <= rings; ++y) {
            const float v = float(y) / float(rings);
            const float phi = v * XM_PI;
            for (int x = 0; x <= segs; ++x) {
                const float u = float(x) / float(segs);
                const float theta = u * XM_2PI;
                const float sx = std::sin(phi) * std::cos(theta);
                const float sy = std::sin(phi) * std::sin(theta);
                const float sz = std::cos(phi);
                RawVertex rv{};
                rv.position = { sx * radius, sy * radius, sz * radius };
                rv.normal = { sx, sy, sz };
                rv.uv = { u * 2.0f, v * 2.0f };
                sm.vertices.push_back(rv);
            }
        }
        for (int y = 0; y < rings; ++y) {
            for (int x = 0; x < segs; ++x) {
                const std::uint32_t i0 = static_cast<std::uint32_t>(y * (segs + 1) + x);
                const std::uint32_t i1 = i0 + 1u;
                const std::uint32_t i2 = i0 + static_cast<std::uint32_t>(segs + 1);
                const std::uint32_t i3 = i2 + 1u;
                if (y != 0) { sm.indices.push_back(i0); sm.indices.push_back(i2); sm.indices.push_back(i1); }
                if (y != rings - 1) { sm.indices.push_back(i1); sm.indices.push_back(i2); sm.indices.push_back(i3); }
            }
        }
        DagBuildConfig cfg;
        cfg.maxVertices = 64u;
        cfg.maxTriangles = 128u;
        SnanAsset asset;
        std::string err;
        REQUIRE(BuildSnanAsset({ sm }, cfg, asset, &err));
        return asset;
    };

    const auto opaqueSphere = makeTexturedSphere(40.0f, 64, 96, kMaterialFlagNone);
    const auto microSphere = makeTexturedSphere(14.0f, 36, 48, kMaterialFlagNone);
    const auto foliageSphere = makeTexturedSphere(26.0f, 20, 28,
        kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage);

    auto files = std::make_shared<std::unordered_map<std::string, std::vector<std::uint8_t>>>();
    files->emplace("textures\\test\\all4_d.dds", MakeCheckerRgba8Dds(256u, 9u, 0xFF20F020u, 0xFFF02020u));
    files->emplace("textures\\test\\all4_n.dds", MakeTiltedBc5SnormDds(256u, 9u, 70, -45));
    auto cat = std::make_shared<PhotoCatalog>();
    cat->paths.resize(kPhotoSlots);
    cat->paths[1u] = "textures\\test\\all4_d.dds";
    cat->paths[pipeline::kMaxAtlasSlices + 1u] = "textures\\test\\all4_n.dds";

    const std::vector<std::uint32_t> satlGray(16u * 16u, 0xFF808080u);
    const std::vector<std::uint32_t> satlFlatN(16u * 16u, 0xFFFF8080u);

    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    test::MakeDevice(dev, ctx, 0u);
    REQUIRE(test::IsSoftware(dev.Get()));
    SmTempDir host("snan_all4_host");
    WriteTestHostShaders(host.path / "Common");
    const auto diffSrv = MakeRgba8ArraySrv(dev.Get(), 16u, 16u, { satlGray, satlGray });
    const auto normSrv = MakeRgba8ArraySrv(dev.Get(), 16u, 16u, { satlFlatN, satlFlatN });

    for (bool useNative : { false, true }) {
        CAPTURE(useNative);
        auto runMode = [&](bool allOn) {
            std::array<ExtSurface, 8> targets;
            NativeLightingInputs native{};
            for (std::size_t i = 0; i < targets.size(); ++i) {
                targets[i] = MakeExtSurface(dev.Get(), w, h, DXGI_FORMAT_R16G16B16A16_FLOAT);
                native.targets[i] = targets[i].rtv.Get();
            }
            const float shared[37 * 4]{};
            const D3D11_BUFFER_DESC cbd{ sizeof(shared), D3D11_USAGE_IMMUTABLE, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0 };
            const D3D11_SUBRESOURCE_DATA initData{ shared, 0, 0 };
            REQUIRE(SUCCEEDED(dev->CreateBuffer(&cbd, &initData, &native.constants[5])));
            ComPtr<ID3D11Texture2D> dTex;
            D3D11_TEXTURE2D_DESC dd{}; dd.Width = w; dd.Height = h; dd.MipLevels = dd.ArraySize = dd.SampleDesc.Count = 1;
            dd.Format = DXGI_FORMAT_R32_TYPELESS; dd.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
            REQUIRE(SUCCEEDED(dev->CreateTexture2D(&dd, nullptr, &dTex)));
            D3D11_DEPTH_STENCIL_VIEW_DESC dsvd{}; dsvd.Format = DXGI_FORMAT_D32_FLOAT; dsvd.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
            ComPtr<ID3D11DepthStencilView> dsv;
            REQUIRE(SUCCEEDED(dev->CreateDepthStencilView(dTex.Get(), &dsvd, &dsv)));
            D3D11_SHADER_RESOURCE_VIEW_DESC dsrvd{}; dsrvd.Format = DXGI_FORMAT_R32_FLOAT; dsrvd.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D; dsrvd.Texture2D.MipLevels = 1;
            ComPtr<ID3D11ShaderResourceView> dsrv;
            REQUIRE(SUCCEEDED(dev->CreateShaderResourceView(dTex.Get(), &dsrvd, &dsrv)));

            D3D11NaniteRenderer r;
            RendererConfig cfg;
            cfg.width = w; cfg.height = h;
            cfg.unifiedVisBuffer = allOn;
            cfg.streamedMaterials = allOn;
            cfg.gpuBvhCull = allOn;
            cfg.compactStreamingPool = allOn;
            cfg.geometryPoolMB = 2u;
            cfg.streamBudgetMBPerFrame = 2u;
            cfg.materialStreamPoolMB = 8u;
            cfg.materialStreamBudgetMBPerFrame = 4u;
            std::string err;
            REQUIRE(r.InitializeExternal(dev.Get(), ctx.Get(), cfg, SNAN_SHADER_DIR, &err));
            r.SetDiffuseAtlas(diffSrv.Get());
            r.SetNormalAtlas(normSrv.Get());
            const std::uint32_t dIdx = 1u, nIdx = 1u;
            const auto aOp = r.AddAsset(opaqueSphere, { &dIdx, 1 }, {}, { &nIdx, 1 });
            const auto aMicro = r.AddAsset(microSphere, { &dIdx, 1 }, {}, { &nIdx, 1 });
            const auto aFol = r.AddAsset(foliageSphere, { &dIdx, 1 }, {}, { &nIdx, 1 });
            r.AddInstance(aOp, StoreM(XMMatrixTranslation(-18.0f, 125.0f, 0.0f)));
            r.AddInstance(aMicro, StoreM(XMMatrixTranslation(165.0f, 520.0f, -145.0f)));
            r.AddInstance(aFol, StoreM(XMMatrixTranslation(52.0f, 155.0f, 8.0f)), kInvalidCell, {}, 0u, true, false);
            REQUIRE(r.CommitScene(&err));
            if (useNative) REQUIRE(r.LoadNativeLighting(fs::path(PROJECT_ROOT) / "src/viewer", host.path, &err));

            const float clear[4]{ 0.0f, 0.0f, 0.0f, 0.0f };
            XMFLOAT4X4 prevVp{};
            bool hasPrev = false;
            auto submit = [&](float camX) {
                for (auto& t : targets) ctx->ClearRenderTargetView(t.rtv.Get(), clear);
                ctx->ClearDepthStencilView(dsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
                ExternalRenderParams ep;
                ep.mainRTV = targets[0].rtv.Get();
                ep.skyrimDSV = dsv.Get();
                ep.skyrimDepthSRV = dsrv.Get();
                ep.rtWidth = w; ep.rtHeight = h;
                ep.viewport = { 0.0f, 0.0f, float(w), float(h), 0.0f, 1.0f };
                ep.zNear = 10.0f; ep.zFar = 5000.0f;
                ep.cameraWorldPos = { camX, 0.0f, 0.0f };
                ep.posAdjust = ep.prevPosAdjust = { 0.0f, 0.0f, 0.0f };
                const XMMATRIX v = XMMatrixLookToRH(XMVectorSet(camX, 0.0f, 0.0f, 0.0f), XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f), XMVectorSet(0.0f, 0.0f, 1.0f, 0.0f));
                const XMMATRIX p = XMMatrixPerspectiveFovRH(1.0471976f, 1.0f, 10.0f, 5000.0f);
                ep.view = StoreM(v);
                ep.viewProj = ep.viewProjUnjittered = StoreM(XMMatrixMultiply(v, p));
                ep.prevViewProj = ep.prevViewProjUnjittered = hasPrev ? prevVp : ep.viewProj;
                prevVp = ep.viewProj;
                hasPrev = true;
                ep.projY = XMVectorGetY(p.r[1]);
                ep.sunDir = { 0.45f, -0.35f, 0.82f };
                ep.sunColor = { 1.0f, 1.0f, 1.0f };
                ep.enableHiZ = true;
                ep.enableGrass = false;
                ep.unifiedVisBuffer = allOn;
                ep.streamedMaterials = allOn;
                ep.softwareRaster = allOn;
                ep.forceSm5Raster = allOn;
                ep.errorThresholdPx = 0.25f;
                ep.nativeLighting = useNative ? &native : nullptr;
                ep.treeWind = { 1.0f, 0.0f, 1.0f, 0.5f };
                REQUIRE(r.RenderIntoExternalTargets(ep));
            };

            auto readAll = [&]() {
                std::array<std::vector<float>, 8> out;
                const std::size_t count = useNative ? 8u : 1u;
                for (std::size_t i = 0; i < count; ++i) {
                    out[i] = ReadbackHalf4(dev.Get(), ctx.Get(), targets[i], w, h);
                }
                return out;
            };

            // Cold frame with flushed geometry streaming (no DDS uploaded yet; two flushes walk down multi-level DAG).
            submit(0.0f);
            r.FlushStreamingSync();
            submit(0.0f);
            r.FlushStreamingSync();
            submit(0.0f);
            const auto coldPx = readAll();

            std::array<std::vector<float>, 8> warmPx;
            if (allOn) {
                // Attach material catalog strictly after cold baseline capture so worker I/O cannot race cold parity.
                r.SetMaterialStreamCatalog(cat, MakeMemoryLoader(files));
                CHECK(r.UsingUnifiedVisBuffer());
                CHECK(r.UsingGpuBvhCull());
                CHECK(r.UsingCompactStreamingPool());
                if (useNative) CHECK(r.NativeLightingResolved());
                r.FlushMaterialStreamingSync(8u);
                submit(8.0f); // Lateral move triggers Phase 2 Hi-Z alongside active material/geometry streaming.
                CHECK(r.UsingStreamedMaterials());
                r.FlushMaterialStreamingSync(8u);
                submit(8.0f);
                warmPx = readAll();
                const auto bvh = r.ReadbackBvhCullStats();
                const auto vis = r.ReadbackUnifiedVisStats();
                const auto gs = r.StreamingStats();
                const auto ms = r.MaterialStreamingStats();
                CHECK(bvh.active);
                CHECK(bvh.nodesVisited > bvh.leavesVisited); // Exercises real internal 4-ary BVH traversal!
                CHECK(vis.active);
                CHECK(vis.opaquePixels > 0u);
                CHECK(vis.swPixels > 0u);
                CHECK(vis.hwPixels > 0u);
                CHECK(gs.compactPool);
                CHECK(r.ValidateStreamingInvariants().empty());
                CHECK(ms.residentKeys > 0u);
                CHECK(r.ValidateMaterialStreamingInvariants());
                std::printf("[all-four-on] native=%d bvh(n=%u l=%u) vis(px=%u sw=%u hw=%u) geoCompact=%d res=%u/%u matRes=%u\n",
                    int(useNative), bvh.nodesVisited, bvh.leavesVisited, vis.opaquePixels, vis.swPixels, vis.hwPixels,
                    int(gs.compactPool), gs.residentGroups, gs.totalGroups, ms.residentKeys);
            } else {
                submit(8.0f);
                submit(8.0f);
                warmPx = readAll();
            }
            return std::pair{ std::move(coldPx), std::move(warmPx) };
        };

        auto [offCold, offWarm] = runMode(false);
        auto [onCold, onWarm] = runMode(true);
        const std::size_t mrtCount = useNative ? 8u : 1u;
        std::size_t nonFinite = 0, warmCount = 0;
        double maxColdMrtMae = 0.0, warmSum = 0.0;
        std::array<std::size_t, 8> coldCounts{};
        for (std::size_t m = 0; m < mrtCount; ++m) {
            std::size_t coldCount = 0;
            double coldSum = 0.0;
            for (std::size_t i = 0; i < onCold[m].size(); ++i) {
                if (!std::isfinite(offCold[m][i]) || !std::isfinite(onCold[m][i]) ||
                    !std::isfinite(offWarm[m][i]) || !std::isfinite(onWarm[m][i])) {
                    ++nonFinite;
                    continue;
                }
                if (offCold[m][i] != 0.0f || onCold[m][i] != 0.0f) {
                    coldSum += std::abs(double(offCold[m][i]) - double(onCold[m][i]));
                    ++coldCount;
                }
                if (m == 0u && (offWarm[m][i] != 0.0f || onWarm[m][i] != 0.0f)) {
                    warmSum += std::abs(double(onWarm[m][i]) - double(offWarm[m][i]));
                    ++warmCount;
                }
            }
            coldCounts[m] = coldCount;
            const double mrtMae = coldCount ? coldSum / double(coldCount) : 0.0;
            maxColdMrtMae = std::max(maxColdMrtMae, mrtMae);
            INFO("native=" << useNative << " mrt=" << m << " coldCount=" << coldCount << " mrtMae=" << mrtMae);
            CHECK(mrtMae < 1e-3);
        }
        // NEW-3: confirm populated CS MRT targets (0, 2, 3, 6, 7) actually have non-zero pixel coverage.
        if (useNative) {
            for (const std::size_t reqMrt : { 0u, 2u, 3u, 6u, 7u }) {
                INFO("required populated mrt=" << reqMrt);
                CHECK(coldCounts[reqMrt] > 0u);
            }
        } else {
            CHECK(coldCounts[0u] > 0u);
        }
        const double warmVsOffMae = warmCount ? warmSum / double(warmCount) : 0.0;
        std::printf("[all-four-on] native=%d mrts=%zu nonFinite=%zu maxColdParityMAE=%.6e warmVsOffMAE=%.4f counts=[%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu]\n",
            int(useNative), mrtCount, nonFinite, maxColdMrtMae, warmVsOffMae,
            coldCounts[0], coldCounts[1], coldCounts[2], coldCounts[3],
            coldCounts[4], coldCounts[5], coldCounts[6], coldCounts[7]);
        CHECK(nonFinite == 0u);
        CHECK(warmVsOffMae > 0.04);
    }
}
