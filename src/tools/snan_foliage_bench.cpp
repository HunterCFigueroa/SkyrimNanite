// Opt-in, strictly non-debug D3D11 WARP foliage benchmark over read-only LoreRim assets.
// ZERO hardware D3D11 devices, ZERO debug layer, ZERO copying of mod files.
#include "core/DagBuilder.h"
#include "core/NifLoader.h"
#include "core/Quantization.h"
#include "core/SnanFormat.h"
#include "pipeline/CutoutCoverage.h"
#include "pipeline/DistantTextureAtlas.h"
#include "tools/ReferenceGeometry.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "viewer/SceneBuilder.h"
#include "viewer/StandaloneD3D11.h"
#include "world/BsaReader.h"

#include <DDSTextureLoader.h>
#include <DirectXMath.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
    std::atomic<unsigned> g_softwareDevices{0};
    std::atomic<unsigned> g_debugDevices{0};
    std::atomic<unsigned> g_refusedDevices{0};

    void SetEnv(const wchar_t* name, const wchar_t* value)
    {
        if (!value && !GetEnvironmentVariableW(name, nullptr, 0)) return;
        if (!SetEnvironmentVariableW(name, value)) {
            std::fwprintf(stderr, L"[snan_foliage_bench] Failed to set %ls\n", name);
            std::exit(1);
        }
    }
}

// Hard non-debug WARP interposer (same mechanism as tests/D3D11TestMain.cpp).
HRESULT WINAPI D3D11CreateDevice(IDXGIAdapter* adapter, D3D_DRIVER_TYPE type, HMODULE software, UINT flags,
    const D3D_FEATURE_LEVEL* levels, UINT levelCount, UINT sdk, ID3D11Device** device, D3D_FEATURE_LEVEL* level,
    ID3D11DeviceContext** context)
{
    const bool warp = type == D3D_DRIVER_TYPE_WARP;
    const bool debug = (flags & D3D11_CREATE_DEVICE_DEBUG) != 0;
    if (!warp || debug) {
        ++g_refusedDevices;
        std::fprintf(stderr, "[d3d11] Refused a %s device%s.\n",
            warp ? "software" : "hardware", debug ? " with the debug layer" : "");
        return !warp ? DXGI_ERROR_UNSUPPORTED : DXGI_ERROR_SDK_COMPONENT_MISSING;
    }
    static const auto create = [] {
        const auto library = LoadLibraryExW(L"d3d11.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return library ? reinterpret_cast<PFN_D3D11_CREATE_DEVICE>(GetProcAddress(library, "D3D11CreateDevice")) : nullptr;
    }();
    if (!create) return E_NOINTERFACE;
    const HRESULT hr = create(adapter, type, software, flags, levels, levelCount, sdk, device, level, context);
    if (SUCCEEDED(hr)) {
        ++g_softwareDevices;
        g_debugDevices += debug ? 1u : 0u;
    }
    return hr;
}

namespace
{
    using namespace DirectX;
    using namespace snan;
    using namespace snan::viewer;
    using Microsoft::WRL::ComPtr;
    namespace fs = std::filesystem;

    constexpr float kUnitsPerMeter = 70.0f;
    constexpr float kFovYDeg = 50.0f;
    constexpr float kPi = 3.14159265358979323846f;

    struct AssetSpec
    {
        const char* name;
        const char* relNifPath;
        bool treePlacement;
    };

    constexpr std::array<AssetSpec, 6> kLoreRimAssets{{
        { "Pine01", R"(Fabled Forests - LoreRim Forest Test\meshes\landscape\trees\treepineforest01.nif)", true },
        { "Aspen01", R"(UltraDTReAdd - Fabled Aspens Ablaze\meshes\landscape\trees\treeaspen01.nif)", true },
        { "ReachTree01", R"(Fabled Forests - LoreRim Forest Test\meshes\landscape\trees\aHappyLittleTreeMod\reachtree01.nif)", true },
        { "PineSnow01", R"(Fabled Forests - LoreRim Forest Test\meshes\landscape\trees\treepineforestsnow01.nif)", true },
        { "WinterAspenSnow01", R"(UltraDTReAdd - Fabled Aspens Ablaze\meshes\dlc01\landscape\trees\DLC1TreeWinterAspenSnow01.nif)", true },
        { "FloraSnowBerry01", R"(Cathedral - 3D Snow Berries\meshes\plants\FloraSnowBerry01.nif)", false },
    }};

    constexpr std::array<const char*, 4> kLooseRoots{{
        "Fabled Forests - LoreRim Forest Test",
        "UltraDTReAdd - Fabled Aspens Ablaze",
        "Cathedral - 3D Snow Berries",
        "Happy Little Trees",
    }};

    enum class RasterMode { Hw, SwMasked, Both };

    struct Options
    {
        fs::path modsRoot{R"(D:\Lorerim\mods)"};
        fs::path outDir{"out/foliage-hillclimb"};
        std::string label{"baseline_v031"};
        std::string assetsArg{"all"};
        UINT width = 1280u;
        UINT height = 720u;
        UINT atlasSize = 1024u;
        std::vector<float> distancesM{30.f, 80.f, 180.f, 350.f};
        std::vector<float> azimuthsDeg{0.f, 45.f, 90.f};
        float errorPx = 1.0f;
        RasterMode raster = RasterMode::Both;
        FoliageLodMode foliageMode = FoliageLodMode::None;
        bool trimEmpty = false;
        float cardScaleMax = 1.6f;
        std::uint32_t rootTriTarget = 24u;
        bool negativeControls = false;
        fs::path compareJson;
        fs::path atlasProbeTsv;
        fs::path atlasProbeOut;
        unsigned probeThreads = 2u;
    };

    const char* FoliageModeName(FoliageLodMode m) noexcept
    {
        switch (m) {
        case FoliageLodMode::AlphaAwareDilation: return "a";
        case FoliageLodMode::PreserveAreaCards: return "b";
        case FoliageLodMode::AssemblyFallback: return "c1";
        default: return "none";
        }
    }

    std::vector<std::string> SplitCsv(const std::string& s)
    {
        std::vector<std::string> out;
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) out.push_back(item);
        }
        return out;
    }

    std::vector<float> ParseFloatList(const std::string& s)
    {
        std::vector<float> out;
        for (const auto& item : SplitCsv(s)) out.push_back(std::stof(item));
        if (out.empty()) throw std::runtime_error("Empty float list: " + s);
        return out;
    }

    bool IsPow2(UINT v) noexcept { return v >= 16u && (v & (v - 1u)) == 0u; }

    Options ParseArgs(int argc, char** argv)
    {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (++i >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[i];
            };
            if (a == "--mods-root") o.modsRoot = next();
            else if (a == "--out-dir") o.outDir = next();
            else if (a == "--label") o.label = next();
            else if (a == "--assets") o.assetsArg = next();
            else if (a == "--res") {
                const std::string r = next();
                const auto x = r.find('x');
                if (x == std::string::npos) throw std::runtime_error("Expected WxH for --res: " + r);
                o.width = static_cast<UINT>(std::stoul(r.substr(0, x)));
                o.height = static_cast<UINT>(std::stoul(r.substr(x + 1)));
            } else if (a == "--atlas-size") {
                o.atlasSize = static_cast<UINT>(std::stoul(next()));
                if (!IsPow2(o.atlasSize)) throw std::runtime_error("--atlas-size must be power of two >= 16");
            } else if (a == "--distances") o.distancesM = ParseFloatList(next());
            else if (a == "--azimuths") o.azimuthsDeg = ParseFloatList(next());
            else if (a == "--error-px") o.errorPx = std::stof(next());
            else if (a == "--raster") {
                const std::string m = next();
                if (m == "hw") o.raster = RasterMode::Hw;
                else if (m == "sw-masked") o.raster = RasterMode::SwMasked;
                else if (m == "both") o.raster = RasterMode::Both;
                else throw std::runtime_error("Invalid --raster: " + m);
            } else if (a == "--mode") {
                const std::string m = next();
                if (m == "none") o.foliageMode = FoliageLodMode::None;
                else if (m == "a") o.foliageMode = FoliageLodMode::AlphaAwareDilation;
                else if (m == "b") o.foliageMode = FoliageLodMode::PreserveAreaCards;
                else if (m == "c1") o.foliageMode = FoliageLodMode::AssemblyFallback;
                else throw std::runtime_error("Invalid --mode: " + m);
            } else if (a == "--trim-empty") o.trimEmpty = true;
            else if (a == "--card-scale-max") o.cardScaleMax = std::stof(next());
            else if (a == "--root-tris") o.rootTriTarget = static_cast<std::uint32_t>(std::stoul(next()));
            else if (a == "--negative-controls") o.negativeControls = true;
            else if (a == "--compare") o.compareJson = next();
            else if (a == "--atlas-probe") o.atlasProbeTsv = next();
            else if (a == "--probe-out") o.atlasProbeOut = next();
            else if (a == "--probe-threads") o.probeThreads = static_cast<unsigned>(std::stoul(next()));
            else throw std::runtime_error("Unknown argument: " + a);
        }
        return o;
    }

    std::string UtcNowIso()
    {
        const std::time_t now = std::time(nullptr);
        std::tm utc{};
        gmtime_s(&utc, &now);
        char buf[32]{};
        std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
        return buf;
    }

    std::string JsonEscape(std::string_view s)
    {
        std::string out;
        out.reserve(s.size() + 4);
        for (char c : s) {
            if (c == '\\') out += "\\\\";
            else if (c == '"') out += "\\\"";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else out += c;
        }
        return out;
    }

    const char* DxgiFormatName(DXGI_FORMAT fmt) noexcept
    {
        switch (fmt) {
        case DXGI_FORMAT_BC1_UNORM: return "BC1_UNORM";
        case DXGI_FORMAT_BC2_UNORM: return "BC2_UNORM";
        case DXGI_FORMAT_BC3_UNORM: return "BC3_UNORM";
        case DXGI_FORMAT_BC4_UNORM: return "BC4_UNORM";
        case DXGI_FORMAT_BC5_UNORM: return "BC5_UNORM";
        case DXGI_FORMAT_BC7_UNORM: return "BC7_UNORM";
        case DXGI_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
        default: return "OTHER";
        }
    }

    UINT FloorLog2(UINT v) noexcept
    {
        UINT l = 0;
        while (v > 1u) { v >>= 1u; ++l; }
        return l;
    }

    std::string NormalizeTexPath(const std::string& raw)
    {
        auto p = world::NormalizeVirtualPath(raw);
        if (p.empty()) return {};
        return p.starts_with("textures\\") ? p : "textures\\" + p;
    }

    struct BlitPipeline
    {
        ComPtr<ID3D11VertexShader> vs;
        ComPtr<ID3D11PixelShader> ps;
        ComPtr<ID3D11SamplerState> samp;
        ComPtr<ID3D11Buffer> cb;
        ComPtr<ID3D11BlendState> bs;
        ComPtr<ID3D11RasterizerState> rs;
        ComPtr<ID3D11DepthStencilState> ds;

        struct CbData { float srcMip; float alphaScale; float pad[2]; };

        bool Init(ID3D11Device* dev)
        {
            static constexpr const char* kHlsl = R"(
                cbuffer BlitCB : register(b0) { float SrcMip; float AlphaScale; float2 Pad; };
                Texture2D<float4> SrcTex : register(t0);
                SamplerState LinearWrap : register(s0);
                struct VSOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
                VSOut VSMain(uint vid : SV_VertexID) {
                    VSOut o;
                    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
                    o.pos = float4(p, 0.0, 1.0);
                    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
                    return o;
                }
                float4 PSMain(VSOut i) : SV_Target {
                    float4 c = SrcTex.SampleLevel(LinearWrap, i.uv, SrcMip);
                    return float4(c.rgb, c.a * AlphaScale);
                }
            )";
            constexpr UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
            ComPtr<ID3DBlob> vsBlob, psBlob, err;
            if (FAILED(D3DCompile(kHlsl, std::strlen(kHlsl), "foliage_blit.hlsl", nullptr, nullptr, "VSMain", "vs_5_0", flags, 0, &vsBlob, &err)) ||
                FAILED(D3DCompile(kHlsl, std::strlen(kHlsl), "foliage_blit.hlsl", nullptr, nullptr, "PSMain", "ps_5_0", flags, 0, &psBlob, &err)) ||
                FAILED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs)) ||
                FAILED(dev->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr, &ps))) {
                if (err) std::fprintf(stderr, "[blit] %s\n", static_cast<const char*>(err->GetBufferPointer()));
                return false;
            }
            D3D11_SAMPLER_DESC sd{};
            sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
            sd.MaxLOD = D3D11_FLOAT32_MAX;
            D3D11_BUFFER_DESC cd{sizeof(CbData), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0};
            D3D11_BLEND_DESC bd{};
            bd.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
            D3D11_RASTERIZER_DESC rd{};
            rd.FillMode = D3D11_FILL_SOLID;
            rd.CullMode = D3D11_CULL_NONE;
            D3D11_DEPTH_STENCIL_DESC dsd{};
            return SUCCEEDED(dev->CreateSamplerState(&sd, &samp)) &&
                   SUCCEEDED(dev->CreateBuffer(&cd, nullptr, &cb)) &&
                   SUCCEEDED(dev->CreateBlendState(&bd, &bs)) &&
                   SUCCEEDED(dev->CreateRasterizerState(&rd, &rs)) &&
                   SUCCEEDED(dev->CreateDepthStencilState(&dsd, &ds));
        }
    };

    struct TexInfo
    {
        std::string path;
        std::string format;
        UINT width = 0, height = 0, mips = 0, slice = 0;
    };

    struct BuiltAtlas
    {
        ComPtr<ID3D11Texture2D> tex;
        ComPtr<ID3D11ShaderResourceView> srv;
        std::vector<std::uint32_t> materialSlices;
        std::vector<TexInfo> textures;
    };

    BuiltAtlas BuildPerAssetAtlas(ID3D11Device* dev, ID3D11DeviceContext* ctx, const BlitPipeline& blit,
                                  const world::VirtualFileSystem& vfs, const std::vector<SnanMaterialRecord>& materials,
                                  UINT atlasSize, int zeroAlphaFromMip = -1)
    {
        std::map<std::string, UINT> pathToSlice;
        std::vector<std::string> uniquePaths;
        BuiltAtlas out;
        out.materialSlices.resize(materials.size(), 0u);
        for (std::size_t mi = 0; mi < materials.size(); ++mi) {
            const auto& mat = materials[mi];
            const std::string norm = NormalizeTexPath(mat.diffusePath);
            if (norm.empty()) {
                if (mat.flags & kMaterialFlagAlphaTest)
                    throw std::runtime_error("Alpha-tested material missing diffusePath at index " + std::to_string(mi));
                continue;
            }
            auto it = pathToSlice.find(norm);
            if (it == pathToSlice.end()) {
                const UINT slice = static_cast<UINT>(1u + uniquePaths.size());
                pathToSlice.emplace(norm, slice);
                uniquePaths.push_back(norm);
                out.materialSlices[mi] = slice;
            } else {
                out.materialSlices[mi] = it->second;
            }
        }

        const UINT arraySize = static_cast<UINT>(1u + uniquePaths.size());
        const UINT dstMips = FloorLog2(atlasSize) + 1u;
        const UINT dstLog2 = FloorLog2(atlasSize);
        D3D11_TEXTURE2D_DESC ad{};
        ad.Width = atlasSize;
        ad.Height = atlasSize;
        ad.MipLevels = dstMips;
        ad.ArraySize = arraySize;
        ad.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        ad.SampleDesc.Count = 1;
        ad.Usage = D3D11_USAGE_DEFAULT;
        ad.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET;
        if (FAILED(dev->CreateTexture2D(&ad, nullptr, &out.tex)) ||
            FAILED(dev->CreateShaderResourceView(out.tex.Get(), nullptr, &out.srv)))
            throw std::runtime_error("Failed creating per-asset Texture2DArray");

        ctx->ClearState();
        // Slice 0: opaque white fallback across all mips.
        const float white[4]{1.f, 1.f, 1.f, 1.f};
        for (UINT m = 0; m < dstMips; ++m) {
            D3D11_RENDER_TARGET_VIEW_DESC rtvd{};
            rtvd.Format = ad.Format;
            rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
            rtvd.Texture2DArray.MipSlice = m;
            rtvd.Texture2DArray.FirstArraySlice = 0;
            rtvd.Texture2DArray.ArraySize = 1;
            ComPtr<ID3D11RenderTargetView> rtv;
            if (FAILED(dev->CreateRenderTargetView(out.tex.Get(), &rtvd, &rtv)))
                throw std::runtime_error("Failed creating slice 0 RTV");
            ctx->ClearRenderTargetView(rtv.Get(), white);
        }

        ctx->IASetInputLayout(nullptr);
        ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        ctx->VSSetShader(blit.vs.Get(), nullptr, 0);
        ctx->PSSetShader(blit.ps.Get(), nullptr, 0);
        ctx->PSSetSamplers(0, 1, blit.samp.GetAddressOf());
        ctx->PSSetConstantBuffers(0, 1, blit.cb.GetAddressOf());
        const float bf[4]{};
        ctx->OMSetBlendState(blit.bs.Get(), bf, 0xFFFFFFFFu);
        ctx->RSSetState(blit.rs.Get());
        ctx->OMSetDepthStencilState(blit.ds.Get(), 0);

        for (std::size_t si = 0; si < uniquePaths.size(); ++si) {
            const auto& vpath = uniquePaths[si];
            const UINT slice = static_cast<UINT>(1u + si);
            std::vector<std::uint8_t> ddsBytes;
            if (!vfs.ReadFile(vpath, ddsBytes))
                throw std::runtime_error("Missing diffuse DDS in mounted loose roots: " + vpath);

            ComPtr<ID3D11Resource> res;
            ComPtr<ID3D11ShaderResourceView> srcSrv;
            if (FAILED(DirectX::CreateDDSTextureFromMemoryEx(dev, ddsBytes.data(), ddsBytes.size(), 0,
                    D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, 0,
                    DirectX::DDS_LOADER_IGNORE_SRGB, &res, &srcSrv)))
                throw std::runtime_error("CreateDDSTextureFromMemoryEx failed for " + vpath);

            ComPtr<ID3D11Texture2D> srcTex;
            if (FAILED(res.As(&srcTex)))
                throw std::runtime_error("DDS is not a Texture2D: " + vpath);
            D3D11_TEXTURE2D_DESC sd{};
            srcTex->GetDesc(&sd);
            out.textures.push_back({vpath, DxgiFormatName(sd.Format), sd.Width, sd.Height, sd.MipLevels, slice});
            const int srcLog2 = static_cast<int>(FloorLog2(std::max(sd.Width, sd.Height)));

            ctx->PSSetShaderResources(0, 1, srcSrv.GetAddressOf());
            for (UINT dm = 0; dm < dstMips; ++dm) {
                const UINT mipDim = std::max(1u, atlasSize >> dm);
                const D3D11_VIEWPORT vp{0.f, 0.f, float(mipDim), float(mipDim), 0.f, 1.f};
                ctx->RSSetViewports(1, &vp);
                D3D11_RENDER_TARGET_VIEW_DESC rtvd{};
                rtvd.Format = ad.Format;
                rtvd.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY;
                rtvd.Texture2DArray.MipSlice = dm;
                rtvd.Texture2DArray.FirstArraySlice = slice;
                rtvd.Texture2DArray.ArraySize = 1;
                ComPtr<ID3D11RenderTargetView> rtv;
                if (FAILED(dev->CreateRenderTargetView(out.tex.Get(), &rtvd, &rtv)))
                    throw std::runtime_error("Failed creating atlas RTV");
                ctx->OMSetRenderTargets(1, rtv.GetAddressOf(), nullptr);
                D3D11_MAPPED_SUBRESOURCE mapped{};
                if (FAILED(ctx->Map(blit.cb.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped)))
                    throw std::runtime_error("Failed mapping blit CB");
                const int sm = std::clamp(static_cast<int>(dm) + srcLog2 - static_cast<int>(dstLog2),
                                          0, static_cast<int>(sd.MipLevels) - 1);
                const float alphaScale = (zeroAlphaFromMip >= 0 && static_cast<int>(dm) >= zeroAlphaFromMip) ? 0.f : 1.f;
                const BlitPipeline::CbData cbData{float(sm), alphaScale, {0.f, 0.f}};
                std::memcpy(mapped.pData, &cbData, sizeof(cbData));
                ctx->Unmap(blit.cb.Get(), 0);
                ctx->Draw(3, 0);
            }
            ID3D11ShaderResourceView* nullSrv = nullptr;
            ctx->PSSetShaderResources(0, 1, &nullSrv);
            ctx->OMSetRenderTargets(0, nullptr, nullptr);
        }
        ctx->ClearState();
        return out;
    }

    struct AlphaMaskCache
    {
        std::unordered_map<std::string, FoliageAlphaMask> masks; // keyed by raw diffusePath and normalized path

        static const FoliageAlphaMask* Lookup(const std::string& path, void* userData)
        {
            const auto* self = static_cast<const AlphaMaskCache*>(userData);
            auto it = self->masks.find(path);
            if (it != self->masks.end()) return &it->second;
            const std::string norm = NormalizeTexPath(path);
            it = self->masks.find(norm);
            return it != self->masks.end() ? &it->second : nullptr;
        }
    };

    // Reads back up to 5 compact mips (starting at dim <= 256) per diffuse slice for CPU foliage alpha analysis.
    AlphaMaskCache ReadbackAlphaMasks(ID3D11Device* dev, ID3D11DeviceContext* ctx, const BuiltAtlas& atlas,
                                      UINT atlasSize, const std::vector<SnanMaterialRecord>& materials)
    {
        AlphaMaskCache cache;
        const UINT dstMips = FloorLog2(atlasSize) + 1u;
        UINT startMip = 0u;
        while (startMip + 1u < dstMips && (atlasSize >> startMip) > 256u) ++startMip;
        const UINT endMip = std::min(dstMips, startMip + 5u);

        for (const auto& t : atlas.textures) {
            FoliageAlphaMask mask;
            for (UINT m = startMip; m < endMip; ++m) {
                const UINT dim = std::max(1u, atlasSize >> m);
                D3D11_TEXTURE2D_DESC sd{};
                sd.Width = dim;
                sd.Height = dim;
                sd.MipLevels = 1;
                sd.ArraySize = 1;
                sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
                sd.SampleDesc.Count = 1;
                sd.Usage = D3D11_USAGE_STAGING;
                sd.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
                ComPtr<ID3D11Texture2D> staging;
                if (FAILED(dev->CreateTexture2D(&sd, nullptr, &staging)))
                    throw std::runtime_error("Failed creating alpha staging texture");
                const UINT srcSub = D3D11CalcSubresource(m, t.slice, dstMips);
                ctx->CopySubresourceRegion(staging.Get(), 0, 0, 0, 0, atlas.tex.Get(), srcSub, nullptr);
                D3D11_MAPPED_SUBRESOURCE mapped{};
                if (FAILED(ctx->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
                    throw std::runtime_error("Failed mapping alpha staging texture");
                FoliageAlphaMip am;
                am.width = dim;
                am.height = dim;
                am.alpha.resize(std::size_t(dim) * dim);
                for (UINT y = 0; y < dim; ++y) {
                    const auto* row = static_cast<const std::uint8_t*>(mapped.pData) + std::size_t(y) * mapped.RowPitch;
                    for (UINT x = 0; x < dim; ++x)
                        am.alpha[std::size_t(y) * dim + x] = row[std::size_t(x) * 4u + 3u];
                }
                ctx->Unmap(staging.Get(), 0);
                mask.mips.push_back(std::move(am));
            }
            cache.masks[t.path] = std::move(mask);
        }
        // Alias each material's raw diffusePath to its normalized mask entry.
        for (const auto& mat : materials) {
            if (mat.diffusePath.empty() || cache.masks.count(mat.diffusePath)) continue;
            const std::string norm = NormalizeTexPath(mat.diffusePath);
            if (auto it = cache.masks.find(norm); it != cache.masks.end())
                cache.masks[mat.diffusePath] = it->second;
        }
        return cache;
    }

    struct StaticAssetMetrics
    {
        std::uint32_t leafTris = 0;
        std::uint32_t totalTris = 0;
        std::uint32_t rootClusters = 0;
        std::uint32_t rootTris = 0;
        std::uint32_t leafRootTris = 0;
        float leafRootSwitchError = 0.f;
        float leafRootRadius = 0.f;
        std::uint32_t clusters = 0;
        std::uint32_t groups = 0;
        std::uint32_t vertices = 0;
        std::uint32_t bvhNodes = 0;
        std::uint32_t lodLevels = 0;
        std::uint64_t vramVertexBytes = 0;
        std::uint64_t vramIndexBytes = 0;
        std::uint64_t vramClusterGroupBytes = 0;
        std::uint64_t vramTotalBytes = 0;
    };

    StaticAssetMetrics MeasureStaticAsset(const SnanAsset& a)
    {
        StaticAssetMetrics m;
        m.clusters = static_cast<std::uint32_t>(a.clusters.size());
        m.groups = static_cast<std::uint32_t>(a.groups.size());
        m.vertices = static_cast<std::uint32_t>(a.vertices.size());
        m.bvhNodes = static_cast<std::uint32_t>(a.bvhNodes.size());
        for (const auto& s : a.submeshes) m.lodLevels = std::max(m.lodLevels, s.levelCount);
        for (const auto& c : a.clusters) {
            const std::uint32_t tris = UnpackClusterTriangleCount(c.packedCounts);
            m.totalTris += tris;
            if (c.refinedGroup < 0) m.leafTris += tris;
            if ((UnpackClusterFlags(c.packedMeta) & kClusterFlagTerminalRoot) != 0u) {
                ++m.rootClusters;
                m.rootTris += tris;
                const std::uint16_t matIdx = UnpackClusterMaterial(c.packedMeta);
                if (matIdx < a.materials.size() && (a.materials[matIdx].flags & kMaterialFlagFoliage) != 0u) {
                    m.leafRootTris += tris;
                    if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) < a.groups.size())
                        m.leafRootSwitchError = std::max(m.leafRootSwitchError, a.groups[c.refinedGroup].error);
                    m.leafRootRadius = std::max(m.leafRootRadius, c.radius);
                }
            }
        }
        m.vramVertexBytes = std::uint64_t(a.vertices.size()) * sizeof(SnanGpuVertex);
        m.vramIndexBytes = std::uint64_t(a.packedTriangles.size()) * sizeof(std::uint32_t);
        m.vramClusterGroupBytes = std::uint64_t(a.clusters.size()) * sizeof(SnanGpuCluster) +
                                  std::uint64_t(a.groups.size()) * sizeof(SnanGpuGroup) +
                                  std::uint64_t(a.bvhNodes.size()) * sizeof(SnanGpuBvhNode);
        m.vramTotalBytes = m.vramVertexBytes + m.vramIndexBytes + m.vramClusterGroupBytes;
        return m;
    }

    Camera MakeOrbitCamera(const SnanAsset& a, float distanceM, float azimuthDeg)
    {
        const float cx = 0.5f * (a.aabbMin[0] + a.aabbMax[0]);
        const float cy = 0.5f * (a.aabbMin[1] + a.aabbMax[1]);
        const float cz = 0.5f * (a.aabbMin[2] + a.aabbMax[2]);
        const float d = distanceM * kUnitsPerMeter;
        const float rad = azimuthDeg * (kPi / 180.f);
        Camera c;
        c.position = {cx + d * std::cos(rad), cy + d * std::sin(rad), cz};
        const XMVECTOR toTarget = XMVector3Normalize(XMVectorSet(cx - c.position.x, cy - c.position.y, cz - c.position.z, 0.f));
        XMStoreFloat3(&c.forward, toTarget);
        c.up = {0.f, 0.f, 1.f};
        c.fovYRadians = kFovYDeg * (kPi / 180.f);
        c.zNear = 15.f;
        c.zFar = 100000.f;
        return c;
    }

    struct ImageDiffMetrics
    {
        std::size_t covRef = 0;
        std::size_t covTest = 0;
        std::size_t interPx = 0;
        std::size_t uniPx = 0;
        double iou = 1.0;
        double signedCovDelta = 0.0;
        double maeFull = 0.0;
        double maeUnion = 0.0;
        double maeIntersect = 0.0;
    };

    ImageDiffMetrics CompareImages(const std::vector<std::uint32_t>& refRgb, const std::vector<float>& refZ,
                                   const std::vector<std::uint32_t>& testRgb, const std::vector<float>& testZ)
    {
        const std::size_t n = refZ.size();
        std::size_t inter = 0, uni = 0;
        double sumFull = 0.0, sumUni = 0.0, sumInter = 0.0;
        ImageDiffMetrics out;
        for (std::size_t i = 0; i < n; ++i) {
            const bool mr = refZ[i] > 0.f;
            const bool mt = testZ[i] > 0.f;
            if (mr) ++out.covRef;
            if (mt) ++out.covTest;
            double pxDiff = 0.0;
            const std::uint32_t pr = refRgb[i], pt = testRgb[i];
            for (int ch = 0; ch < 3; ++ch) {
                const int dr = int((pr >> (ch * 8)) & 0xFFu);
                const int dt = int((pt >> (ch * 8)) & 0xFFu);
                pxDiff += std::abs(dr - dt) / 255.0;
            }
            sumFull += pxDiff;
            if (mr || mt) { ++uni; sumUni += pxDiff; }
            if (mr && mt) { ++inter; sumInter += pxDiff; }
        }
        out.interPx = inter;
        out.uniPx = uni;
        out.iou = uni ? double(inter) / double(uni) : 1.0;
        out.signedCovDelta = out.covRef ? (double(out.covTest) - double(out.covRef)) / double(out.covRef) : 0.0;
        out.maeFull = n ? sumFull / (3.0 * double(n)) : 0.0;
        out.maeUnion = uni ? sumUni / (3.0 * double(uni)) : 0.0;
        out.maeIntersect = inter ? sumInter / (3.0 * double(inter)) : 0.0;
        return out;
    }

    struct OverdrawMetrics
    {
        double ratioVsSurviving = 0.0;
        double ratioVsHitPx = 0.0;
        double p90 = 0.0;
        double saturatedPct = 0.0;
        std::uint64_t pixelSum = 0;
        std::uint64_t psInvocations = 0;
    };

    std::uint64_t QueryOverdrawPass(D3D11NaniteRenderer& r, ID3D11DeviceContext* ctx, ID3D11Query* q,
                                    const Camera& cam, RenderSettings s, std::vector<std::uint32_t>& outRgb)
    {
        s.debugMode = DebugMode::Overdraw;
        s.softwareRaster = false;
        s.softwareRasterMasked = false;
        ctx->Begin(q);
        r.RenderFrame(cam, s);
        ctx->End(q);
        ctx->Flush();
        D3D11_QUERY_DATA_PIPELINE_STATISTICS stats{};
        bool gotStats = false;
        for (int tries = 0; tries < 200000; ++tries) {
            const HRESULT hr = ctx->GetData(q, &stats, sizeof(stats), 0);
            if (hr == S_OK) { gotStats = true; break; }
            if (FAILED(hr)) break;
        }
        if (!gotStats) throw std::runtime_error("Pipeline statistics query failed or timed out in overdraw pass");
        if (!r.ReadbackColorRgba8(outRgb)) throw std::runtime_error("ReadbackColorRgba8 failed in overdraw pass");
        return stats.PSInvocations;
    }

    OverdrawMetrics AnalyzeOverdraw(const std::vector<std::uint32_t>& odRgb, const std::vector<float>& survivingZ,
                                    UINT deltaB, std::uint64_t psInvocations)
    {
        OverdrawMetrics m;
        m.psInvocations = psInvocations;
        const UINT step = std::max(1u, deltaB);
        std::vector<UINT> hitsOnSurv;
        std::size_t hitPx = 0, satSurvPx = 0, satHitPx = 0, survPx = 0;
        for (std::size_t i = 0; i < odRgb.size(); ++i) {
            const UINT b = (odRgb[i] >> 16u) & 0xFFu;
            const UINT h = (b + step / 2u) / step;
            m.pixelSum += h;
            if (h > 0u) {
                ++hitPx;
                if (b >= 255u) ++satHitPx;
            }
            if (survivingZ[i] > 0.f) {
                ++survPx;
                hitsOnSurv.push_back(h);
                if (b >= 255u) ++satSurvPx;
            }
        }
        m.ratioVsSurviving = survPx ? double(m.pixelSum) / double(survPx) : 0.0;
        m.ratioVsHitPx = hitPx ? double(m.pixelSum) / double(hitPx) : 0.0;
        const double satSurvPct = survPx ? (100.0 * double(satSurvPx) / double(survPx)) : 0.0;
        const double satHitPct = hitPx ? (100.0 * double(satHitPx) / double(hitPx)) : 0.0;
        m.saturatedPct = std::max(satSurvPct, satHitPct);
        if (!hitsOnSurv.empty()) {
            std::sort(hitsOnSurv.begin(), hitsOnSurv.end());
            const std::size_t idx = std::min(hitsOnSurv.size() - 1, (hitsOnSurv.size() * 9u) / 10u);
            m.p90 = double(hitsOnSurv[idx]);
        }
        return m;
    }

    UINT CalibrateOverdrawDeltaB(D3D11NaniteRenderer& r, ID3D11DeviceContext* ctx, ID3D11Query* q, UINT w, UINT h)
    {
        auto makeStack = [](int count) {
            SnanAsset a;
            auto& mat = a.materials.emplace_back();
            mat.flags = kMaterialFlagDoubleSided;
            for (int k = 0; k < count; ++k) {
                const auto vbase = static_cast<std::uint32_t>(a.vertices.size());
                const auto tbase = static_cast<std::uint32_t>(a.packedTriangles.size());
                const float y = float(k) * 0.5f;
                const float pts[4][3]{{-50.f, y, -50.f}, {50.f, y, -50.f}, {50.f, y, 50.f}, {-50.f, y, 50.f}};
                for (int i = 0; i < 4; ++i) {
                    SnanGpuVertex v{};
                    std::copy_n(pts[i], 3, v.pos);
                    v.octNormal = EncodeOctahedralSnorm16(0.f, -1.f, 0.f);
                    v.octTangent = EncodeOctahedralSnorm16(1.f, 0.f, 0.f);
                    v.colorRgba8 = 0xFFFFFFFFu;
                    a.vertices.push_back(v);
                }
                a.packedTriangles.push_back(PackTriangle(0, 1, 2));
                a.packedTriangles.push_back(PackTriangle(0, 2, 3));
                SnanGpuCluster c{};
                c.center[1] = y; c.radius = 80.f;
                c.aabbMin[0] = -50.f; c.aabbMin[1] = y - 1.f; c.aabbMin[2] = -50.f;
                c.aabbMax[0] =  50.f; c.aabbMax[1] = y + 1.f; c.aabbMax[2] =  50.f;
                c.vertexOffset = vbase; c.triangleOffset = tbase;
                c.refinedGroup = -1; c.parentGroup = static_cast<std::uint32_t>(k);
                c.packedCounts = PackClusterCounts(4, 2);
                c.packedMeta = PackClusterMeta(0, 0, kClusterFlagDoubleSided | kClusterFlagTerminalRoot);
                c.packedCone = PackConeSnorm8(0, -127, 0, 127);
                a.clusters.push_back(c);
                SnanGpuGroup g{};
                g.center[1] = y; g.radius = 80.f; g.error = FLT_MAX;
                g.clusterOffset = static_cast<std::uint32_t>(k); g.clusterCount = 1u; g.depth = 0u;
                a.groups.push_back(g);
            }
            SnanSubmeshRecord sub{};
            sub.groupCount = static_cast<std::uint32_t>(count);
            sub.clusterCount = static_cast<std::uint32_t>(count);
            sub.levelCount = 1u;
            sub.aabbMin[0] = -50.f; sub.aabbMin[1] = -1.f; sub.aabbMin[2] = -50.f;
            sub.aabbMax[0] =  50.f; sub.aabbMax[1] = float(count); sub.aabbMax[2] = 50.f;
            a.submeshes.push_back(sub);
            a.aabbMin[0] = -50.f; a.aabbMin[1] = -1.f; a.aabbMin[2] = -50.f;
            a.aabbMax[0] =  50.f; a.aabbMax[1] = float(count); a.aabbMax[2] = 50.f;
            a.boundingSphere[3] = 90.f;
            return a;
        };

        auto measureB = [&](int count) -> UINT {
            Scene sc;
            sc.assets.push_back(makeStack(count));
            SceneInstance inst;
            inst.assetIndex = 0u;
            inst.world = MakeInstanceTransform(0.f, 0.f, 0.f, 0.f, 1.f);
            sc.instances.push_back(inst);
            std::string err;
            if (!UploadScene(r, sc, &err)) throw std::runtime_error("Overdraw calibration upload failed: " + err);
            Camera cam;
            cam.position = {0.f, -200.f, 0.f};
            cam.forward = {0.f, 1.f, 0.f};
            cam.up = {0.f, 0.f, 1.f};
            cam.fovYRadians = kFovYDeg * (kPi / 180.f);
            cam.zNear = 1.f; cam.zFar = 1000.f;
            RenderSettings s;
            s.enableHiZ = false;
            s.enableBackfaceCone = false;
            s.enableGrass = false;
            std::vector<std::uint32_t> rgb;
            (void)QueryOverdrawPass(r, ctx, q, cam, s, rgb);
            return (rgb[(std::size_t(h / 2u) * w) + (w / 2u)] >> 16u) & 0xFFu;
        };

        const UINT b1 = measureB(1);
        const UINT b4 = measureB(4);
        std::printf("[calibrate] Overdraw UNORM8 B: 1-hit=%u, 4-hit=%u\n", b1, b4);
        if (b1 == 0u || b4 < 3u * b1 || b4 > 5u * b1)
            throw std::runtime_error("Unexpected overdraw calibration B values");
        return b1;
    }

    SnanAsset CloneWithAlphaThreshold(const SnanAsset& src, float thr)
    {
        SnanAsset out = src;
        for (auto& m : out.materials)
            if (m.flags & kMaterialFlagAlphaTest) m.alphaThreshold = thr;
        return out;
    }

    void UploadSingleAsset(D3D11NaniteRenderer& r, const SnanAsset& asset, bool treePlacement,
                           const std::vector<std::uint32_t>& slices, ID3D11ShaderResourceView* atlasSrv)
    {
        Scene sc;
        sc.assets.push_back(asset);
        sc.assetDiffuseSlices.push_back(slices);
        SceneInstance inst;
        inst.assetIndex = 0;
        inst.world = MakeInstanceTransform(0.f, 0.f, 0.f, 0.f, 1.f);
        inst.treePlacement = treePlacement;
        sc.instances.push_back(inst);
        std::string err;
        if (!UploadScene(r, sc, &err)) throw std::runtime_error("UploadScene failed: " + err);
        r.SetDiffuseAtlas(atlasSrv, nullptr);
    }

    GpuFrameStats RenderView(D3D11NaniteRenderer& r, const Camera& cam, float errorPx, bool swMasked,
                             std::vector<std::uint32_t>& outRgb, std::vector<float>& outZ)
    {
        RenderSettings s;
        s.reverseZ = true;
        s.enableHiZ = false;
        s.enableBackfaceCone = true;
        s.enableGrass = false;
        s.enableDistantFx = false;
        s.errorThresholdPx = errorPx;
        s.softwareRaster = swMasked;
        s.softwareRasterMasked = swMasked;
        s.forceSm5Raster = swMasked;
        s.debugMode = DebugMode::Lit;
        r.RenderFrame(cam, s);
        const auto st = r.ReadbackLastFrameStats();
        if (!st.valid || st.OverflowFlags() != 0u)
            throw std::runtime_error("Invalid frame stats or overflow flags=" + std::to_string(st.OverflowFlags()));
        if (!r.ReadbackColorRgba8(outRgb) || !r.ReadbackDepth(outZ))
            throw std::runtime_error("Readback failed");
        return st;
    }

    struct SampleRecord
    {
        std::string asset;
        float distanceM = 0.f;
        float azimuthDeg = 0.f;
        std::string rasterMode;
        float errorPx = 1.f;
        std::uint32_t renderedTris = 0;
        std::uint32_t drawnClusters = 0;
        std::uint32_t swTris = 0;
        std::uint32_t swClusters = 0;
        double avgLod = 0.0;
        std::uint32_t overflowFlags = 0;
        bool rootDrawn = false;
        ImageDiffMetrics diff;
        OverdrawMetrics effOd;
        OverdrawMetrics rawOd;
        double emptyWastePs = 0.0;
        double emptyWastePx = 0.0;
        std::uint64_t vramAssetBytes = 0;
        std::uint64_t vramGeometryBytes = 0;
        std::uint64_t vramSceneBytes = 0;
        std::uint64_t vramDiffuseBytes = 0;
        double wallMs = 0.0;
    };

    struct SummaryKey
    {
        std::string asset;
        std::string rasterMode;
        float distanceM = 0.f;
        auto operator<=>(const SummaryKey&) const = default;
    };

    struct SummaryRow
    {
        std::string asset;
        std::string rasterMode;
        float distanceM = 0.f;
        double renderedTris = 0.0;
        double drawnClusters = 0.0;
        double swTris = 0.0;
        double avgLod = 0.0;
        double iou = 0.0;
        double signedCovDelta = 0.0;
        double maeUnion = 0.0;
        double rawOd = 0.0;
        double effOd = 0.0;
        double emptyWaste = 0.0;
        double odSatPct = 0.0;
        double covPxRef = 0.0;
        std::uint64_t totalCovPxRef = 0;
        double rootDrawnPct = 0.0;
        std::uint64_t rootTris = 0;
        std::uint64_t vramAssetBytes = 0;
    };

    struct NegControlResult
    {
        std::string name;
        bool passed = false;
        std::string detail;
    };

    // Tiny helper to read summary rows from our own deterministic single-line JSON output.
    std::map<SummaryKey, SummaryRow> LoadCompareSummaries(const fs::path& path)
    {
        std::map<SummaryKey, SummaryRow> out;
        std::ifstream in(path);
        if (!in) throw std::runtime_error("Cannot open --compare JSON: " + path.string());
        auto extractStr = [](const std::string& line, const std::string& key) -> std::string {
            const std::string pat = "\"" + key + "\":\"";
            const auto p = line.find(pat);
            if (p == std::string::npos) return {};
            const auto q = line.find('"', p + pat.size());
            return q == std::string::npos ? std::string{} : line.substr(p + pat.size(), q - (p + pat.size()));
        };
        auto extractNum = [](const std::string& line, const std::string& key) -> double {
            const std::string pat = "\"" + key + "\":";
            const auto p = line.find(pat);
            if (p == std::string::npos) return 0.0;
            return std::strtod(line.c_str() + p + pat.size(), nullptr);
        };
        std::string line;
        bool inSummary = false;
        while (std::getline(in, line)) {
            if (line.find("\"summary\":[") != std::string::npos) { inSummary = true; continue; }
            if (inSummary && line.find(']') != std::string::npos && line.find('{') == std::string::npos) break;
            if (!inSummary || line.find('{') == std::string::npos) continue;
            SummaryRow r;
            r.asset = extractStr(line, "asset");
            r.rasterMode = extractStr(line, "raster_mode");
            r.distanceM = static_cast<float>(extractNum(line, "distance_m"));
            r.renderedTris = extractNum(line, "rendered_tris");
            r.drawnClusters = extractNum(line, "drawn_clusters");
            r.swTris = extractNum(line, "sw_tris");
            r.avgLod = extractNum(line, "avg_lod");
            r.iou = extractNum(line, "silhouette_iou");
            r.signedCovDelta = extractNum(line, "signed_coverage_delta");
            r.maeUnion = extractNum(line, "rgb_mae_union");
            r.rawOd = extractNum(line, "raw_overdraw_ratio");
            r.effOd = extractNum(line, "eff_overdraw_ratio");
            r.emptyWaste = extractNum(line, "empty_alpha_waste_px");
            r.odSatPct = extractNum(line, "od_saturated_pct");
            r.covPxRef = extractNum(line, "cov_px_ref");
            r.totalCovPxRef = static_cast<std::uint64_t>(extractNum(line, "total_cov_px_ref"));
            r.rootDrawnPct = extractNum(line, "root_drawn_pct");
            r.rootTris = static_cast<std::uint64_t>(extractNum(line, "root_tris"));
            r.vramAssetBytes = static_cast<std::uint64_t>(extractNum(line, "vram_asset_total_bytes"));
            out[{r.asset, r.rasterMode, r.distanceM}] = r;
        }
        return out;
    }

    int RunAtlasProbe(const Options& opt)
    {
        // Offline BC3 foliage atlas probe matching pondturtle's GH #12 methodology (strictly WARP, read-only).
        std::ifstream in(opt.atlasProbeTsv);
        if (!in) throw std::runtime_error("Failed opening --atlas-probe TSV: " + opt.atlasProbeTsv.string());
        std::map<std::string, std::set<unsigned>> cuts;
        std::vector<std::string> paths, leaves;
        std::vector<std::pair<std::string, float>> tests;
        std::map<std::string, fs::path> roots;
        for (std::string line; std::getline(in, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const auto t = line.find('\t');
            const auto u = (t == std::string::npos) ? std::string::npos : line.find('\t', t + 1);
            if (t == std::string::npos || u == std::string::npos)
                throw std::runtime_error("Malformed --atlas-probe TSV row: " + line);
            const std::string key = world::NormalizeVirtualPath(line.substr(0, t));
            const unsigned cut = static_cast<unsigned>(std::stoul(line.substr(t + 1, u - t - 1)));
            const fs::path root = fs::path(std::u8string(
                reinterpret_cast<const char8_t*>(line.data() + u + 1), line.size() - (u + 1)));
            if (!cuts.contains(key)) paths.push_back(key);
            cuts[key].insert(cut);
            leaves.push_back(key);
            tests.emplace_back(key, float(cut) / 255.f);
            roots[key] = root;
        }
        if (paths.empty()) throw std::runtime_error("Empty --atlas-probe TSV");

        world::VirtualFileSystem vfs;
        std::set<fs::path> mounted;
        for (const auto& [k, r] : roots) {
            if (mounted.insert(r).second) vfs.MountLooseRoot(r);
        }

        // Non-debug WARP device for reading source DDS mip-0 alpha bytes (zero HW GPU).
        ComPtr<ID3D11Device> dev;
        ComPtr<ID3D11DeviceContext> ctx;
        const D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
        if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &fl, 1,
                                     D3D11_SDK_VERSION, &dev, nullptr, &ctx)))
            throw std::runtime_error("Failed creating WARP device for atlas probe");

        constexpr const char* kReadAlphaHlsl =
            "Texture2D<float4> t:register(t0);RWTexture2D<uint> a:register(u0);"
            "[numthreads(8,8,1)] void main(uint3 i:SV_DispatchThreadID){"
            "uint w,h;t.GetDimensions(w,h);if(i.x<w&&i.y<h)a[i.xy]=uint(t.Load(int3(i.xy,0)).a*255.0+0.5);}";
        ComPtr<ID3DBlob> code, err;
        if (FAILED(D3DCompile(kReadAlphaHlsl, std::strlen(kReadAlphaHlsl), "probe_alpha.hlsl",
                              nullptr, nullptr, "main", "cs_5_0", 0, 0, &code, &err)))
            throw std::runtime_error("Failed compiling probe alpha shader");
        ComPtr<ID3D11ComputeShader> readCs;
        if (FAILED(dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &readCs)))
            throw std::runtime_error("Failed creating probe alpha shader");

        auto readSourceAlpha = [&](const fs::path& fullPath, unsigned& outW, unsigned& outH) {
            ComPtr<ID3D11Resource> res;
            ComPtr<ID3D11ShaderResourceView> srv;
            if (FAILED(DirectX::CreateDDSTextureFromFileEx(dev.Get(), fullPath.c_str(), 0,
                    D3D11_USAGE_IMMUTABLE, D3D11_BIND_SHADER_RESOURCE, 0, 0,
                    DirectX::DDS_LOADER_IGNORE_SRGB, &res, &srv)))
                throw std::runtime_error("Failed reading source DDS: " + fullPath.string());
            ComPtr<ID3D11Texture2D> tex;
            if (FAILED(res.As(&tex))) throw std::runtime_error("Source DDS is not Texture2D");
            D3D11_TEXTURE2D_DESC td{};
            tex->GetDesc(&td);
            outW = td.Width;
            outH = td.Height;
            D3D11_TEXTURE2D_DESC od{};
            od.Width = outW; od.Height = outH; od.MipLevels = 1; od.ArraySize = 1;
            od.Format = DXGI_FORMAT_R32_UINT; od.SampleDesc.Count = 1;
            od.Usage = D3D11_USAGE_DEFAULT; od.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
            ComPtr<ID3D11Texture2D> outTex, stage;
            ComPtr<ID3D11UnorderedAccessView> uav;
            if (FAILED(dev->CreateTexture2D(&od, nullptr, &outTex)) ||
                FAILED(dev->CreateUnorderedAccessView(outTex.Get(), nullptr, &uav)))
                throw std::runtime_error("Failed creating alpha UAV");
            od.Usage = D3D11_USAGE_STAGING; od.BindFlags = 0; od.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            if (FAILED(dev->CreateTexture2D(&od, nullptr, &stage)))
                throw std::runtime_error("Failed creating alpha staging");
            ctx->CSSetShader(readCs.Get(), nullptr, 0);
            ctx->CSSetShaderResources(0, 1, srv.GetAddressOf());
            ctx->CSSetUnorderedAccessViews(0, 1, uav.GetAddressOf(), nullptr);
            ctx->Dispatch((outW + 7u) / 8u, (outH + 7u) / 8u, 1u);
            ctx->ClearState();
            ctx->CopyResource(stage.Get(), outTex.Get());
            D3D11_MAPPED_SUBRESOURCE map{};
            if (FAILED(ctx->Map(stage.Get(), 0, D3D11_MAP_READ, 0, &map)))
                throw std::runtime_error("Failed mapping alpha staging");
            std::vector<std::uint8_t> out(std::size_t(outW) * outH);
            for (unsigned y = 0; y < outH; ++y) {
                const auto* row = reinterpret_cast<const unsigned*>(
                    static_cast<const char*>(map.pData) + std::size_t(y) * map.RowPitch);
                for (unsigned x = 0; x < outW; ++x)
                    out[std::size_t(y) * outW + x] = static_cast<std::uint8_t>(row[x]);
            }
            ctx->Unmap(stage.Get(), 0);
            return out;
        };

        auto decodeBc3Alpha = [](const std::uint8_t* p, unsigned n) {
            std::vector<pipeline::cutout::Texel> out(std::size_t(n) * n);
            for (unsigned y = 0; y < n; y += 4)
                for (unsigned x = 0; x < n; x += 4, p += 16) {
                    unsigned a[8]{p[0], p[1], 0, 0, 0, 0, 0, 255};
                    const unsigned d = a[0] > a[1] ? 7u : 5u;
                    for (unsigned i = 1; i < d; ++i)
                        a[i + 1] = ((d - i) * a[0] + i * a[1] + d / 2u) / d;
                    std::uint64_t bits = 0;
                    std::memcpy(&bits, p + 2, 6);
                    for (unsigned j = 0; j < 16; ++j, bits >>= 3)
                        out[std::size_t(y + j / 4) * n + (x + j % 4)][3] = static_cast<std::uint8_t>(a[bits & 7u]);
                }
            return out;
        };

        // Pre-read source mip-0 alphas once across both 256 and 512 presets.
        struct SourceAlpha { unsigned w{}, h{}; std::vector<std::uint8_t> alpha; };
        std::map<std::string, SourceAlpha> srcCache;
        for (const auto& k : paths) {
            SourceAlpha sa;
            const fs::path full = roots.at(k) / fs::path(std::u8string(
                reinterpret_cast<const char8_t*>(k.data()), k.size()));
            sa.alpha = readSourceAlpha(full, sa.w, sa.h);
            srcCache.emplace(k, std::move(sa));
        }

        std::ofstream tsv;
        if (!opt.atlasProbeOut.empty()) {
            if (!opt.atlasProbeOut.parent_path().empty())
                fs::create_directories(opt.atlasProbeOut.parent_path());
            tsv.open(opt.atlasProbeOut, std::ios::trunc);
            tsv << "path\tcutoff\tw\th\tpreset\tmip\toriginal\tbaked\tintersection\tarea_ratio\trecall\tiou\tfilt_ratio\n";
        }

        auto median = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            const std::size_t m = v.size() / 2;
            return (v.size() & 1u) ? v[m] : 0.5 * (v[m - 1] + v[m]);
        };

        std::printf("[atlas-probe] %zu sheets, %zu leaf uses, threads=%u\n",
                    paths.size(), leaves.size(), opt.probeThreads);
        for (unsigned size : {256u, 512u}) {
            pipeline::AtlasOptions aopt;
            aopt.sliceSize = size;
            aopt.maxSlices = 4096u;
            aopt.format = pipeline::AtlasFormat::BC3;
            aopt.diffuseTests = tests;
            aopt.foliageUses = leaves;
            aopt.threads = opt.probeThreads;
            const auto t0 = std::chrono::steady_clock::now();
            const auto atlas = pipeline::BakeDistantTextureAtlas(vfs, paths, aopt);
            const double bakeMs = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            const std::size_t stride = atlas.pixels.size() / atlas.paths.size();

            struct Bucket { std::vector<double> ar, rec, iou, filtAr; };
            std::map<unsigned, Bucket> byMip;

            for (const auto& k : paths) {
                const auto slot = atlas.FindSlice(k);
                if (slot == 0 || slot >= atlas.paths.size())
                    throw std::runtime_error("Atlas probe slice missing for " + k);
                const auto& sa = srcCache.at(k);
                const auto* p = atlas.pixels.data() + slot * stride;
                for (unsigned n = size; n >= 32u; p += std::size_t(n) * n, n /= 2u) {
                    if (n != size && n != 64u && n != 32u) continue;
                    const auto mip = decodeBc3Alpha(p, n);
                    for (unsigned cut : cuts.at(k)) {
                        std::size_t orig = 0, common = 0, visible = 0;
                        for (const auto& tx : mip) visible += tx[3] >= cut;
                        for (unsigned y = 0; y < sa.h; ++y) {
                            const unsigned my = (y * n) / sa.h;
                            const std::uint8_t* srow = sa.alpha.data() + std::size_t(y) * sa.w;
                            for (unsigned x = 0; x < sa.w; ++x)
                                if (srow[x] >= cut) {
                                    ++orig;
                                    common += mip[std::size_t(my) * n + (x * n) / sa.w][3] >= cut;
                                }
                        }
                        if (!orig) continue;
                        const double totalSrc = double(sa.w) * double(sa.h);
                        const double base = double(orig) / totalSrc;
                        const double area = double(visible) / (double(n) * double(n));
                        const double isect = double(common) / totalSrc;
                        const double ar = area / base;
                        const double rec = isect / base;
                        const double iou = isect / (base + area - isect);
                        const double filtAr = pipeline::cutout::filteredCoverage(mip, n, float(cut)) / base;
                        auto& b = byMip[n];
                        b.ar.push_back(ar);
                        b.rec.push_back(rec);
                        b.iou.push_back(iou);
                        b.filtAr.push_back(filtAr);
                        if (tsv.is_open()) {
                            tsv << k << '\t' << cut << '\t' << sa.w << '\t' << sa.h << '\t'
                                << size << '\t' << n << '\t' << base << '\t' << area << '\t'
                                << isect << '\t' << ar << '\t' << rec << '\t' << iou << '\t' << filtAr << '\n';
                        }
                    }
                }
            }
            std::printf("=== Preset %u (slices=%zu, bake=%.1f ms) ===\n",
                        size, atlas.paths.size() - 1, bakeMs);
            for (unsigned n : {size, 64u, 32u}) {
                const auto& b = byMip[n];
                std::printf("  mip=%3u (n=%zu): med_area_ratio=%.3f | med_recall=%5.1f%% | med_iou=%.3f | med_filt_ratio=%.3f | min_ar=%.3f | max_ar=%.3f\n",
                            n, b.ar.size(), median(b.ar), median(b.rec) * 100.0, median(b.iou), median(b.filtAr),
                            b.ar.empty() ? 0.0 : *std::min_element(b.ar.begin(), b.ar.end()),
                            b.ar.empty() ? 0.0 : *std::max_element(b.ar.begin(), b.ar.end()));
            }
        }
        return 0;
    }

    int Run(int argc, char** argv)
    {
        const Options opt = ParseArgs(argc, argv);
        if (!opt.atlasProbeTsv.empty())
            return RunAtlasProbe(opt);
        fs::create_directories(opt.outDir);

        world::VirtualFileSystem vfs;
        for (const char* rootName : kLooseRoots) {
            const fs::path root = opt.modsRoot / rootName;
            if (!fs::is_directory(root))
                throw std::runtime_error("Missing LoreRim loose mod root: " + root.string());
            vfs.MountLooseRoot(root);
        }

        std::set<std::string> filter;
        if (opt.assetsArg != "all") {
            for (auto& s : SplitCsv(opt.assetsArg)) filter.insert(s);
        }
        std::vector<AssetSpec> selected;
        for (const auto& spec : kLoreRimAssets) {
            if (filter.empty() || filter.count(spec.name)) selected.push_back(spec);
        }
        if (selected.empty()) throw std::runtime_error("No assets selected for --assets=" + opt.assetsArg);

        RendererConfig cfg;
        cfg.width = opt.width;
        cfg.height = opt.height;
        cfg.enableDebugLayer = false;
        cfg.enableTimestamps = false;
        cfg.collectGrassStats = false;
        cfg.chunkCapacity = 65536u;
        cfg.candidateCapacity = 65536u;
        cfg.survivorCapacity = 65536u;
        cfg.visibleTriangleCapacity = 4u << 20;

        D3D11NaniteRenderer renderer;
        std::string err;
        if (!renderer.Initialize(cfg, &err))
            throw std::runtime_error("Renderer Initialize failed: " + err);
        renderer.SetMaterialDetail(false, false, 0u);

        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC adesc{};
        if (FAILED(renderer.Device()->QueryInterface(IID_PPV_ARGS(&dxgi))) ||
            FAILED(dxgi->GetAdapter(&adapter)) ||
            FAILED(adapter->GetDesc(&adesc)))
            throw std::runtime_error("Failed querying adapter desc");
        if (adesc.VendorId != 0x1414u || adesc.DeviceId != 0x8cu)
            throw std::runtime_error("Non-WARP adapter detected; aborting immediately!");

        BlitPipeline blit;
        if (!blit.Init(renderer.Device()))
            throw std::runtime_error("Failed initializing DDS blit pipeline");

        D3D11_QUERY_DESC qd{D3D11_QUERY_PIPELINE_STATISTICS, 0};
        ComPtr<ID3D11Query> psQuery;
        if (FAILED(renderer.Device()->CreateQuery(&qd, &psQuery)))
            throw std::runtime_error("Failed creating D3D11_QUERY_PIPELINE_STATISTICS");

        const UINT deltaB = CalibrateOverdrawDeltaB(renderer, renderer.Context(), psQuery.Get(), opt.width, opt.height);

        std::vector<std::string> rasterModes;
        if (opt.raster == RasterMode::Hw || opt.raster == RasterMode::Both) rasterModes.push_back("hw");
        if (opt.raster == RasterMode::SwMasked || opt.raster == RasterMode::Both) rasterModes.push_back("sw-masked");

        struct AssetReport
        {
            AssetSpec spec;
            StaticAssetMetrics stat;
            std::uint32_t lod0LeafTris = 0;
            std::vector<TexInfo> textures;
        };

        std::vector<AssetReport> assetReports;
        std::vector<SampleRecord> samples;
        std::vector<NegControlResult> negControls;

        const auto benchStart = std::chrono::steady_clock::now();

        for (const auto& spec : selected) {
            const fs::path nifPath = opt.modsRoot / spec.relNifPath;
            if (!fs::is_regular_file(nifPath))
                throw std::runtime_error("Missing NIF: " + nifPath.string());

            NifLoadOptions nopts;
            nopts.skipSkinned = false; // critical for Fabled Forests / HLT NiSwitchNode child 0
            nopts.skipHidden = true;
            nopts.skipEditorMarkers = true;
            nopts.skipCollision = true;
            nopts.skipAlphaBlendedOnly = true;

            std::vector<RawSubmeshInput> subs;
            std::uint64_t sourceHash = 0;
            if (!LoadNif(nifPath, nopts, subs, sourceHash, &err))
                throw std::runtime_error(std::string("LoadNif failed for ") + spec.name + ": " + err);
            for (auto& sub : subs)
                for (auto& v : sub.vertices)
                    for (float& uv : v.uv)
                        if (!std::isfinite(uv)) uv = 0.f;

            std::vector<SnanMaterialRecord> rawMaterials;
            rawMaterials.reserve(subs.size());
            for (const auto& sub : subs) rawMaterials.push_back(sub.material);
            const BuiltAtlas atlas = BuildPerAssetAtlas(renderer.Device(), renderer.Context(), blit, vfs, rawMaterials, opt.atlasSize);
            const bool needMasks = opt.foliageMode != FoliageLodMode::None || opt.trimEmpty;
            AlphaMaskCache alphaCache;
            FoliageAlphaProvider alphaProv{};
            if (needMasks) {
                alphaCache = ReadbackAlphaMasks(renderer.Device(), renderer.Context(), atlas, opt.atlasSize, rawMaterials);
                alphaProv = {&AlphaMaskCache::Lookup, &alphaCache};
            }

            // Build un-trimmed default LOD0 ground truth FIRST and recompute its tight AABB strictly from
            // remaining LOD0 clusters so every candidate config shares the exact same camera (H-1 fix).
            DagBuildConfig refCfg;
            refCfg.foliageBorderDilation = spec.treePlacement;
            SnanAsset lod0;
            if (!BuildSnanAsset(subs, refCfg, lod0, &err))
                throw std::runtime_error(std::string("LOD0 BuildSnanAsset failed for ") + spec.name + ": " + err);
            snan::reference::KeepOriginalClusters(lod0);
            lod0.aabbMin[0] = lod0.aabbMin[1] = lod0.aabbMin[2] = std::numeric_limits<float>::max();
            lod0.aabbMax[0] = lod0.aabbMax[1] = lod0.aabbMax[2] = std::numeric_limits<float>::lowest();
            for (const auto& c : lod0.clusters) {
                const std::uint16_t vc = UnpackClusterVertexCount(c.packedCounts);
                for (std::uint16_t k = 0; k < vc; ++k) {
                    const auto& p = lod0.vertices[c.vertexOffset + k].pos;
                    for (int ax = 0; ax < 3; ++ax) {
                        lod0.aabbMin[ax] = std::min(lod0.aabbMin[ax], p[ax]);
                        lod0.aabbMax[ax] = std::max(lod0.aabbMax[ax], p[ax]);
                    }
                }
            }

            DagBuildConfig dcfg;
            dcfg.foliageBorderDilation = spec.treePlacement;
            dcfg.foliageLodMode = opt.foliageMode;
            dcfg.foliageTrimEmptyCards = opt.trimEmpty;
            dcfg.foliageCardScaleMax = opt.cardScaleMax;
            dcfg.foliageRootTriTarget = opt.rootTriTarget;
            SnanAsset asset;
            if (!BuildSnanAsset(subs, dcfg, asset, &err, needMasks ? &alphaProv : nullptr))
                throw std::runtime_error(std::string("BuildSnanAsset failed for ") + spec.name + ": " + err);
            SnanAsset rawAsset = CloneWithAlphaThreshold(asset, 0.f);
            const StaticAssetMetrics stat = MeasureStaticAsset(asset);
            std::uint32_t lod0Tris = 0;
            for (const auto& c : lod0.clusters) lod0Tris += UnpackClusterTriangleCount(c.packedCounts);
            assetReports.push_back({spec, stat, lod0Tris, atlas.textures});

            const float projHalfH = (float(opt.height) * 0.5f) / std::tan(kFovYDeg * 0.5f * (kPi / 180.f));
            const float switchM = (stat.leafRootSwitchError > 0.f)
                ? (stat.leafRootSwitchError * projHalfH / (std::max(opt.errorPx, 0.01f) * kUnitsPerMeter) +
                   stat.leafRootRadius / kUnitsPerMeter)
                : 0.f;
            std::printf("[asset] %-18s leaf=%5u total=%6u root=%4u (leaf=%3u, %2u cl, sw=%.0fm) cl=%4u grp=%3u lods=%u vram=%.2f MiB tex=%zu\n",
                spec.name, stat.leafTris, stat.totalTris, stat.rootTris, stat.leafRootTris, stat.rootClusters, switchM,
                stat.clusters, stat.groups, stat.lodLevels, double(stat.vramTotalBytes) / (1024.0 * 1024.0),
                atlas.textures.size());
            for (const auto& t : atlas.textures)
                std::printf("        slice %u: %ux%u (%u mips) %s  %s\n", t.slice, t.width, t.height, t.mips, t.format.c_str(), t.path.c_str());

            for (float distM : opt.distancesM) {
                for (float azDeg : opt.azimuthsDeg) {
                    const Camera cam = MakeOrbitCamera(lod0, distM, azDeg);

                    // 1) Exact LOD0 ground truth (HW).
                    UploadSingleAsset(renderer, lod0, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                    std::vector<std::uint32_t> refRgb;
                    std::vector<float> refZ;
                    (void)RenderView(renderer, cam, 1.0f, false, refRgb, refZ);

                    // 2) Effective & raw overdraw on baseline DAG cut (HW).
                    UploadSingleAsset(renderer, asset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                    std::vector<std::uint32_t> baseHwRgb, effOdRgb, rawOdRgb;
                    std::vector<float> baseHwZ;
                    RenderSettings odSettings;
                    odSettings.reverseZ = true;
                    odSettings.enableHiZ = false;
                    odSettings.enableBackfaceCone = true;
                    odSettings.enableGrass = false;
                    odSettings.enableDistantFx = false;
                    odSettings.errorThresholdPx = opt.errorPx;
                    (void)RenderView(renderer, cam, opt.errorPx, false, baseHwRgb, baseHwZ);
                    const std::uint64_t psEff = QueryOverdrawPass(renderer, renderer.Context(), psQuery.Get(), cam, odSettings, effOdRgb);
                    const OverdrawMetrics effOd = AnalyzeOverdraw(effOdRgb, baseHwZ, deltaB, psEff);

                    UploadSingleAsset(renderer, rawAsset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                    const std::uint64_t psRaw = QueryOverdrawPass(renderer, renderer.Context(), psQuery.Get(), cam, odSettings, rawOdRgb);
                    const OverdrawMetrics rawOd = AnalyzeOverdraw(rawOdRgb, baseHwZ, deltaB, psRaw);

                    // 3) Evaluate requested raster modes.
                    UploadSingleAsset(renderer, asset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                    const VideoMemoryUse vmem = renderer.MeasureVideoMemory();
                    for (const auto& mode : rasterModes) {
                        const bool swMasked = (mode == "sw-masked");
                        std::vector<std::uint32_t> testRgb;
                        std::vector<float> testZ;
                        const auto t0 = std::chrono::steady_clock::now();
                        const auto st = RenderView(renderer, cam, opt.errorPx, swMasked, testRgb, testZ);
                        const double wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                        SampleRecord rec;
                        rec.asset = spec.name;
                        rec.distanceM = distM;
                        rec.azimuthDeg = azDeg;
                        rec.rasterMode = mode;
                        rec.errorPx = opt.errorPx;
                        rec.renderedTris = st.VisibleTriangles();
                        rec.drawnClusters = st.DrawnClusters();
                        rec.swTris = st.raw[kStatSoftwareTriangles];
                        rec.swClusters = st.raw[kStatSoftwareClusters];
                        rec.avgLod = st.AverageLodLevel();
                        rec.overflowFlags = st.OverflowFlags();
                        rec.rootDrawn = (rec.renderedTris == stat.rootTris && rec.drawnClusters == stat.rootClusters);
                        rec.diff = CompareImages(refRgb, refZ, testRgb, testZ);
                        rec.effOd = effOd;
                        rec.rawOd = rawOd;
                        rec.emptyWastePs = effOd.psInvocations ? double(rawOd.psInvocations) / double(effOd.psInvocations) : 0.0;
                        rec.emptyWastePx = effOd.pixelSum ? double(rawOd.pixelSum) / double(effOd.pixelSum) : 0.0;
                        rec.vramAssetBytes = stat.vramTotalBytes;
                        rec.vramGeometryBytes = vmem.geometry;
                        rec.vramSceneBytes = vmem.scene;
                        rec.vramDiffuseBytes = vmem.diffuse;
                        rec.wallMs = wallMs;
                        samples.push_back(std::move(rec));
                    }
                }
            }

            // Negative controls triggered on Pine01 and WinterAspenSnow01.
            if (opt.negativeControls && std::string_view(spec.name) == "Pine01") {
                const Camera cam80 = MakeOrbitCamera(lod0, 80.f, 0.f);
                UploadSingleAsset(renderer, lod0, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                std::vector<std::uint32_t> refRgb, outRgb, odRgb;
                std::vector<float> refZ, outZ;
                (void)RenderView(renderer, cam80, 1.0f, false, refRgb, refZ);

                // NC1: Aggressive unpreserved simplification (no foliage flag, no border dilation, ratio 0.25, err=16px).
                auto nc1Subs = subs;
                for (auto& sub : nc1Subs) sub.material.flags &= ~kMaterialFlagFoliage;
                DagBuildConfig nc1Cfg;
                nc1Cfg.foliageBorderDilation = false;
                nc1Cfg.simplifyRatio = 0.25f;
                SnanAsset nc1Asset;
                if (!BuildSnanAsset(nc1Subs, nc1Cfg, nc1Asset, &err))
                    throw std::runtime_error("NC1 BuildSnanAsset failed: " + err);
                UploadSingleAsset(renderer, nc1Asset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                (void)RenderView(renderer, cam80, 16.0f, false, outRgb, outZ);
                const auto nc1Diff = CompareImages(refRgb, refZ, outRgb, outZ);
                const bool nc1Pass = nc1Diff.iou < 0.85 && nc1Diff.maeUnion > 0.03;
                char buf[256];
                std::snprintf(buf, sizeof(buf), "iou=%.4f dCov=%.2f%% maeUnion=%.4f (req iou<0.85 & mae>0.03)",
                              nc1Diff.iou, nc1Diff.signedCovDelta * 100.0, nc1Diff.maeUnion);
                negControls.push_back({"NC1_CrownThinning_Pine01_80m", nc1Pass, buf});

                // NC2: Monotonic LOD cut (err=64px vs err=0px).
                UploadSingleAsset(renderer, asset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                std::vector<std::uint32_t> rgb0, rgb64;
                std::vector<float> z0, z64;
                const auto st0 = RenderView(renderer, cam80, 0.0f, false, rgb0, z0);
                const auto st64 = RenderView(renderer, cam80, 64.0f, false, rgb64, z64);
                const auto d0 = CompareImages(refRgb, refZ, rgb0, z0);
                const auto d64 = CompareImages(refRgb, refZ, rgb64, z64);
                const bool nc2Pass = st64.VisibleTriangles() * 2u < st0.VisibleTriangles() &&
                                     st64.AverageLodLevel() > st0.AverageLodLevel() &&
                                     d64.maeUnion > d0.maeUnion;
                std::snprintf(buf, sizeof(buf), "tris 0=%u 64=%u | avgLod 0=%.2f 64=%.2f | mae 0=%.4f 64=%.4f",
                              st0.VisibleTriangles(), st64.VisibleTriangles(),
                              st0.AverageLodLevel(), st64.AverageLodLevel(), d0.maeUnion, d64.maeUnion);
                negControls.push_back({"NC2_MonotonicLodCut_Pine01_80m", nc2Pass, buf});

                // NC4: Wrong threshold (alphaThreshold=0 -> solid cards; eff OD matches raw OD).
                UploadSingleAsset(renderer, rawAsset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                (void)RenderView(renderer, cam80, opt.errorPx, false, outRgb, outZ);
                const auto nc4Diff = CompareImages(refRgb, refZ, outRgb, outZ);
                RenderSettings odS;
                odS.reverseZ = true; odS.enableHiZ = false; odS.enableGrass = false; odS.enableDistantFx = false; odS.errorThresholdPx = opt.errorPx;
                const std::uint64_t psNc4 = QueryOverdrawPass(renderer, renderer.Context(), psQuery.Get(), cam80, odS, odRgb);
                const OverdrawMetrics nc4Eff = AnalyzeOverdraw(odRgb, outZ, deltaB, psNc4);
                UploadSingleAsset(renderer, asset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                std::vector<float> baseZ;
                std::vector<std::uint32_t> baseRgb, baseOdRgb;
                (void)RenderView(renderer, cam80, opt.errorPx, false, baseRgb, baseZ);
                const std::uint64_t psBaseEff = QueryOverdrawPass(renderer, renderer.Context(), psQuery.Get(), cam80, odS, baseOdRgb);
                const OverdrawMetrics baseEff = AnalyzeOverdraw(baseOdRgb, baseZ, deltaB, psBaseEff);
                const double wasteSolid = baseEff.pixelSum ? double(nc4Eff.pixelSum) / double(baseEff.pixelSum) : 0.0;
                const bool nc4Pass = nc4Diff.signedCovDelta > 0.20 && wasteSolid > 1.5;
                std::snprintf(buf, sizeof(buf), "dCov=%+.2f%% pxSolid=%llu pxAlpha=%llu ratio=%.2fx psSolid=%llu psAlpha=%llu effOdSolid=%.2f",
                              nc4Diff.signedCovDelta * 100.0,
                              static_cast<unsigned long long>(nc4Eff.pixelSum), static_cast<unsigned long long>(baseEff.pixelSum),
                              wasteSolid,
                              static_cast<unsigned long long>(psNc4), static_cast<unsigned long long>(psBaseEff),
                              nc4Eff.ratioVsSurviving);
                negControls.push_back({"NC4_SolidCardDiscard_Pine01_80m", nc4Pass, buf});

                // NC5: HW vs SW_MASKED parity smoke on real LoreRim tree at 350 m.
                const Camera cam350 = MakeOrbitCamera(lod0, 350.f, 0.f);
                UploadSingleAsset(renderer, asset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                std::vector<std::uint32_t> hwRgb, swRgb;
                std::vector<float> hwZ, swZ;
                const auto stHw = RenderView(renderer, cam350, opt.errorPx, false, hwRgb, hwZ);
                const auto stSw = RenderView(renderer, cam350, opt.errorPx, true, swRgb, swZ);
                const auto nc5Diff = CompareImages(hwRgb, hwZ, swRgb, swZ);
                const bool nc5Pass = stSw.raw[kStatSoftwareTriangles] > 0u && stSw.OverflowFlags() == 0u &&
                                     nc5Diff.iou > 0.99 && nc5Diff.maeUnion < 0.01;
                std::snprintf(buf, sizeof(buf), "hwTris=%u swTris=%u swCl=%u iou=%.5f maeUnion=%.5f ovf=%u",
                              stHw.VisibleTriangles(), stSw.raw[kStatSoftwareTriangles], stSw.raw[kStatSoftwareClusters],
                              nc5Diff.iou, nc5Diff.maeUnion, stSw.OverflowFlags());
                negControls.push_back({"NC5_HwVsSwMasked_Pine01_350m", nc5Pass, buf});

                // NC3: Mip-cliff detector on Pine01 at 180 m (zero alpha from dst mip 4 upward).
                const Camera cam180 = MakeOrbitCamera(lod0, 180.f, 0.f);
                UploadSingleAsset(renderer, asset, spec.treePlacement, atlas.materialSlices, atlas.srv.Get());
                std::vector<std::uint32_t> okRgb, badRgb;
                std::vector<float> okZ, badZ;
                (void)RenderView(renderer, cam180, opt.errorPx, false, okRgb, okZ);

                const BuiltAtlas badAtlas = BuildPerAssetAtlas(renderer.Device(), renderer.Context(), blit, vfs, asset.materials, opt.atlasSize, 4);
                UploadSingleAsset(renderer, asset, spec.treePlacement, badAtlas.materialSlices, badAtlas.srv.Get());
                (void)RenderView(renderer, cam180, opt.errorPx, false, badRgb, badZ);
                const auto nc3Diff = CompareImages(okRgb, okZ, badRgb, badZ);
                const bool nc3Pass = nc3Diff.signedCovDelta < -0.25;
                std::snprintf(buf, sizeof(buf), "dCov=%+.2f%% iou=%.4f maeUnion=%.4f (req dCov<-25%%)",
                              nc3Diff.signedCovDelta * 100.0, nc3Diff.iou, nc3Diff.maeUnion);
                negControls.push_back({"NC3_ZeroedMip4Alpha_Pine01_180m", nc3Pass, buf});
            }
        }

        if (opt.negativeControls && negControls.empty())
            throw std::runtime_error("--negative-controls requested, but no controls ran (include Pine01 in --assets)");

        const double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - benchStart).count();

        // Aggregate summary rows across azimuths (pooling IoU & coverage counts across azimuths, H-3 fix).
        std::map<SummaryKey, std::vector<const SampleRecord*>> buckets;
        for (const auto& s : samples) buckets[{s.asset, s.rasterMode, s.distanceM}].push_back(&s);
        std::unordered_map<std::string, StaticAssetMetrics> statByName;
        for (const auto& ar : assetReports) statByName[ar.spec.name] = ar.stat;

        std::vector<SummaryRow> summaryRows;
        for (const auto& [key, list] : buckets) {
            SummaryRow r;
            r.asset = key.asset;
            r.rasterMode = key.rasterMode;
            r.distanceM = key.distanceM;
            const double inv = 1.0 / double(list.size());
            std::uint64_t sumInter = 0, sumUni = 0, sumCovRef = 0, sumCovTest = 0;
            for (const auto* s : list) {
                r.renderedTris += s->renderedTris * inv;
                r.drawnClusters += s->drawnClusters * inv;
                r.swTris += s->swTris * inv;
                r.avgLod += s->avgLod * inv;
                sumInter += s->diff.interPx;
                sumUni += s->diff.uniPx;
                sumCovRef += s->diff.covRef;
                sumCovTest += s->diff.covTest;
                r.maeUnion += s->diff.maeUnion * inv;
                r.rawOd += s->rawOd.ratioVsSurviving * inv;
                r.effOd += s->effOd.ratioVsSurviving * inv;
                r.emptyWaste += s->emptyWastePx * inv;
                r.odSatPct += std::max(s->rawOd.saturatedPct, s->effOd.saturatedPct) * inv;
                r.rootDrawnPct += (s->rootDrawn ? 100.0 : 0.0) * inv;
                r.vramAssetBytes = s->vramAssetBytes;
            }
            r.iou = sumUni ? double(sumInter) / double(sumUni) : 1.0;
            r.signedCovDelta = sumCovRef ? (double(sumCovTest) - double(sumCovRef)) / double(sumCovRef) : 0.0;
            r.covPxRef = double(sumCovRef) * inv;
            r.totalCovPxRef = sumCovRef;
            r.rootTris = statByName[key.asset].rootTris;
            summaryRows.push_back(std::move(r));
        }

        // Write JSON report.
        const std::string resTag = std::to_string(opt.width) + "x" + std::to_string(opt.height);
        const fs::path jsonPath = opt.outDir / (opt.label + "_" + resTag + ".json");
        {
            std::ofstream jf(jsonPath, std::ios::trunc);
            if (!jf) throw std::runtime_error("Failed opening JSON output: " + jsonPath.string());
            jf << "{\n";
            jf << "  \"schema_version\":1,\n";
            jf << "  \"label\":\"" << JsonEscape(opt.label) << "\",\n";
            jf << "  \"timestamp_utc\":\"" << UtcNowIso() << "\",\n";
            jf << "  \"is_warp\":true,\n";
            jf << "  \"debug_layer\":false,\n";
            jf << "  \"resolution\":\"" << resTag << "\",\n";
            jf << "  \"atlas_size\":" << opt.atlasSize << ",\n";
            jf << "  \"foliage_mode\":\"" << FoliageModeName(opt.foliageMode) << "\",\n";
            jf << "  \"trim_empty\":" << (opt.trimEmpty ? "true" : "false") << ",\n";
            jf << "  \"card_scale_max\":" << opt.cardScaleMax << ",\n";
            jf << "  \"root_tri_target\":" << opt.rootTriTarget << ",\n";
            jf << "  \"error_px\":" << opt.errorPx << ",\n";
            jf << "  \"fov_y_deg\":" << kFovYDeg << ",\n";
            jf << "  \"units_per_meter\":" << kUnitsPerMeter << ",\n";
            jf << "  \"overdraw_delta_b\":" << deltaB << ",\n";
            jf << "  \"wall_seconds\":" << totalSec << ",\n";
            jf << "  \"assets\":[\n";
            for (std::size_t i = 0; i < assetReports.size(); ++i) {
                const auto& ar = assetReports[i];
                const auto& st = ar.stat;
                jf << "    {\"name\":\"" << JsonEscape(ar.spec.name)
                   << "\",\"nif\":\"" << JsonEscape(ar.spec.relNifPath)
                   << "\",\"tree\":" << (ar.spec.treePlacement ? "true" : "false")
                   << ",\"lod0_leaf_tris\":" << ar.lod0LeafTris
                   << ",\"leaf_tris\":" << st.leafTris
                   << ",\"total_tris\":" << st.totalTris
                   << ",\"root_clusters\":" << st.rootClusters
                   << ",\"root_tris\":" << st.rootTris
                   << ",\"leaf_root_tris\":" << st.leafRootTris
                   << ",\"leaf_root_switch_error\":" << st.leafRootSwitchError
                   << ",\"clusters\":" << st.clusters
                   << ",\"groups\":" << st.groups
                   << ",\"vertices\":" << st.vertices
                   << ",\"lod_levels\":" << st.lodLevels
                   << ",\"vram_asset_total_bytes\":" << st.vramTotalBytes
                   << ",\"tex_count\":" << ar.textures.size()
                   << "}" << (i + 1 < assetReports.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
            jf << "  \"samples\":[\n";
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const auto& s = samples[i];
                jf << "    {\"asset\":\"" << JsonEscape(s.asset)
                   << "\",\"distance_m\":" << s.distanceM
                   << ",\"azimuth_deg\":" << s.azimuthDeg
                   << ",\"raster_mode\":\"" << JsonEscape(s.rasterMode)
                   << "\",\"rendered_tris\":" << s.renderedTris
                   << ",\"drawn_clusters\":" << s.drawnClusters
                   << ",\"sw_tris\":" << s.swTris
                   << ",\"sw_clusters\":" << s.swClusters
                   << ",\"avg_lod\":" << s.avgLod
                   << ",\"overflow_flags\":" << s.overflowFlags
                   << ",\"cov_px_ref\":" << s.diff.covRef
                   << ",\"cov_px_test\":" << s.diff.covTest
                   << ",\"silhouette_iou\":" << s.diff.iou
                   << ",\"signed_coverage_delta\":" << s.diff.signedCovDelta
                   << ",\"rgb_mae_full\":" << s.diff.maeFull
                   << ",\"rgb_mae_union\":" << s.diff.maeUnion
                   << ",\"rgb_mae_intersect\":" << s.diff.maeIntersect
                   << ",\"eff_overdraw_ratio\":" << s.effOd.ratioVsSurviving
                   << ",\"raw_overdraw_ratio\":" << s.rawOd.ratioVsSurviving
                   << ",\"eff_od_p90\":" << s.effOd.p90
                   << ",\"raw_od_p90\":" << s.rawOd.p90
                   << ",\"eff_sat_pct\":" << s.effOd.saturatedPct
                   << ",\"raw_sat_pct\":" << s.rawOd.saturatedPct
                   << ",\"ps_inv_eff\":" << s.effOd.psInvocations
                   << ",\"ps_inv_raw\":" << s.rawOd.psInvocations
                   << ",\"empty_alpha_waste_ps\":" << s.emptyWastePs
                   << ",\"empty_alpha_waste_px\":" << s.emptyWastePx
                   << ",\"vram_asset_total_bytes\":" << s.vramAssetBytes
                   << ",\"vram_geometry_bytes\":" << s.vramGeometryBytes
                   << ",\"vram_scene_bytes\":" << s.vramSceneBytes
                   << ",\"vram_diffuse_bytes\":" << s.vramDiffuseBytes
                   << ",\"wall_ms\":" << s.wallMs
                   << "}" << (i + 1 < samples.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
            jf << "  \"summary\":[\n";
            for (std::size_t i = 0; i < summaryRows.size(); ++i) {
                const auto& r = summaryRows[i];
                jf << "    {\"asset\":\"" << JsonEscape(r.asset)
                   << "\",\"raster_mode\":\"" << JsonEscape(r.rasterMode)
                   << "\",\"distance_m\":" << r.distanceM
                   << ",\"rendered_tris\":" << r.renderedTris
                   << ",\"drawn_clusters\":" << r.drawnClusters
                   << ",\"sw_tris\":" << r.swTris
                   << ",\"avg_lod\":" << r.avgLod
                   << ",\"silhouette_iou\":" << r.iou
                   << ",\"signed_coverage_delta\":" << r.signedCovDelta
                   << ",\"rgb_mae_union\":" << r.maeUnion
                   << ",\"raw_overdraw_ratio\":" << r.rawOd
                   << ",\"eff_overdraw_ratio\":" << r.effOd
                   << ",\"empty_alpha_waste_px\":" << r.emptyWaste
                   << ",\"od_saturated_pct\":" << r.odSatPct
                   << ",\"cov_px_ref\":" << r.covPxRef
                   << ",\"total_cov_px_ref\":" << r.totalCovPxRef
                   << ",\"root_drawn_pct\":" << r.rootDrawnPct
                   << ",\"root_tris\":" << r.rootTris
                   << ",\"vram_asset_total_bytes\":" << r.vramAssetBytes
                   << "}" << (i + 1 < summaryRows.size() ? "," : "") << "\n";
            }
            jf << "  ],\n";
            jf << "  \"negative_controls\":[\n";
            for (std::size_t i = 0; i < negControls.size(); ++i) {
                const auto& nc = negControls[i];
                jf << "    {\"name\":\"" << JsonEscape(nc.name)
                   << "\",\"passed\":" << (nc.passed ? "true" : "false")
                   << ",\"detail\":\"" << JsonEscape(nc.detail)
                   << "\"}" << (i + 1 < negControls.size() ? "," : "") << "\n";
            }
            jf << "  ]\n";
            jf << "}\n";
        }

        // Write Markdown report.
        const fs::path mdPath = opt.outDir / ("BENCHMARK_" + opt.label + ".md");
        {
            std::ofstream mf(mdPath, std::ios::trunc);
            if (!mf) throw std::runtime_error("Failed opening Markdown output: " + mdPath.string());
            mf << "# Foliage WARP Benchmark — `" << opt.label << "`\n\n";
            mf << "- **Adapter:** Non-debug D3D11 WARP (`0x1414:0x008c`), `resolution=" << resTag
               << "`, `atlas_size=" << opt.atlasSize << "`, `foliage_mode=" << FoliageModeName(opt.foliageMode)
               << "`, `trim_empty=" << (opt.trimEmpty ? "true" : "false")
               << "`, `error_px=" << opt.errorPx
               << "`, `overdraw_delta_b=" << deltaB << "`, `wall_s=" << totalSec << "`\n";
            mf << "- **JSON:** `" << jsonPath.filename().string() << "`\n\n";

            mf << "## Static Asset & Root Floor\n\n";
            mf << "| Asset | Tree | Leaf Tris | Total Tris | Root Tris (Leaf/Tot, Cl) | RootSw (m) | Clusters | Groups | LODs | VRAM MiB | Source Textures |\n";
            mf << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n";
            const float projHalfH = (float(opt.height) * 0.5f) / std::tan(kFovYDeg * 0.5f * (kPi / 180.f));
            for (const auto& ar : assetReports) {
                const auto& st = ar.stat;
                const float switchM = (st.leafRootSwitchError > 0.f)
                    ? (st.leafRootSwitchError * projHalfH / (std::max(opt.errorPx, 0.01f) * kUnitsPerMeter) +
                       st.leafRootRadius / kUnitsPerMeter)
                    : 0.f;
                mf << "| **" << ar.spec.name << "** | " << (ar.spec.treePlacement ? "yes" : "no")
                   << " | " << st.leafTris << " | " << st.totalTris
                   << " | " << st.leafRootTris << "/" << st.rootTris << " (" << st.rootClusters << ")"
                   << " | " << switchM
                   << " | " << st.clusters << " | " << st.groups << " | " << st.lodLevels
                   << " | " << (double(st.vramTotalBytes) / (1024.0 * 1024.0)) << " | ";
                for (std::size_t ti = 0; ti < ar.textures.size(); ++ti) {
                    if (ti) mf << ", ";
                    mf << ar.textures[ti].format << " " << ar.textures[ti].width << "x" << ar.textures[ti].height;
                }
                mf << " |\n";
            }

            mf << "\n## Multi-Distance Summary (Pooled IoU/Cov Across Azimuths)\n\n";
            mf << "| Asset | Mode | Dist (m) | RefPx | Tris | Clusters | SW Tris | AvgLOD | Root% | IoU | ΔCov% | RGB MAE | Raw OD | Eff OD | Waste (Px) | Sat% | VRAM MiB |\n";
            mf << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
            char row[512];
            for (const auto& r : summaryRows) {
                const char* lowTag = r.totalCovPxRef < 500u ? "*" : "";
                std::snprintf(row, sizeof(row),
                    "| **%s** | %s | %.0f | %llu%s | %.0f | %.1f | %.0f | %.2f | %.0f%% | %.4f | %+.2f%% | %.4f | %.2fx | %.2fx | %.2fx | %.2f%% | %.2f |\n",
                    r.asset.c_str(), r.rasterMode.c_str(), r.distanceM,
                    static_cast<unsigned long long>(r.totalCovPxRef), lowTag,
                    r.renderedTris, r.drawnClusters,
                    r.swTris, r.avgLod, r.rootDrawnPct, r.iou, r.signedCovDelta * 100.0, r.maeUnion,
                    r.rawOd, r.effOd, r.emptyWaste, r.odSatPct, double(r.vramAssetBytes) / (1024.0 * 1024.0));
                mf << row;
            }
            mf << "\n`*` `<500` pooled reference pixels across azimuths (low-sample / not statistically significant).\n";

            if (!negControls.empty()) {
                mf << "\n## Negative Controls\n\n";
                mf << "| Control | Result | Detail |\n|---|---|---|\n";
                for (const auto& nc : negControls)
                    mf << "| `" << nc.name << "` | **" << (nc.passed ? "PASS" : "FAIL") << "** | " << nc.detail << " |\n";
            }

            if (!opt.compareJson.empty()) {
                const auto base = LoadCompareSummaries(opt.compareJson);
                mf << "\n## Delta vs `" << opt.compareJson.filename().string() << "`\n\n";
                mf << "| Asset | Mode | Dist (m) | RefPx | ΔTris% | ΔRootTris% | ΔIoU | ΔCov pp | ΔMAE | ΔRawOD% | ΔEffOD% | ΔVRAM% |\n";
                mf << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
                for (const auto& r : summaryRows) {
                    const auto it = base.find({r.asset, r.rasterMode, r.distanceM});
                    if (it == base.end()) continue;
                    const auto& b = it->second;
                    if (std::abs(r.covPxRef - b.covPxRef) > 0.5) {
                        throw std::runtime_error("Camera/reference mismatch in --compare for " + r.asset +
                            " (" + r.rasterMode + " @ " + std::to_string(int(r.distanceM)) + "m): cur cov_px_ref=" +
                            std::to_string(r.covPxRef) + " vs base=" + std::to_string(b.covPxRef));
                    }
                    const char* lowTag = r.totalCovPxRef < 500u ? "*" : "";
                    auto pct = [](double cur, double ref) { return ref > 1e-9 ? (cur - ref) * 100.0 / ref : 0.0; };
                    std::snprintf(row, sizeof(row),
                        "| **%s** | %s | %.0f | %llu%s | %+.1f%% | %+.1f%% | %+.4f | %+.2f | %+.4f | %+.1f%% | %+.1f%% | %+.1f%% |\n",
                        r.asset.c_str(), r.rasterMode.c_str(), r.distanceM,
                        static_cast<unsigned long long>(r.totalCovPxRef), lowTag,
                        pct(r.renderedTris, b.renderedTris),
                        pct(double(r.rootTris), double(b.rootTris)),
                        r.iou - b.iou,
                        (r.signedCovDelta - b.signedCovDelta) * 100.0,
                        r.maeUnion - b.maeUnion,
                        pct(r.rawOd, b.rawOd),
                        pct(r.effOd, b.effOd),
                        pct(double(r.vramAssetBytes), double(b.vramAssetBytes)));
                    mf << row;
                }
            }
        }

        std::printf("[done] Wrote %s and %s (%.1f s)\n", jsonPath.string().c_str(), mdPath.string().c_str(), totalSec);

        bool allNcPassed = true;
        for (const auto& nc : negControls) {
            std::printf("[NC] %-38s %s  %s\n", nc.name.c_str(), nc.passed ? "PASS" : "FAIL", nc.detail.c_str());
            if (!nc.passed) allNcPassed = false;
        }
        return allNcPassed ? 0 : 2;
    }
} // namespace

int main(int argc, char** argv)
{
    // Hard non-debug WARP enforcement BEFORE any renderer or loader runs.
    snan::viewer::standaloneWarpOnly = true;
    SetEnv(L"SNAN_TEST_D3D11_WARP", L"1");
    SetEnv(L"SNAN_ATLAS_WARP", L"1");
    SetEnv(L"SNAN_TEST_D3D11_HW", nullptr);
    SetEnv(L"SNAN_TEST_D3D11_DEBUG", nullptr);
    SetEnv(L"SNAN_ADAPTER", nullptr);

    int rc = 1;
    try {
        rc = Run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[snan_foliage_bench] ERROR: %s\n", e.what());
        rc = 1;
    }
    std::fprintf(stderr, "[d3d11] Devices made: %u software (WARP), 0 hardware, %u debug. Refused: %u.\n",
                 g_softwareDevices.load(), g_debugDevices.load(), g_refusedDevices.load());
    return rc;
}
