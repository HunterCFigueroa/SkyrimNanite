#pragma once

#include "core/SnanFormat.h"
#include <array>

namespace snan
{
struct RawVertex
{
    std::array<float, 3> position{}, normal{}, tangent{};
    float tangentSign = 1;
    std::array<float, 2> uv{};
    std::uint32_t color = 0xffffffffu;
};

struct RawSubmeshInput
{
    std::vector<RawVertex> vertices;
    std::vector<std::uint32_t> indices;
    SnanMaterialRecord material;
    std::string name;
    bool hasVertexColors = false;
    bool sphereNormals = false; // grass only: effect lighting flag, keeps authored rounded normals
};

enum class FoliageLodMode : std::uint8_t
{
    None = 0,               // Default: byte-for-byte identical to v0.3.1
    AlphaAwareDilation = 1, // Candidate A: optional empty-card trim + coverage-weighted bloom-clamped dilation
    PreserveAreaCards = 2,  // Candidate B: A + stalled-group normal-diverse preserve-area card merge/inflate
    AssemblyFallback = 3,   // Candidate C1: B + far-LOD root collapse to <= foliageRootTriTarget tris
};

struct FoliageAlphaMip
{
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::uint8_t> alpha; // width * height single-channel UNORM8 alpha
};

struct FoliageAlphaMask
{
    std::vector<FoliageAlphaMip> mips; // mip 0 = finest; optional coarser mips for bloomRatio
};

// Optional caller-provided alpha lookup keyed by SnanMaterialRecord::diffusePath (returns nullptr if unavailable).
using FoliageAlphaLookup = const FoliageAlphaMask* (*)(const std::string& diffusePath, void* userData);

struct FoliageAlphaProvider
{
    FoliageAlphaLookup lookup = nullptr;
    void* userData = nullptr;
};

struct DagBuildConfig
{
    unsigned maxVertices = kMaxClusterVertices;
    unsigned maxTriangles = kMaxClusterTriangles;
    unsigned partitionSize = 16;
    float simplifyRatio = 0.5f;
    float normalWeight = 0.5f;
    float uvWeight = 1.f;
    bool foliageBorderDilation = false; // Force dilation even for untagged materials.
    FoliageLodMode foliageLodMode = FoliageLodMode::None;
    bool foliageTrimEmptyCards = false;
    float foliageDilationMaxRatio = 0.45f;
    float foliageCardScaleMax = 1.45f;
    std::uint32_t foliageRootTriTarget = 16u;
};

[[nodiscard]] bool BuildSnanAsset(const std::vector<RawSubmeshInput> &submeshes, const DagBuildConfig &config,
                                  SnanAsset &outAsset, std::string *outError = nullptr,
                                  const FoliageAlphaProvider *alphaProvider = nullptr);
} // namespace snan
