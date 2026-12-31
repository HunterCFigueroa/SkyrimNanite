// SkyrimNanite - 8x8 tiled opaque material classification & indirect draw arg builder (cs_5_0).
//
// TileCounts layout (RWByteAddressBuffer, 32 bytes):
//   [0..12]  binTiles[0..3]
//   [16]     nonEmptyTiles
//   [20]     opaquePixels
//   [24]     swPixels
//   [28]     hwPixels

#include "NaniteCommon.hlsli"
#include "NaniteVisCommon.hlsli"

#ifdef VIS_BUILD_ARGS

ByteAddressBuffer                TileCountsSrv : register(t0);
RWByteAddressBuffer              TileDrawArgs  : register(u0);

[numthreads(VIS_BIN_COUNT, 1, 1)]
void VisTileBuildArgsCS(uint gi : SV_GroupIndex)
{
    const uint count = min(TileCountsSrv.Load(gi * 4u), Param2);
    TileDrawArgs.Store4(gi * 16u, uint4(6u, count, 0u, 0u));
}

#else

Texture2D<uint>                  VisIdTex      : register(t0);
StructuredBuffer<uint4>          Survivors     : register(t1);
StructuredBuffer<uint2>          SwSurvivors   : register(t2);
StructuredBuffer<SnanGpuCluster> Clusters      : register(t3);
StructuredBuffer<NaniteInstance> Instances     : register(t4);
StructuredBuffer<NaniteMaterial> Materials     : register(t5);

RWStructuredBuffer<uint>         TileLists     : register(u0);
RWByteAddressBuffer              TileCounts    : register(u1);

cbuffer NaniteDrawCB : register(b2)
{
    uint DrawBucket;
    uint DrawPhase;
    uint NormalBanks;
    uint MaterialOptions;
    float SnowStrength;
    float InvCanopyFadeDistance;
};

groupshared uint gsBinMask;
groupshared uint gsCounts[3]; // [0]=opaquePixels, [1]=swPixels, [2]=hwPixels

[numthreads(VIS_TILE_SIZE, VIS_TILE_SIZE, 1)]
void VisTileClassifyCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    if (gi == 0u)
    {
        gsBinMask = 0u;
        gsCounts[0] = 0u;
        gsCounts[1] = 0u;
        gsCounts[2] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint2 px = gid.xy * VIS_TILE_SIZE + gtid.xy;
    if (px.x < uint(ScreenWidth) && px.y < uint(ScreenHeight))
    {
        const uint visID = VisIdTex.Load(int3(px, 0));
        if (visID != 0u)
        {
            const bool isHw = (visID & VIS_HW_FLAG) != 0u;
            uint2 key = isHw
                ? Survivors[(visID & 0x7FFFFFFFu) >> 8u].xy
                : (Param3 != 0u ? SwSurvivors[(visID - 1u) >> 8u] : uint2(0u, 0u));
            key.y &= NANITE_CLUSTER_INDEX_MASK;
            const NaniteInstance inst = Instances[key.x];
            const SnanGpuCluster c = Clusters[key.y];
            const uint matIdx = min(ClusterMaterial(c), max(inst.materialCount, 1u) - 1u);
            const NaniteMaterial mat = Materials[inst.materialBase + matIdx];
            const uint bin = ClassifyOpaqueBin(inst, mat, MaterialOptions, GeometryOptions, NativeDetail);
            InterlockedOr(gsBinMask, 1u << bin);
            InterlockedAdd(gsCounts[0], 1u);
            InterlockedAdd(gsCounts[isHw ? 2u : 1u], 1u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u && gsBinMask != 0u)
    {
        TileCounts.InterlockedAdd(16u, 1u);
        TileCounts.InterlockedAdd(20u, gsCounts[0]);
        if (gsCounts[1] != 0u)
            TileCounts.InterlockedAdd(24u, gsCounts[1]);
        if (gsCounts[2] != 0u)
            TileCounts.InterlockedAdd(28u, gsCounts[2]);

        const uint packed = (gid.y << 16u) | gid.x;
        const uint maxTiles = Param2;
        [unroll]
        for (uint b = 0u; b < VIS_BIN_COUNT; ++b)
        {
            if ((gsBinMask & (1u << b)) != 0u)
            {
                uint dst = 0u;
                TileCounts.InterlockedAdd(b * 4u, 1u, dst);
                if (dst < maxTiles)
                    TileLists[b * maxTiles + dst] = packed;
            }
        }
    }
}

#endif // VIS_BUILD_ARGS
