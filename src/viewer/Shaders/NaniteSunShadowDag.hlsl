// SkyrimNanite - Track A M1: DistantSun Cluster-DAG texel/error-driven shadow pipeline (cs_5_0 / vs_5_0 / ps_5_0).
//
// Strictly opt-in (NaniteShadowLod=true). Existing DistantSun.hlsl remains untouched for default-OFF parity.
// Replaces 2-pass linear group scan + single PS-bound 64-tri chunk draw with:
//   1. Single-pass InstanceBounds + NaniteLevel window cull (skips ~90% of instances before reading NaniteAsset)
//   2. Per-group + per-cluster exact crack-free DAG cut + ortho frustum cull
//   3. 2-bucket compact indexed draw:
//        Bucket 0: Opaque (PS = nullptr, CULL_NONE -> 2x HW Z-only fill rate, zero single-sided cliff light leaks)
//        Bucket 1: Alpha-tested cutouts (PSSunDagAlpha, CULL_NONE)
//   4. Reuses existing renderer scratch buffers (m_clusterScratch, m_candidates, m_visibleTris, m_workState, m_indirectArgs).

#define MATERIAL_MISSING_DIFFUSE 1024u
#include "NaniteCommon.hlsli"
#include "NaniteDiffuse.hlsli"

#ifndef SUN_DAG_ALPHA_TEST
#define SUN_DAG_ALPHA_TEST 0
#endif
#ifndef SUN_DAG_DRAW
#define SUN_DAG_DRAW 0
#endif

// Mirror of DistantSun::Constants (80 bytes, register b4) using the 4th dword of row 4 for IndexTriCapacity.
cbuffer SunDagCB : register(b4)
{
    float4 SunDagRight;
    float4 SunDagUp;
    float4 SunDagDepth;
    float4 SunDagScale;
    uint   SunDagAllCast;
    float  SunDagSolidError;
    float  SunDagLeafError;
    uint   SunDagIndexTriCapacity;
};

// Scratch WorkState byte offsets (reusing m_workState before RunCullPhase(1)):
#define SDAG_WS_GROUP_CHUNKS      0u
#define SDAG_WS_TOTAL_SURVIVORS   4u
#define SDAG_WS_BUCKET_CLUSTERS   8u   // [0..1] opaque, alpha
#define SDAG_WS_BUCKET_TRIS       16u  // [0..1]
#define SDAG_WS_BUCKET_TRI_BASE   24u  // [0..1]
#define SDAG_WS_OVERFLOW          32u
#define SDAG_WS_RETRY_ACTIVE      36u

// Scratch IndirectArgs byte offsets (reusing m_indirectArgs before RunCullPhase(1)):
//   [0..19]   Bucket 0 DrawIndexedInstancedIndirect (opaque, PS=nullptr)
//   [20..39]  Bucket 1 DrawIndexedInstancedIndirect (alpha-test, PSSunDagAlpha)
//   [48..59]  DispatchIndirect (group cull in pass 2, index emit in pass 4/6)
//   [64..71]  Readback counters: [64]=totalSurvivors, [68]=overflow
//   [72..83]  DispatchIndirect for coarse root-only fallback on overflow (0,0,0 on normal frames)
#define SDAG_ARGS_DRAW_BASE       0u
#define SDAG_ARGS_DISPATCH        48u
#define SDAG_ARGS_COUNTERS        64u
#define SDAG_ARGS_RETRY_DISPATCH  72u
#define SDAG_KEPT_ERROR           100.0f

float3 SunDagClip(float3 world)
{
    const float4 p = float4(world, 1.0f);
    return float3(dot(SunDagRight, p), dot(SunDagUp, p), dot(SunDagDepth, p));
}

bool SunSphereInOrtho(float3 worldCenter, float worldRadius)
{
    const float3 p = SunDagClip(worldCenter);
    return !any(abs(p - float3(0.0f, 0.0f, 0.5f)) > float3(1.0f, 1.0f, 0.5f) + worldRadius * SunDagScale.xxz);
}

StructuredBuffer<NaniteInstance> SunInstances      : register(t0);
StructuredBuffer<NaniteAsset>    SunAssets         : register(t1);
StructuredBuffer<NaniteLevel>    SunLevels         : register(t2);
StructuredBuffer<uint>           SunSortedGroups   : register(t3);
StructuredBuffer<SnanGpuGroup>   SunGroups         : register(t4);
StructuredBuffer<SnanGpuCluster> SunClusters       : register(t5);
StructuredBuffer<NaniteMaterial> SunMaterials      : register(t6);
StructuredBuffer<uint>           SunCellMask       : register(t7);
StructuredBuffer<uint>           SunCasterCells    : register(t8);
StructuredBuffer<uint>           SunResidency      : register(t9);
StructuredBuffer<uint>           SunPackedTris     : register(t10);
StructuredBuffer<InstanceBounds> SunBounds         : register(t11);
StructuredBuffer<uint4>          SunGroupChunksSrv : register(t12);
StructuredBuffer<uint2>          SunSurvivorsSrv   : register(t13);

RWByteAddressBuffer              SunWorkState      : register(u0);
RWByteAddressBuffer              SunIndirectArgs   : register(u1);
RWStructuredBuffer<uint4>        SunGroupChunksUav : register(u2);
RWStructuredBuffer<uint2>        SunSurvivorsUav   : register(u3);
RWByteAddressBuffer              SunVisibleIndices : register(u4);

// Restrict the cached sun map strictly to always-pinned root/kept groups (depth bits 31/30),
// matching legacy DistantSun.hlsl so streaming residency changes never freeze a stale LOD in the cache.
bool SunGroupDrawn(SnanGpuGroup g, float scale)
{
    if ((g.depth & 0x80000000u) != 0u || g.error >= 1e20f)
    {
        return true;
    }
    if ((g.depth & 0x40000000u) == 0u)
    {
        return false;
    }
    const bool leaves = (g.depth & 0x20000000u) != 0u;
    const float limit = leaves ? SunDagLeafError : SunDagSolidError;
    return g.error * scale > limit;
}

bool SunInstanceEligible(uint i, out NaniteInstance outInst)
{
    outInst = (NaniteInstance)0;
    if (i >= InstanceCount)
    {
        return false;
    }
    const InstanceBounds b = SunBounds[i];
    const uint word = b.cellIndex != NANITE_INVALID_CELL ? (b.cellIndex >> 5u) : 0u;
    const uint bit = 1u << (b.cellIndex & 31u);
    if (b.cellIndex != NANITE_INVALID_CELL && (SunCasterCells[word] & bit) == 0u)
    {
        return false;
    }
    [branch] if ((GeometryOptions & 256u) != 0u)
    {
        if (TouchesChild(b.worldSphere, SunCellMask))
        {
            return false;
        }
    }
    if (b.condition != 0u && (SunCellMask[b.condition >> 5u] & (1u << (b.condition & 31u))) == 0u)
    {
        return false;
    }
    if (SunDagAllCast == 0u && InstanceMaskWordOffset != 0u &&
        (SunCellMask[InstanceMaskWordOffset + (i >> 5u)] & (1u << (i & 31u))) == 0u)
    {
        return false;
    }
    if (!SunSphereInOrtho(b.worldSphere.xyz, b.worldSphere.w))
    {
        return false;
    }
    // Match DistantSun.hlsl: skip sub-2-texel clutter that cannot cast a visible shadow.
    if (b.worldSphere.w * SunDagScale.x * SunDagScale.w < 4.0f)
    {
        return false;
    }
    const NaniteInstance inst = SunInstances[i];
    if ((inst.flags & INSTANCE_FLAG_ANIMATED) != 0u)
    {
        return false;
    }
    if (SunDagAllCast == 0u && b.cellIndex != NANITE_INVALID_CELL &&
        (inst.flags & INSTANCE_FLAG_SHADOW_OVERLAP) == 0u && (SunCellMask[word] & bit) == 0u)
    {
        return false;
    }
    outInst = inst;
    return true;
}

uint3 SunDispatchDims(uint groups)
{
    if (groups <= 65535u)
    {
        return uint3(groups, 1u, 1u);
    }
    return uint3(NANITE_DISPATCH_ROW_GROUPS, (groups + NANITE_DISPATCH_ROW_GROUPS - 1u) / NANITE_DISPATCH_ROW_GROUPS, 1u);
}

#if !SUN_DAG_DRAW
// ---------------------------------------------------------------------------
// 1. Single-pass Instance Cull + O(levels) level windowing -> GroupChunks
// ---------------------------------------------------------------------------
groupshared uint gsSunAlloc;
groupshared uint gsSunBase;

[numthreads(64, 1, 1)]
void CSSunDagInstanceCull(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gi == 0u)
    {
        gsSunAlloc = 0u;
        gsSunBase = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint i = LinearGroupIndex(gid) * 64u + gi;
    uint levelOffset = 0u;
    uint levelMask = 0u;
    uint chunkCount = 0u;

    NaniteInstance inst;
    if (SunInstanceEligible(i, inst))
    {
        const NaniteAsset a = SunAssets[inst.assetIndex];
        levelOffset = a.levelOffset;
        const uint levelCount = min(a.levelCount, 32u);
        const float minErr = min(SunDagSolidError, SunDagLeafError);
        const float maxErr = max(SunDagSolidError, SunDagLeafError);
        const float maxScale = inst.maxScale;

        [loop]
        for (uint l = 0u; l < levelCount; ++l)
        {
            const NaniteLevel lv = SunLevels[levelOffset + l];
            if (lv.groupCount == 0u)
            {
                continue;
            }
            const bool parentOver = (l + 1u == levelCount) || (lv.maxGroupError >= 1e20f) || (lv.maxGroupError * maxScale > minErr * 0.99f);
            // Any non-kept child group has error <= SDAG_KEPT_ERROR (100u) and is never drawn by SunGroupDrawn,
            // so a level with minRefinedError <= SDAG_KEPT_ERROR can still emit clusters regardless of maxScale.
            const bool refinedUnder = (lv.minRefinedError <= SDAG_KEPT_ERROR) ||
                                      ((lv.minRefinedError < 1e20f) && (lv.minRefinedError * maxScale <= maxErr * 1.01f));
            if (parentOver && refinedUnder)
            {
                levelMask |= 1u << l;
                chunkCount += (lv.groupCount + 3u) >> 2u; // 4-group packets (16 packets/WG = 64 threads/WG)
            }
        }
    }

    uint localOff = 0u;
    if (chunkCount != 0u)
    {
        InterlockedAdd(gsSunAlloc, chunkCount, localOff);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u)
    {
        uint base = 0u;
        if (gsSunAlloc != 0u)
        {
            SunWorkState.InterlockedAdd(SDAG_WS_GROUP_CHUNKS, gsSunAlloc, base);
        }
        gsSunBase = base;
    }
    GroupMemoryBarrierWithGroupSync();

    if (chunkCount != 0u)
    {
        uint dst = gsSunBase + localOff;
        uint mask = levelMask;
        [loop]
        while (mask != 0u)
        {
            const uint l = firstbitlow(mask);
            mask &= mask - 1u;
            const NaniteLevel lv = SunLevels[levelOffset + l];
            [loop]
            for (uint c = 0u; c < lv.groupCount; c += 4u)
            {
                if (dst < ChunkCapacity)
                {
                    SunGroupChunksUav[dst] = uint4(i, lv.groupListOffset + c, min(4u, lv.groupCount - c), 0u);
                }
                else
                {
                    SunWorkState.InterlockedOr(SDAG_WS_OVERFLOW, 1u);
                }
                ++dst;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Build DispatchIndirect args for group/cluster cull (16 packets x 4 groups = 64 threads/WG)
// ---------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void CSSunDagBuildGroupArgs()
{
    const uint packets = min(SunWorkState.Load(SDAG_WS_GROUP_CHUNKS), ChunkCapacity);
    SunIndirectArgs.Store3(SDAG_ARGS_DISPATCH, SunDispatchDims((packets + 15u) >> 4u));
}

// ---------------------------------------------------------------------------
// 3. Group & Cluster exact crack-free DAG cut + ortho frustum -> 2 buckets (opaque / alpha-test)
// ---------------------------------------------------------------------------
groupshared uint gsSunSurvCount;
groupshared uint gsSunSurvBase;
groupshared uint gsSunBucketClusters[2];
groupshared uint gsSunBucketTris[2];
groupshared uint gsSunBucketTriBase[2];

[numthreads(64, 1, 1)]
void CSSunDagGroupClusterCull(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gi == 0u)
    {
        gsSunSurvCount = 0u;
        gsSunSurvBase = 0u;
    }
    if (gi < 2u)
    {
        gsSunBucketClusters[gi] = 0u;
        gsSunBucketTris[gi] = 0u;
        gsSunBucketTriBase[gi] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint packetIdx = LinearGroupIndex(gid) * 16u + (gi >> 2u);
    const uint subLane = gi & 3u;
    const uint packetCount = min(SunWorkState.Load(SDAG_WS_GROUP_CHUNKS), ChunkCapacity);
    // m_candidates holds 2 * CandidateCapacity uint2s:
    //   [slot]                     = uint2(instIdx, clusterIdx)
    //   [CandidateCapacity + slot] = uint2(bucket | (triCount << 2), bucketTriLocalOffset)
    const uint maxSurvivors = min(CandidateCapacity, 0x00FFFFFFu);

    uint outCluster[16];
    uint outBucket[16];
    uint outTris[16];
    uint outCount = 0u;
    uint instIdx = 0u;
    uint myClusters[2] = { 0u, 0u };
    uint myTris[2] = { 0u, 0u };

    if (packetIdx < packetCount)
    {
        const uint4 chunk = SunGroupChunksSrv[packetIdx];
        instIdx = chunk.x;
        if (subLane < chunk.z)
        {
            const NaniteInstance inst = SunInstances[instIdx];
            const uint groupIdx = SunSortedGroups[chunk.y + subLane];
            const SnanGpuGroup grp = SunGroups[groupIdx];
            if (SunGroupDrawn(grp, inst.maxScale))
            {
                const float3 grpW = TransformPoint(inst, grp.center);
                if (SunSphereInOrtho(grpW, grp.radius * inst.maxScale))
                {
                    const uint cCount = grp.clusterCount;
                    [loop]
                    for (uint k = 0u; k < cCount; ++k)
                    {
                        const uint cid = grp.clusterOffset + k;
                        const SnanGpuCluster cl = SunClusters[cid];
                        if (cl.refinedGroup >= 0)
                        {
                            if (SunGroupDrawn(SunGroups[(uint)cl.refinedGroup], inst.maxScale))
                            {
                                continue;
                            }
                        }
                        const uint triCount = ClusterTriangleCount(cl);
                        if (triCount == 0u)
                        {
                            continue;
                        }
                        const float3 clW = TransformPoint(inst, cl.center);
                        if (!SunSphereInOrtho(clW, cl.radius * inst.maxScale))
                        {
                            continue;
                        }
                        const uint matIdx = inst.materialBase + min(ClusterMaterial(cl), max(inst.materialCount, 1u) - 1u);
                        const NaniteMaterial mat = SunMaterials[matIdx];
                        const uint mFlags = MaterialFlags(mat);
                        if ((mFlags & MATERIAL_FLAG_ALPHA_BLEND) != 0u)
                        {
                            continue;
                        }
                        const uint diffuseSlice = MaterialDiffuseSlice(mat);
                        if (diffuseSlice == 0u && (mFlags & MATERIAL_MISSING_DIFFUSE) != 0u &&
                            (mFlags & (MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_FOLIAGE)) != 0u)
                        {
                            continue;
                        }
                        const uint bucket = (mFlags & MATERIAL_FLAG_ALPHA_TEST) != 0u ? 1u : 0u;
                        if (outCount < 16u)
                        {
                            outCluster[outCount] = cid;
                            outBucket[outCount] = bucket;
                            outTris[outCount] = triCount;
                            ++outCount;
                            ++myClusters[bucket];
                            myTris[bucket] += triCount;
                        }
                        else
                        {
                            uint slot = 0u;
                            SunWorkState.InterlockedAdd(SDAG_WS_TOTAL_SURVIVORS, 1u, slot);
                            if (slot < maxSurvivors)
                            {
                                uint triOff = 0u;
                                SunWorkState.InterlockedAdd(SDAG_WS_BUCKET_CLUSTERS + bucket * 4u, 1u);
                                SunWorkState.InterlockedAdd(SDAG_WS_BUCKET_TRIS + bucket * 4u, triCount, triOff);
                                SunSurvivorsUav[slot] = uint2(instIdx, cid);
                                SunSurvivorsUav[CandidateCapacity + slot] = uint2(bucket | (triCount << 2u), triOff);
                            }
                            else
                            {
                                SunWorkState.InterlockedOr(SDAG_WS_OVERFLOW, 2u);
                            }
                        }
                    }
                }
            }
        }
    }

    uint localSlot = 0u;
    if (outCount != 0u)
    {
        InterlockedAdd(gsSunSurvCount, outCount, localSlot);
    }
    uint localTriOff[2] = { 0u, 0u };
    [unroll]
    for (uint b = 0u; b < 2u; ++b)
    {
        if (myClusters[b] != 0u) InterlockedAdd(gsSunBucketClusters[b], myClusters[b]);
        if (myTris[b] != 0u)     InterlockedAdd(gsSunBucketTris[b], myTris[b], localTriOff[b]);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gi == 0u && gsSunSurvCount != 0u)
    {
        uint base = 0u;
        SunWorkState.InterlockedAdd(SDAG_WS_TOTAL_SURVIVORS, gsSunSurvCount, base);
        gsSunSurvBase = base;
    }
    if (gi < 2u)
    {
        if (gsSunBucketClusters[gi] != 0u)
        {
            SunWorkState.InterlockedAdd(SDAG_WS_BUCKET_CLUSTERS + gi * 4u, gsSunBucketClusters[gi]);
        }
        if (gsSunBucketTris[gi] != 0u)
        {
            uint tbase = 0u;
            SunWorkState.InterlockedAdd(SDAG_WS_BUCKET_TRIS + gi * 4u, gsSunBucketTris[gi], tbase);
            gsSunBucketTriBase[gi] = tbase;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint cursor[2] = {
        gsSunBucketTriBase[0] + localTriOff[0],
        gsSunBucketTriBase[1] + localTriOff[1]
    };
    [loop]
    for (uint e = 0u; e < outCount; ++e)
    {
        const uint slot = gsSunSurvBase + localSlot + e;
        const uint b = outBucket[e];
        const uint tc = outTris[e];
        if (slot < maxSurvivors)
        {
            SunSurvivorsUav[slot] = uint2(instIdx, outCluster[e]);
            SunSurvivorsUav[CandidateCapacity + slot] = uint2(b | (tc << 2u), cursor[b]);
        }
        else
        {
            SunWorkState.InterlockedOr(SDAG_WS_OVERFLOW, 2u);
        }
        cursor[b] += tc;
    }
}

// ---------------------------------------------------------------------------
// 4. Bucket prefix sum -> 2x DrawIndexedInstancedIndirect + Emit or Coarse Fallback args
// ---------------------------------------------------------------------------
void WriteSunDagArgs(bool allowRetry)
{
    uint ovf = SunWorkState.Load(SDAG_WS_OVERFLOW);
    const uint totalSurv = SunWorkState.Load(SDAG_WS_TOTAL_SURVIVORS);
    const uint maxSurvivors = min(CandidateCapacity, 0x00FFFFFFu);
    if (totalSurv > maxSurvivors)
    {
        ovf |= 2u;
    }
    const uint t0 = SunWorkState.Load(SDAG_WS_BUCKET_TRIS);
    const uint t1 = SunWorkState.Load(SDAG_WS_BUCKET_TRIS + 4u);
    if (t0 > SunDagIndexTriCapacity || t1 > SunDagIndexTriCapacity - min(t0, SunDagIndexTriCapacity))
    {
        ovf |= 4u;
    }

    if (ovf != 0u && allowRetry)
    {
        // Automatically fall back to coarsest crack-free root-only cut (matches legacy detail == 2)
        // instead of blanking out distant shadows when the finer detail exceeds VRAM scratch capacity.
        SunWorkState.Store(SDAG_WS_TOTAL_SURVIVORS, 0u);
        SunWorkState.Store2(SDAG_WS_BUCKET_CLUSTERS, uint2(0u, 0u));
        SunWorkState.Store2(SDAG_WS_BUCKET_TRIS, uint2(0u, 0u));
        SunWorkState.Store2(SDAG_WS_BUCKET_TRI_BASE, uint2(0u, 0u));
        SunWorkState.Store(SDAG_WS_OVERFLOW, 0u);
        SunWorkState.Store(SDAG_WS_RETRY_ACTIVE, 1u);
        SunIndirectArgs.Store3(SDAG_ARGS_RETRY_DISPATCH, SunDispatchDims((InstanceCount + 63u) >> 6u));
        SunIndirectArgs.Store3(SDAG_ARGS_DISPATCH, uint3(0u, 0u, 0u));
        SunIndirectArgs.Store4(SDAG_ARGS_DRAW_BASE, uint4(0u, 0u, 0u, 0u));
        SunIndirectArgs.Store(SDAG_ARGS_DRAW_BASE + 16u, 0u);
        SunIndirectArgs.Store4(SDAG_ARGS_DRAW_BASE + 20u, uint4(0u, 0u, 0u, 0u));
        SunIndirectArgs.Store(SDAG_ARGS_DRAW_BASE + 36u, 0u);
        SunIndirectArgs.Store2(SDAG_ARGS_COUNTERS, uint2(0u, ovf));
        return;
    }

    // Fail-safe: only clear draws if even the coarsest root-only fallback overflows.
    const uint draw0 = ovf == 0u ? t0 : 0u;
    const uint draw1 = ovf == 0u ? t1 : 0u;
    SunWorkState.Store(SDAG_WS_BUCKET_TRI_BASE, 0u);
    SunWorkState.Store(SDAG_WS_BUCKET_TRI_BASE + 4u, draw0);
    if (allowRetry)
    {
        SunWorkState.Store(SDAG_WS_RETRY_ACTIVE, 0u);
        SunIndirectArgs.Store3(SDAG_ARGS_RETRY_DISPATCH, uint3(0u, 0u, 0u));
    }

    SunIndirectArgs.Store4(SDAG_ARGS_DRAW_BASE, uint4(draw0 * 3u, draw0 > 0u ? 1u : 0u, 0u, 0u));
    SunIndirectArgs.Store(SDAG_ARGS_DRAW_BASE + 16u, 0u);
    SunIndirectArgs.Store4(SDAG_ARGS_DRAW_BASE + 20u, uint4(draw1 * 3u, draw1 > 0u ? 1u : 0u, draw0 * 3u, 0u));
    SunIndirectArgs.Store(SDAG_ARGS_DRAW_BASE + 36u, 0u);

    const uint emitSurv = ovf == 0u ? totalSurv : 0u;
    SunIndirectArgs.Store3(SDAG_ARGS_DISPATCH, SunDispatchDims(emitSurv));
    SunIndirectArgs.Store2(SDAG_ARGS_COUNTERS, uint2(emitSurv, ovf));
}

[numthreads(1, 1, 1)]
void CSSunDagPrefixAndArgs()
{
    WriteSunDagArgs(true);
}

// ---------------------------------------------------------------------------
// 4b. Overflow-only coarsest root fallback (0 groups dispatched on normal frames!)
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CSSunDagCoarseFallback(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint i = LinearGroupIndex(gid) * 64u + gi;
    NaniteInstance inst;
    if (!SunInstanceEligible(i, inst))
    {
        return;
    }
    const NaniteAsset a = SunAssets[inst.assetIndex];
    const uint maxSurvivors = min(CandidateCapacity, 0x00FFFFFFu);
    [loop]
    for (uint j = 0u; j < a.groupCount; ++j)
    {
        const SnanGpuGroup grp = SunGroups[a.groupOffset + j];
        if ((grp.depth & 0x80000000u) == 0u)
        {
            continue;
        }
        const float3 grpW = TransformPoint(inst, grp.center);
        if (!SunSphereInOrtho(grpW, grp.radius * inst.maxScale))
        {
            continue;
        }
        [loop]
        for (uint k = 0u; k < grp.clusterCount; ++k)
        {
            const uint cid = grp.clusterOffset + k;
            const SnanGpuCluster cl = SunClusters[cid];
            const uint triCount = ClusterTriangleCount(cl);
            if (triCount == 0u)
            {
                continue;
            }
            const float3 clW = TransformPoint(inst, cl.center);
            if (!SunSphereInOrtho(clW, cl.radius * inst.maxScale))
            {
                continue;
            }
            const uint matIdx = inst.materialBase + min(ClusterMaterial(cl), max(inst.materialCount, 1u) - 1u);
            const NaniteMaterial mat = SunMaterials[matIdx];
            const uint mFlags = MaterialFlags(mat);
            if ((mFlags & MATERIAL_FLAG_ALPHA_BLEND) != 0u)
            {
                continue;
            }
            const uint diffuseSlice = MaterialDiffuseSlice(mat);
            if (diffuseSlice == 0u && (mFlags & MATERIAL_MISSING_DIFFUSE) != 0u &&
                (mFlags & (MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_FOLIAGE)) != 0u)
            {
                continue;
            }
            const uint bucket = (mFlags & MATERIAL_FLAG_ALPHA_TEST) != 0u ? 1u : 0u;
            uint slot = 0u;
            SunWorkState.InterlockedAdd(SDAG_WS_TOTAL_SURVIVORS, 1u, slot);
            if (slot < maxSurvivors)
            {
                uint triOff = 0u;
                SunWorkState.InterlockedAdd(SDAG_WS_BUCKET_CLUSTERS + bucket * 4u, 1u);
                SunWorkState.InterlockedAdd(SDAG_WS_BUCKET_TRIS + bucket * 4u, triCount, triOff);
                SunSurvivorsUav[slot] = uint2(i, cid);
                SunSurvivorsUav[CandidateCapacity + slot] = uint2(bucket | (triCount << 2u), triOff);
            }
            else
            {
                SunWorkState.InterlockedOr(SDAG_WS_OVERFLOW, 2u);
            }
        }
    }
}

[numthreads(1, 1, 1)]
void CSSunDagFinalizeRetry()
{
    if (SunWorkState.Load(SDAG_WS_RETRY_ACTIVE) == 0u)
    {
        return;
    }
    WriteSunDagArgs(false);
}

// ---------------------------------------------------------------------------
// 5. Compact index emission: 1 warp (32 threads) / surviving cluster
// ---------------------------------------------------------------------------
[numthreads(32, 1, 1)]
void CSSunDagEmitIndices(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint slot = LinearGroupIndex(gid);
    const uint totalSurv = min(SunWorkState.Load(SDAG_WS_TOTAL_SURVIVORS), min(CandidateCapacity, 0x00FFFFFFu));
    if (slot >= totalSurv)
    {
        return;
    }
    const uint2 key = SunSurvivorsSrv[slot];
    const uint2 meta = SunSurvivorsSrv[CandidateCapacity + slot];
    const uint bucket = meta.x & 3u;
    const uint triCount = min(meta.x >> 2u, 128u);
    const uint dstBase = SunWorkState.Load(SDAG_WS_BUCKET_TRI_BASE + bucket * 4u) + meta.y;
    const SnanGpuCluster cl = SunClusters[key.y];
    const uint encodedSlot = slot << 8u;

    [loop]
    for (uint lane = gi; lane < triCount; lane += 32u)
    {
        const uint dstTri = dstBase + lane;
        if (dstTri >= SunDagIndexTriCapacity)
        {
            continue;
        }
        const uint packed = SunPackedTris[cl.triangleOffset + lane];
        const uint3 localIdx = uint3(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
        SunVisibleIndices.Store3(dstTri * 12u, encodedSlot | localIdx);
    }
}
#endif // !SUN_DAG_DRAW

// ---------------------------------------------------------------------------
// 6. Indexed DistantSun VS / PS (Opaque draws bind PS = nullptr!)
// ---------------------------------------------------------------------------
StructuredBuffer<SnanGpuVertex> SunVertices : register(t2);

struct SunDagVSOut
{
    float4 pos : SV_Position;
#if SUN_DAG_ALPHA_TEST
    float3 uvAlpha : TEXCOORD0;
    nointerpolation uint2 cutout : TEXCOORD1;
#endif
};

SunDagVSOut VSSunDag(uint vertexId : SV_VertexID)
{
    SunDagVSOut o = (SunDagVSOut)0;
    const uint slot = vertexId >> 8u;
    const uint localVert = vertexId & 255u;
    const uint2 key = SunSurvivorsSrv[slot];
    const NaniteInstance inst = SunInstances[key.x];
    const SnanGpuCluster cl = SunClusters[key.y];
    const SnanGpuVertex v = SunVertices[cl.vertexOffset + localVert];
    o.pos = float4(SunDagClip(TransformPoint(inst, v.pos)), 1.0f);
#if SUN_DAG_ALPHA_TEST
    const NaniteMaterial mat = SunMaterials[inst.materialBase + min(ClusterMaterial(cl), max(inst.materialCount, 1u) - 1u)];
    o.uvAlpha = float3(UnpackHalf2(v.uvHalf), UnpackRgba8(v.colorRgba8).a * mat.baseColor.a);
    o.cutout = uint2(MaterialDiffuseSlice(mat), asuint(mat.alphaThreshold));
#endif
    return o;
}

#if SUN_DAG_ALPHA_TEST
void PSSunDagAlpha(SunDagVSOut v)
{
    const float2 uv = v.uvAlpha.xy;
    const float2 dx = ddx(uv) * 0.2f;
    const float2 dy = ddy(uv) * 0.2f;
    const uint slice = v.cutout.x;
    if (v.cutout.y != 0u)
    {
        float a = 1.0f;
        if (slice >= 2048u)
        {
            a = OverflowAtlas.SampleGrad(LinearWrap, float3(uv, float(slice - 2048u)), dx, dy).a;
        }
        else if (slice != 0u)
        {
            a = DiffuseAtlas.SampleGrad(LinearWrap, float3(uv, float(slice)), dx, dy).a;
        }
        clip(a * v.uvAlpha.z - asfloat(v.cutout.y));
    }
}
#endif
