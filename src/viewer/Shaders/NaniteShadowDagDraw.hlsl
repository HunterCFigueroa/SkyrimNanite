// SkyrimNanite - Track A M1: Indexed Cluster-DAG shadow cascade draw (vs_5_0 / ps_5_0).
//
// Strictly opt-in (NaniteShadowLod=true). Existing NaniteShadowDraw.hlsl remains untouched for default-OFF parity.
// Drawn via DrawIndexedInstancedIndirect with DXGI_FORMAT_R32_UINT index buffer storing (survivorSlot << 8) | localVert.
// Post-transform vertex cache reuses ~55 vertices per ~110-triangle cluster (~6x fewer VS invocations vs flat chunks).
//
// Compile-time defines:
//   SHADOW_ALPHA_TEST = 1 -> emits uv + (diffuseSlice, alphaThreshold) for PSShadowDagAlphaTest.
//   SHADOW_PARABOLOID = 1 -> dual-paraboloid omni shadow projection + SV_ClipDistance0 hemisphere clip.

#ifndef SHADOW_ALPHA_TEST
#define SHADOW_ALPHA_TEST 0
#endif
#ifndef SHADOW_PARABOLOID
#define SHADOW_PARABOLOID 0
#endif

struct ShadowDagInstanceGpu // 80 bytes
{
    float4 worldRow0;
    float4 worldRow1;
    float4 worldRow2;
    float4 worldSphere;
    uint   assetIndex;
    uint   flags;
    float  maxScale;
    uint   pad;
};

struct ShadowDagAssetGpu    // 64 bytes
{
    uint   levelOffset;
    uint   levelCount;
    uint   groupOffset;
    uint   groupCount;
    uint   clusterOffset;
    uint   clusterCount;
    uint   materialBase;
    uint   materialCount;
    float4 localSphere;
    float4 lodSphere;
};

struct ShadowDagClusterGpu  // 80 bytes
{
    float3 center;
    float  radius;
    float3 aabbMin;
    uint   vertexOffset;
    float3 aabbMax;
    uint   triangleOffset;
    int    refinedGroup;
    uint   parentGroup;
    uint   packedCounts;
    uint   packedMeta;
    float3 coneApex;
    uint   packedCone;
};

struct ShadowDagVertexGpu   // 16 bytes (compact shadow vertex: pos + half2 uv)
{
    float3 pos;
    uint   uvHalf;
};

struct ShadowDagMaterialGpu // 16 bytes
{
    uint  flags;
    uint  diffuseSlice;
    float alphaThreshold;
    uint  pad;
};

cbuffer ShadowDagCascadeCB : register(b1)
{
    row_major float4x4 CascadeViewProjRel;
    float3 PosAdjust;
    uint   ClampedPancake;
    float4 ClipPlanes[6];
    uint   HasClipPlanes;
    uint   ActiveIndexCount;
    uint   ActiveDispatchRowGroups;
    uint   IsParabolic;
    float4 ParabolaParam;
    float3 LightEyeWorld;
    float  ZNear;
    float  OrthoErrorWorld;
    float  PerspProjScale;
    float  ErrorTexels;
    uint   EnableConeCull;
    float3 LightRayDir;
    uint   CascadeFlags;
};

StructuredBuffer<ShadowDagInstanceGpu> ShadowDagInstances  : register(t0);
StructuredBuffer<ShadowDagClusterGpu>  ShadowDagClusters   : register(t1);
StructuredBuffer<ShadowDagVertexGpu>   ShadowDagVertices   : register(t2);
StructuredBuffer<ShadowDagMaterialGpu> ShadowDagMaterials  : register(t3);
StructuredBuffer<uint4>                VisibleSurvivorsSrv : register(t4);
StructuredBuffer<ShadowDagAssetGpu>    ShadowDagAssets     : register(t5);
#include "NaniteDiffuse.hlsli"

struct ShadowDagVSOut
{
    float4 position : SV_Position;
#if SHADOW_ALPHA_TEST
    float2 uv : TEXCOORD0;
    nointerpolation uint2 mat : TEXCOORD1;
#endif
#if SHADOW_PARABOLOID
    float hemiClip : SV_ClipDistance0;
#endif
};

ShadowDagVSOut VSShadowDagMain(uint vertexId : SV_VertexID)
{
    ShadowDagVSOut o = (ShadowDagVSOut)0;
    const uint slot = vertexId >> 8u;
    const uint localVert = vertexId & 255u;
    const uint4 sv = VisibleSurvivorsSrv[slot];
    const ShadowDagInstanceGpu inst = ShadowDagInstances[sv.x];
    const ShadowDagClusterGpu cl = ShadowDagClusters[sv.y];
    const ShadowDagVertexGpu v = ShadowDagVertices[cl.vertexOffset + localVert];

    const float3 rel = float3(dot(v.pos, inst.worldRow0.xyz) + (inst.worldRow0.w - PosAdjust.x),
                              dot(v.pos, inst.worldRow1.xyz) + (inst.worldRow1.w - PosAdjust.y),
                              dot(v.pos, inst.worldRow2.xyz) + (inst.worldRow2.w - PosAdjust.z));
    float4 clip = mul(float4(rel, 1.0f), CascadeViewProjRel);
#if SHADOW_PARABOLOID
    const float invW = abs(clip.w) > 1e-6f ? (1.0f / clip.w) : 1.0f;
    const float3 posP = clip.xyz * invW;
    const float lenP = length(posP);
    const float3 dirN = lenP > 1e-6f ? (posP / lenP) : float3(0.0f, 0.0f, ParabolaParam.y);
    const float3 shadowDir = dirN + float3(0.0f, 0.0f, ParabolaParam.y);
    const float denom = abs(shadowDir.z) > 1e-5f ? shadowDir.z : (ParabolaParam.y * 1e-5f);
    o.position.xy = shadowDir.xy / denom;
    o.position.z = ParabolaParam.x * lenP;
    o.position.w = clip.w;
    o.hemiClip = (ParabolaParam.y * clip.z) * 0.5f + 0.5f;
#else
    if (ClampedPancake != 0u)
    {
        clip.z = max(clip.z, 0.0f);
    }
    o.position = clip;
#endif
#if SHADOW_ALPHA_TEST
    o.uv = float2(f16tof32(v.uvHalf & 0xFFFFu), f16tof32(v.uvHalf >> 16u));
    const ShadowDagAssetGpu asset = ShadowDagAssets[inst.assetIndex];
    const uint matLocal = min(cl.packedMeta & 0xFFFFu, max(asset.materialCount, 1u) - 1u);
    const ShadowDagMaterialGpu mat = ShadowDagMaterials[asset.materialBase + matLocal];
    o.mat = uint2(mat.diffuseSlice, asuint(mat.alphaThreshold));
#endif
    return o;
}

#if SHADOW_ALPHA_TEST
void PSShadowDagAlphaTest(ShadowDagVSOut input)
{
    const uint slice = input.mat.x;
    const float4 texel = SampleDiffuseAtlas(input.uv, slice);
    if (!slice) discard;
    clip(texel.a - asfloat(input.mat.y));
}
#endif
