// SkyrimNanite - Unified VisBuffer HW opaque writer + SW VisBuffer merge (vs_5_0 / ps_5_0).
// HW writes uint visID = VIS_HW_FLAG | (survivorSlot << 8) | (localTri & 255).
// SW merges 1-based visID (bit 31 == 0) + saturated D32 depth.

#include "NaniteCommon.hlsli"
#include "NaniteVisCommon.hlsli"

#define VIS_MATERIAL_MISSING_DIFFUSE 1024u

StructuredBuffer<uint4>          Survivors   : register(t0);
StructuredBuffer<SnanGpuCluster> Clusters    : register(t1);
StructuredBuffer<SnanGpuVertex>  Vertices    : register(t2);
StructuredBuffer<NaniteInstance> Instances   : register(t4);
StructuredBuffer<NaniteMaterial> Materials   : register(t5);

// Bound to PS t0 so frame-level SurfaceMask1 on PS t6 is never clobbered.
ByteAddressBuffer                WorkStatePS : register(t0);

StructuredBuffer<uint>           VisDepth    : register(t19);
StructuredBuffer<uint>           VisPayload  : register(t20);
ByteAddressBuffer                PackedVis   : register(t21);

cbuffer NaniteDrawCB : register(b2)
{
    uint DrawBucket;
    uint DrawPhase;
    uint NormalBanks;
    uint MaterialOptions;
    float SnowStrength;
    float InvCanopyFadeDistance;
};

struct VisWriteVSOut
{
    float4 position : SV_Position;
    nointerpolation uint2 visMeta : TEXCOORD0; // (survivorSlot, survivorBucketLocalTriOffset)
};

VisWriteVSOut VisWriteVS(uint vertexId : SV_VertexID)
{
    const uint slot = vertexId >> 10u;
    const uint localVertex = vertexId & 1023u;
    const uint4 sv = Survivors[slot];
    const NaniteInstance inst = Instances[sv.x];
    const SnanGpuCluster c = Clusters[sv.y];
    const SnanGpuVertex v = Vertices[c.vertexOffset + localVertex];
    const uint materialIndex = min(ClusterMaterial(c), max(inst.materialCount, 1u) - 1u);
    const NaniteMaterial material = Materials[inst.materialBase + materialIndex];

    float3 worldPos = TransformPoint(inst, v.pos);
    [branch]
    if ((inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u && TreeWind.z > 0.0f)
        worldPos = ApplyTreeSway(inst, worldPos, 0.0f, false);

    VisWriteVSOut o;
    o.position = ObjectClip(worldPos);
    // Preserve missing-diffuse foliage opaque cull from NaniteDraw.hlsl.
    if (!MaterialDiffuseSlice(material) && (MaterialFlags(material) & VIS_MATERIAL_MISSING_DIFFUSE) &&
        (MaterialFlags(material) & MATERIAL_FLAG_FOLIAGE))
        o.position = 0.0f;
    o.visMeta = uint2(slot, sv.w);
    return o;
}

uint VisWritePS(VisWriteVSOut input, uint primId : SV_PrimitiveID) : SV_Target0
{
    uint windowTriBias = 0u;
    [branch]
    if (Param2 != 0u)
    {
        const uint localBase = WorkStatePS.Load(WS_BUCKET_BASE + ((DrawPhase - 1u) * NANITE_MAX_BUCKETS + DrawBucket) * 4u);
        const uint first = clamp(localBase, Param0, Param1);
        windowTriBias = first - localBase;
    }
    const uint localTri = (primId + windowTriBias) - input.visMeta.y;
    return VIS_HW_FLAG | (input.visMeta.x << 8u) | (localTri & 255u);
}

uint VisMergePS(float4 pos : SV_Position, out float depth : SV_Depth) : SV_Target0
{
    const uint pixel = uint(pos.y) * uint(ScreenWidth) + uint(pos.x);
    uint2 vis;
    [branch]
    if (Param4 != 0u)
        vis = PackedVis.Load2(pixel * 8u);
    else
        vis = uint2(VisPayload[pixel], VisDepth[pixel]);
    const uint id = vis.x;
    if (id == 0u) discard;
    // Keep the load in a local temporary to avoid the RTX 4080 SUPER FXC SV_Depth bug.
    depth = saturate(asfloat(vis.y));
    return id;
}
