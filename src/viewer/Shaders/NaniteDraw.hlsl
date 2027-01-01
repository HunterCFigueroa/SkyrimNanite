// SkyrimNanite - visible-triangle rasterization (vs_5_0 / ps_5_0).
//
// Indexed draw: SV_VertexID = survivor slot << 10 | local vertex (or unique wireframe corner).
// Non-indexed draw: one vertex per triangle corner.
//   SV_VertexID / 3 -> slot in this bucket's compacted VisibleTris range
//   record = uint2(instanceIndex, (clusterIndex << 8) | localTriangle)
//
// Pixel shader variants (compile-time defines):
//   NANITE_GBUFFER    = 1 -> SV_Target0 lit HDR color + SV_Target1 world normal (distant composite path)
//   NANITE_ALPHA_TEST = 1 -> alpha-tested buckets only (keeps early-Z for every opaque bucket)
//   NANITE_LIT_MAIN  = 1 -> unclipped lit pass, omit debug payload and user clip distance
//   NANITE_INSPECT   = 1 -> extra palette and depth target for the live comparison wipe
//   NANITE_MATERIAL  = 1 -> with NANITE_LIT_MAIN: authored surface data only, lit later by the installed renderer

#include "NaniteCommon.hlsli"

#ifndef NANITE_GBUFFER
#define NANITE_GBUFFER 0
#endif
#ifndef NANITE_ALPHA_TEST
#define NANITE_ALPHA_TEST 0
#endif
#ifndef NANITE_LIT_MAIN
#define NANITE_LIT_MAIN 0
#endif
#ifndef NANITE_MATERIAL
#define NANITE_MATERIAL 0
#endif
#ifdef NANITE_UNIFIED_VIS
#ifndef VIS_ENABLE_SNOW
#define VIS_ENABLE_SNOW 1
#endif
#ifndef VIS_ENABLE_EMIT
#define VIS_ENABLE_EMIT 1
#endif
#ifndef VIS_ENABLE_COMPLEX
#define VIS_ENABLE_COMPLEX 1
#endif
#endif

#ifdef NANITE_RESOLVE
StructuredBuffer<uint2>          SwSurvivors : register(t0);
#elif NANITE_INDEXED
StructuredBuffer<uint4>          Survivors   : register(t0);
#else
StructuredBuffer<uint2>          VisibleTris : register(t0);
#endif
StructuredBuffer<SnanGpuCluster> Clusters    : register(t1);
StructuredBuffer<SnanGpuVertex>  Vertices    : register(t2);
StructuredBuffer<uint>           Triangles   : register(t3);
StructuredBuffer<NaniteInstance> Instances   : register(t4);
#ifdef NANITE_RESOLVE
StructuredBuffer<NaniteMaterial> Materials   : register(t16);
StructuredBuffer<uint>           CellMask    : register(t17);
StructuredBuffer<InstanceBounds> Bounds      : register(t18);
#else
StructuredBuffer<NaniteMaterial> Materials   : register(t5);
ByteAddressBuffer                WorkState   : register(t6);
StructuredBuffer<uint>           CellMask    : register(t7); // VS only, like the bounds
StructuredBuffer<InstanceBounds> Bounds      : register(t8);
#endif
#include "NanitePlacement.hlsli"

// SceneBuilder marks failed atlas lookups. An intentionally untextured
// procedural material also has slice zero but keeps its vertex colour.
#define MATERIAL_MISSING_DIFFUSE 1024u
#define DRAW_MISSING_DIFFUSE 0x20000u
#define DRAW_DISTANT_OBJECT  0x40000u
#include "NaniteDiffuse.hlsli"
Texture2DArray<float4> GlowAtlas : register(t9);
Texture2DArray<float4> NormalAtlas : register(t12);
Texture2DArray<float4> NormalOverflow : register(t13);
// PS only. The vertex stage uses t5/t6 for geometry metadata.
Texture2DArray<float> SurfaceMask0 : register(t5);
Texture2DArray<float> SurfaceMask1 : register(t6);
StructuredBuffer<uint> LampGrid : register(t8);
SamplerState LeafAnisotropic : register(s2);
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
SamplerState AlphaLinearWrap : register(s1);
SamplerState AlphaSingleSided : register(s3);
#endif

cbuffer NaniteDrawCB : register(b2)
{
    uint DrawBucket;
    uint DrawPhase;
    uint NormalBanks;
    uint MaterialOptions; // bits 0 snow, 1 opaque normals, 2 source snow, 3 finer leaves, 4 leaf history, 8..31 projected RGB
    float SnowStrength;
    float InvCanopyFadeDistance;
};

cbuffer NaniteEmittanceCB : register(b3)
{
    float4 EmittanceColors[256]; // [0] = legacy global WindowGlow or (0,0,0) when XEMI catalog active; [1..255] = XEMI sources
};

struct VSOut
{
    float4 position : SV_Position;
    float3 worldPos : TEXCOORD0;
    float4 normal   : TEXCOORD1; // w holds the opaque projection mask
#if NANITE_ALPHA_TEST || (defined(NANITE_RESOLVE) && defined(SW_MASKED))
    float4 albedo   : TEXCOORD2;
#else
    float3 albedo   : TEXCOORD2;
#endif
#if !NANITE_LIT_MAIN
    float3 bary     : TEXCOORD3;
    nointerpolation uint4 ids : TEXCOORD4;   // instance, cluster, localTri, lodLevel | bucket << 8
#endif
    float2 uv       : TEXCOORD5;
#if NANITE_ALPHA_TEST
    nointerpolation uint3 mat : TEXCOORD6;   // diffuse slice, asuint(alphaThreshold), normal slice + tree leaf bit
#else
    nointerpolation uint4 mat : TEXCOORD6;   // diffuse, snow X, normal, snow Y
#endif
    float4 tangent : TEXCOORD7;
    float3 canopy  : TEXCOORD8; // direct sun, ambient, share of the final colour (OwnerWeight)
#if !NANITE_ALPHA_TEST
    nointerpolation float4 ownEmit : TEXCOORD9; // rgb = self-emissive color * scale, w = optional glow atlas slice
    nointerpolation uint surfaceGloss : TEXCOORD10;
#endif
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    nointerpolation uint alphaMaskFlags : TEXCOORD11; // bit 0: alpha test, bit 1: double sided
#endif
#if !NANITE_LIT_MAIN
    float  clipDist : SV_ClipDistance0;
#endif
};

float2 CanopyLighting(NaniteInstance inst, uint packed, float density, bool isLeaf)
{
    const float3 q = float3(packed & 15u, (packed >> 4u) & 15u, (packed >> 8u) & 15u) * (2.0f / 15.0f) - 1.0f;
    const float height = saturate(0.5f + 0.5f * q.z);
    // Soften the vertical axis so a high sun still reaches the lower crown's rim.
    const float3 wq = float3(dot(inst.world0.xyz, q), dot(inst.world1.xyz, q), dot(inst.world2.xyz, q));
    const float invScale = rsqrt(max(dot(inst.world0.xyz, inst.world0.xyz), 1e-8f));
    const float3 wqUnit = wq * invScale;
    float2 result = float2(1.0f, 1.0f);
    if (isLeaf)
    {
        // Narrow upper conical spires (pine treetops) taper inward well inside the wide lower-bough
        // AABB with no canopy above or beside them; broad deciduous upper rims keep full horizontal
        // self-shadowing, and mid/lower crown and inner core stay unchanged.
        const float spire = smoothstep(0.30f, 0.90f, q.z) * (1.0f - smoothstep(0.25f, 0.65f, length(q.xy)));
        const float3 wqSoft = float3(wqUnit.xy, wqUnit.z * lerp(0.45f, 1.0f, spire));
        const float sunSide = dot(wqSoft * rsqrt(dot(wqSoft, wqSoft) + 0.25f), SunDir);
        const float sunRamp = saturate(sunSide * 0.65f + 0.55f);
        float dirShadow = lerp(1.0f, lerp(0.28f, 1.0f, sunRamp), density * 0.85f);
        dirShadow = lerp(dirShadow, 1.0f, spire * saturate(SunDir.z * 4.0f) * 0.65f);
        const float outer = saturate(length(float3(q.xy, max(0.0f, q.z) * (1.0f + 0.45f * spire))));
        const float coreOcc = density * saturate((1.0f - outer) * (1.0f - 0.35f * height));
        result = float2(clamp((1.0f - coreOcc * 0.56f) * dirShadow, 0.18f, 1.0f),
                        clamp(1.0f - coreOcc * 0.38f, 0.62f, 1.0f));
    }
    else
    {
        // Soften negative q.z on bare lower trunks without stripping forest/cliff cast-shadow cover.
        const float3 barkWq = float3(wqUnit.xy, max(-0.25f, wqUnit.z) * 0.45f);
        const float barkSunSide = dot(barkWq * rsqrt(dot(barkWq, barkWq) + 0.25f), SunDir);
        const float barkSunRamp = saturate(barkSunSide * 0.65f + 0.55f);
        const float barkDirShadow = lerp(1.0f, lerp(0.46f, 1.0f, barkSunRamp), density * 0.85f);
        const float radial = saturate(length(q.xy));
        const float barkCover = density * saturate(1.0f - radial * 0.65f - 0.18f * height);
        result = float2(clamp((1.0f - barkCover * 0.58f) * barkDirShadow, 0.16f, 0.95f),
                        clamp(1.0f - barkCover * 0.40f, 0.56f, 0.95f));
    }
    return result;
}

#ifdef NANITE_RESOLVE
VSOut ResolveVertex(uint2 key, SnanGpuCluster c, uint localVertex)
{
    const uint instanceIndex = key.x;
#else
VSOut VSMain(uint vertexId : SV_VertexID)
{
#if NANITE_INDEXED
    const uint3 rec = Survivors[vertexId >> 10u].xyz;
    const uint instanceIndex = rec.x;
    const uint clusterIndex = rec.y;
    const SnanGpuCluster c = Clusters[clusterIndex];
    const uint key = vertexId & 1023u;
    uint localVertex = key;
#if !NANITE_LIT_MAIN
    uint localTri = 0;
    uint corner = 0;
    [branch]
    if (DebugMode == DEBUG_WIREFRAME || DebugMode == DEBUG_TRIANGLES)
    {
        localTri = key / 3u;
        corner = key - localTri * 3u;
        localVertex = (Triangles[c.triangleOffset + localTri] >> (corner * 8u)) & 255u;
    }
#endif
#else
    const uint triSlot = vertexId / 3;
    const uint corner = vertexId - triSlot * 3;
    const uint bucketBase = WorkState.Load(WS_BUCKET_BASE + ((DrawPhase - 1) * NANITE_MAX_BUCKETS + DrawBucket) * 4);
    const uint2 rec = VisibleTris[bucketBase + triSlot];

    const uint instanceIndex = rec.x;
    const uint clusterIndex = rec.y >> 8;
    const uint localTri = rec.y & 0xFF;

    const SnanGpuCluster c = Clusters[clusterIndex];
    const uint packedTri = Triangles[c.triangleOffset + localTri];
    const uint localVertex = (packedTri >> (corner * 8)) & 0xFF;
#endif
#endif
    const SnanGpuVertex v = Vertices[c.vertexOffset + localVertex];
    const NaniteInstance inst = Instances[instanceIndex];

    const uint materialIndex = min(ClusterMaterial(c), max(inst.materialCount, 1u) - 1);
    const NaniteMaterial material = Materials[inst.materialBase + materialIndex];

    VSOut o;
    o.worldPos = TransformPoint(inst, v.pos);
    const float4 vertexColor = UnpackRgba8(v.colorRgba8);
    o.normal.xyz = normalize(TransformNormal(inst, DecodeOctahedralSnorm16(v.octNormal)));
    // A mesh may be shared with STATs. Only a TREE placement gets canopy lighting and wind sway.
    const bool isTree = (inst.flags & INSTANCE_FLAG_TREE_PLACEMENT) != 0u;
#if NANITE_ALPHA_TEST
    const uint leafFlags = MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_FOLIAGE;
    const bool leafCard = (MaterialFlags(material) & (leafFlags | MATERIAL_FLAG_ALPHA_BLEND)) == leafFlags;
    const bool isTreeLeaf = isTree && leafCard;
    o.normal.w = 1.0f;
    o.albedo = material.baseColor * vertexColor;
#elif defined(NANITE_RESOLVE) && defined(SW_MASKED)
    const uint matFlags = MaterialFlags(material);
    const bool isAlphaTest = (matFlags & MATERIAL_FLAG_ALPHA_TEST) != 0u;
    const bool isDoubleSided = (matFlags & MATERIAL_FLAG_DOUBLE_SIDED) != 0u;
    const uint leafFlags = MATERIAL_FLAG_ALPHA_TEST | MATERIAL_FLAG_DOUBLE_SIDED | MATERIAL_FLAG_FOLIAGE;
    const bool leafCard = isAlphaTest && (matFlags & (leafFlags | MATERIAL_FLAG_ALPHA_BLEND)) == leafFlags;
    const bool isTreeLeaf = isTree && leafCard;
    o.alphaMaskFlags = (isAlphaTest ? 1u : 0u) | (isDoubleSided ? 2u : 0u);
    if (isAlphaTest)
    {
        o.normal.w = 1.0f;
        o.albedo = material.baseColor * vertexColor;
        o.ownEmit = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    else
    {
        o.normal.w = (matFlags & MATERIAL_FLAG_PROJECTION_ALPHA) ? vertexColor.a : 1.0f;
        if ((matFlags & MATERIAL_FLAG_OWN_EMIT) != 0u)
        {
            o.albedo = float4(vertexColor.rgb, 1.0f);
            const float ownScale = float(material.specGlossHalf >> 8u) * (8.0f / 255.0f);
            o.ownEmit = float4(material.baseColor.rgb * ownScale, float(material.specGlossHalf & 0xFFu));
        }
        else
        {
            o.albedo = float4(material.baseColor.rgb * vertexColor.rgb, 1.0f);
            o.ownEmit = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
#else
    const bool isTreeLeaf = false;
    o.normal.w = (MaterialFlags(material) & MATERIAL_FLAG_PROJECTION_ALPHA) ? vertexColor.a : 1.0f;
    if ((MaterialFlags(material) & MATERIAL_FLAG_OWN_EMIT) != 0u)
    {
        o.albedo = vertexColor.rgb;
        const float ownScale = float(material.specGlossHalf >> 8u) * (8.0f / 255.0f);
        o.ownEmit = float4(material.baseColor.rgb * ownScale, float(material.specGlossHalf & 0xFFu));
    }
    else
    {
        o.albedo = material.baseColor.rgb * vertexColor.rgb;
        o.ownEmit = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#endif
    const bool isSwayTree = (inst.flags & INSTANCE_FLAG_TREE_SWAY) != 0u;
    [branch]
    if (isSwayTree && TreeWind.z > 0.0f)
        o.worldPos = ApplyTreeSway(inst, o.worldPos, vertexColor.a, isTreeLeaf);
    o.position = ObjectClip(o.worldPos);
    const uint packed = v.aux >> 16u;
    const float density = float((packed >> 12u) & 15u) * (1.0f / 15.0f);
    o.canopy = float3(1.0f, 1.0f, OwnerWeight(Bounds[instanceIndex], instanceIndex));
#if !defined(NANITE_UNIFIED_VIS) || VIS_ENABLE_COMPLEX
    [branch]
    if (isTree && density > 0.0f)
    {
        o.canopy.xy = CanopyLighting(inst, packed, density, isTreeLeaf);
        // Ease the extra occlusion at the native shadow cutoff. Brightening
        // the tops of backlit crowns from below makes the far treeline glow.
        // Keep that view shaded, with the sky fill and leaf transmission intact.
        if (InvCanopyFadeDistance > 0.f)
        {
            const float3 ray = o.worldPos - CameraPos;
            const float range = length(ray);
            const float fade = smoothstep(0.875f, 1.125f, range * InvCanopyFadeDistance);
            float2 target = lerp(o.canopy.xy, float2(1.f, 1.f), fade * (isTreeLeaf ? 0.70f : 0.80f));
            if (isTreeLeaf)
            {
                const float3 direction = ray / max(1.f, range);
                const float sunPeak = max(SunColor.r, max(SunColor.g, SunColor.b));
                const float underside = smoothstep(0.07f, 0.17f, direction.z);
                const float backlit = smoothstep(-0.5f, 0.f, dot(direction, SunDir));
                const float shade = underside * backlit * smoothstep(0.1f, 0.6f, sunPeak);
                target = lerp(target, float2(o.canopy.x * (1.f - 0.20f * fade), o.canopy.y), shade);
            }
            o.canopy.xy = target;
        }
    }
#endif
#if !NANITE_LIT_MAIN
    o.bary = float3(corner == 0, corner == 1, corner == 2);
    o.ids = uint4(instanceIndex, clusterIndex, localTri, ClusterLodLevel(c) | (DrawBucket << 8));
#endif
    o.uv = UnpackHalf2(v.uvHalf);
#if NANITE_ALPHA_TEST
    o.mat = uint3(MaterialDiffuseSlice(material), asuint(material.alphaThreshold), material.bucketAndNormal >> 16);
    // ResolveNormalAtlas is per mesh. A single mesh can be instanced as
    // both TREE and STAT, including in a reflection or a diagnostic view.
    if (leafCard && (!isTree || NativeDetail == 0.f))
        o.mat.z = 0u;
    if (isTreeLeaf)
        o.mat.z |= 0x10000u;
#elif defined(NANITE_RESOLVE) && defined(SW_MASKED)
    if (isAlphaTest)
    {
        uint normSlice = material.bucketAndNormal >> 16;
        if (leafCard && (!isTree || NativeDetail == 0.f))
            normSlice = 0u;
        if (isTreeLeaf)
            normSlice |= 0x10000u;
        o.mat = uint4(MaterialDiffuseSlice(material), asuint(material.alphaThreshold), normSlice, 0u);
        o.surfaceGloss = 0u;
    }
    else
    {
        uint opaqueSlice = MaterialDiffuseSlice(material);
        if ((matFlags & MATERIAL_FLAG_EXTERNAL_GLOW) != 0u)
            opaqueSlice |= (material.specGlossHalf << 16u);
        const uint emittanceIdx = (inst.flags >> INSTANCE_FLAG_EMITTANCE_SHIFT) & 0xFFu;
        o.mat = uint4(opaqueSlice, asuint(inst.normal0.w),
                      (material.bucketAndNormal >> 16) | (emittanceIdx << 24u), asuint(inst.normal1.w));
        o.surfaceGloss = (matFlags & (MATERIAL_FLAG_EXTERNAL_GLOW | MATERIAL_FLAG_OWN_EMIT))
            ? 0u : ((GeometryOptions & 16u) && !(matFlags & MATERIAL_FLAG_ALPHA_BLEND)
                    ? asuint(material.alphaThreshold) : material.specGlossHalf);
        if (!MaterialDiffuseSlice(material) && (matFlags & MATERIAL_MISSING_DIFFUSE) &&
            (matFlags & MATERIAL_FLAG_FOLIAGE))
            o.position = 0.f;
    }
#else
    uint opaqueSlice = MaterialDiffuseSlice(material);
    if ((MaterialFlags(material) & MATERIAL_FLAG_EXTERNAL_GLOW) != 0u)
        opaqueSlice |= (material.specGlossHalf << 16u);
    const uint emittanceIdx = (inst.flags >> INSTANCE_FLAG_EMITTANCE_SHIFT) & 0xFFu;
    o.mat = uint4(opaqueSlice, asuint(inst.normal0.w),
                  (material.bucketAndNormal >> 16) | (emittanceIdx << 24u), asuint(inst.normal1.w));
    // Emissive materials reuse specGlossHalf for their glow scale and slice.
    o.surfaceGloss = (MaterialFlags(material) & (MATERIAL_FLAG_EXTERNAL_GLOW | MATERIAL_FLAG_OWN_EMIT))
        ? 0u : ((GeometryOptions & 16u) && !(MaterialFlags(material) & MATERIAL_FLAG_ALPHA_BLEND)
                ? asuint(material.alphaThreshold) : material.specGlossHalf);
    // A NIF can mark solid geometry as foliage too. Cull those triangles
    // before rasterization without introducing discard into the opaque PS.
    if (!MaterialDiffuseSlice(material) && (MaterialFlags(material) & MATERIAL_MISSING_DIFFUSE) &&
        (MaterialFlags(material) & MATERIAL_FLAG_FOLIAGE))
        o.position = 0.f;
#endif
    // Bits 17 and 18 are free between the tree-leaf bit (16) and the emittance index (24..31).
    if (MaterialFlags(material) & MATERIAL_MISSING_DIFFUSE) o.mat.z |= DRAW_MISSING_DIFFUSE;
    const uint instCell = Bounds[instanceIndex].cellIndex;
    const bool isLoadedCell = (instCell != NANITE_INVALID_CELL) &&
        (((CellMask[instCell >> 5u] >> (instCell & 31u)) & 1u) == 0u);
    if (!isTree && !isSwayTree && ((MaterialFlags(material) & MATERIAL_FLAG_FOLIAGE) == 0u) && !isLoadedCell)
        o.mat.z |= DRAW_DISTANT_OBJECT;
    const float3 t = DecodeOctahedralSnorm16(v.octTangent);
#if NANITE_INDEXED && NANITE_ALPHA_TEST
    // Pass the endpoints through unused high bits. No extra interpolator.
    o.mat.x |= rec.z & 0xffff0000u;
#endif
    o.tangent = float4(dot(inst.world0.xyz, t), dot(inst.world1.xyz, t), dot(inst.world2.xyz, t),
                       (v.aux & 1u ? -1.0f : 1.0f) * inst.normal2.w);
#if !NANITE_LIT_MAIN
    o.clipDist = EnableClipPlane != 0 ? dot(float4(o.worldPos, 1.0f), ClipPlane) : 1.0f;
#endif
    return o;
}

// ---------------------------------------------------------------------------
// Debug palettes
// ---------------------------------------------------------------------------
// Google "Turbo" colormap, polynomial approximation.
float3 Turbo(float t)
{
    t = saturate(t);
    const float4 kRedVec4 = float4(0.13572138f, 4.61539260f, -42.66032258f, 132.13108234f);
    const float4 kGreenVec4 = float4(0.09140261f, 2.19418839f, 4.84296658f, -14.18503333f);
    const float4 kBlueVec4 = float4(0.10667330f, 12.64194608f, -60.58204836f, 110.36276771f);
    const float2 kRedVec2 = float2(-152.94239396f, 59.28637943f);
    const float2 kGreenVec2 = float2(4.27729857f, 2.82956604f);
    const float2 kBlueVec2 = float2(-89.90310912f, 27.34824973f);
    const float4 v4 = float4(1.0f, t, t * t, t * t * t);
    const float2 v2 = v4.zw * v4.z;
    return float3(dot(v4, kRedVec4) + dot(v2, kRedVec2),
                  dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
                  dot(v4, kBlueVec4) + dot(v2, kBlueVec2));
}

float3 ApplyFog(float3 color, float3 worldPos)
{
    const float dist = length(worldPos - CameraPos);
    if (FogMode == FOG_MODE_SKYRIM)
    {
        // BSFogProperty: factor = min(pow(saturate((d - near) / (far - near)), power), clamp)
        const float t = saturate((dist - FogNear) / max(FogFar - FogNear, 1e-3f));
        const float f = min(pow(abs(t), max(FogPower, 1e-3f)), FogClamp);
        return lerp(color, lerp(FogColor, FogFarColor, f), f);
    }
    const float fog = 1.0f - exp(-dist * FogDensity);
    return lerp(color, FogColor, saturate(fog));
}

#if !NANITE_ALPHA_TEST && (!defined(NANITE_UNIFIED_VIS) || VIS_ENABLE_COMPLEX)
float SurfaceHighlight(VSOut input, float3 n, float bareSurface, float2 dx, float2 dy)
{
    const uint normalSlice = input.mat.z & 0xffffu;
    float highlight = 0.f;
    [branch] if (NativeDetail > 0.0f && input.surfaceGloss != 0u && normalSlice > 0u &&
                 normalSlice < NormalBanks * 2048u && bareSurface > 0.0f)
    {
        const float weight = NearDetailWeight(input.worldPos) * bareSurface;
        // The fallback strength already includes mean normal alpha. Use the
        // authored gloss exponent with conservative dielectric reflectance for
        // materials without a cached specular colour. Direct sun only, before fog.
        float2 spec = UnpackHalf2(input.surfaceGloss);
        [branch] if (GeometryOptions & 16u)
        {
            // Spatial gloss mask from the authored normal sheet. Use the diffuse
            // footprint, not derivatives calculated inside a material branch.
            if (normalSlice < 2048u)
                spec.x *= SurfaceMask0.SampleGrad(LinearWrap, float3(input.uv, normalSlice), dx, dy);
            else
                spec.x *= SurfaceMask1.SampleGrad(LinearWrap, float3(input.uv, normalSlice - 2048u), dx, dy);
        }
        const float3 eye = CameraPos - input.worldPos;
        const float3 h = SunDir + eye * rsqrt(max(dot(eye, eye), 1e-8f));
        const float ndh = saturate(dot(n, h) * rsqrt(max(dot(h, h), 1e-8f)));
        if (dot(n, eye) > 0.0f) highlight = 0.04f * spec.x * pow(ndh, spec.y) * weight;
    }
    return highlight;
}
#endif

// Optional isolated approximation. Only unshadowed, fixed point sources.
// Smooth finite falloff, no ambient lift or contribution from behind a surface.
float3 StaticIrradiance(float3 pos, float3 n)
{
    const float weight = 1.f - smoothstep(17408.f, 22528.f, length(pos.xy - CameraPos.xy));
    const int2 tile = int2(floor(pos.xy / 2048.f)) + 256;
    if (weight <= 0 || any(tile < 0) || any(tile >= 512)) return 0.f;
    const uint header = LampGrid[tile.y * 512 + tile.x];
    float3 total = 0.f;
    [loop] for (uint i = 0; i < (header >> 24u); ++i)
    {
        const uint start = LampGrid[(header & 0xffffffu) + i];
        const float3 delta = asfloat(uint3(LampGrid[start], LampGrid[start + 1], LampGrid[start + 2])) - pos;
        const float d2 = dot(delta, delta);
        const float atten = 1.f - d2 * asfloat(LampGrid[start + 3]);
        if (atten <= 0.f) continue;
        const float ndl = saturate(dot(delta, n) * rsqrt(max(d2, 1e-6f)));
        const float3 rgb = float3((LampGrid[start + 4] >> uint3(0,8,16)) & 255u) / 255.f;
        total += rgb * rgb * (asfloat(LampGrid[start + 5]) * ndl * atten * atten);
    }
    return weight * total;
}

float3 ShadeLit(float3 albedo, float3 n, float3 worldPos, float canopySun, float canopyAmbient, bool isTreeLeaf,
                bool isDistantObject, float3 emission, float highlight)
{
    const float terrain = TerrainLight(worldPos);
    // Leaf atlas sheets pack bare brown twigs alongside green needles; damp desaturated twig
    // sun/ambient while sparing saturated golden/orange autumn leaves (low b/r), and compensate
    // green needles for BC3 mip bleed from adjacent twigs.
    const float isWoodTwig = isTreeLeaf
        ? smoothstep(0.03f, 0.16f, (albedo.r - albedo.g) / max(albedo.r, 0.05f)) *
          smoothstep(0.32f, 0.46f, albedo.b / max(albedo.r, 0.05f)) *
          (1.0f - smoothstep(0.45f, 0.75f, albedo.g))
        : 0.0f;
    const float isGreenNeedle = isTreeLeaf
        ? smoothstep(0.01f, 0.12f, (albedo.g - albedo.r) / max(albedo.g, 0.05f))
        : 0.0f;
    float3 litAlbedo = albedo * lerp(float3(1.0f, 1.0f, 1.0f), float3(0.950f, 1.030f, 1.000f), isGreenNeedle);
    if (isTreeLeaf)
        litAlbedo = AdjustFoliageColor(litAlbedo, FoliageColorAdjust.x, FoliageColorAdjust.y);
    else if (isDistantObject)
        litAlbedo = AdjustFoliageColor(litAlbedo, ObjectColorAdjust.x, ObjectColorAdjust.y);
    const float effSun = canopySun * lerp(1.0f, 0.52f, isWoodTwig);
    const float rawNdl = dot(n, SunDir);
    // Lift deeply shadowed, back-facing crown interiors under strong sun without
    // brightening sunlit tops or inflating dusk/night foliage ambient.
    const float sunPeak = max(SunColor.r, max(SunColor.g, SunColor.b));
    const float sunStrength = smoothstep(0.10f, 0.60f, sunPeak);
    // The coarse crown's extra sky fill can cancel the occlusion of its
    // inner branches. Recover the cover from CanopyLighting, leaving the
    // open rim, thin canopies and the night ambient response alone.
    const float cover = isTreeLeaf ? NearDetailWeight(worldPos) * saturate((1.f - canopyAmbient) / 0.38f) : 0.f;
    const float shadowLeafFill = isTreeLeaf
        ? lerp(1.0f, 1.42f, sunStrength * saturate(1.0f - canopySun * 1.35f) * (1.0f - smoothstep(-0.15f, 0.25f, rawNdl)) * (1.f - cover))
        : 1.0f;
    const float effAmb = canopyAmbient * lerp(1.0f, 0.84f, isWoodTwig) * shadowLeafFill;
    const float ndl = saturate(rawNdl) * terrain * effSun;
    const float3 ambient = EvaluateAmbient(n, n.z * 0.5f + 0.5f) * effAmb;
    float3 color = litAlbedo * (SunColor * ndl + ambient * AmbientStrength);
#if !NANITE_ALPHA_TEST
    color += SunColor * (ndl * highlight);
#endif
    [branch]
    if (isTreeLeaf)
    {
        const float leafWeight = 1.0f - isWoodTwig;
        const float3 viewDir = normalize(CameraPos - worldPos);
        const float3 halfVec = SunDir + viewDir;
        const float halfLenSq = dot(halfVec, halfVec);
        const float ndh = halfLenSq > 1e-6f ? saturate(dot(n, halfVec * rsqrt(halfLenSq))) : 0.0f;
        const float leafSpec = pow(ndh, 14.0f) * 0.05f * ndl * leafWeight;
        const float glint = pow(ndh, 28.0f) * 0.090f * ndl * isGreenNeedle;
        const float luma = max(dot(litAlbedo, float3(0.299f, 0.587f, 0.114f)), 0.06f);
        const float3 sssTint = float3(
            lerp(1.0f, clamp(litAlbedo.r / luma, 0.78f, 1.12f), 0.35f),
            lerp(1.0f, clamp(litAlbedo.g / luma, 0.92f, 1.38f), 0.45f),
            lerp(1.0f, clamp(litAlbedo.b / luma, 0.88f, 1.15f), 0.25f));
        const float backNdl = saturate(-dot(n, SunDir));
        const float forwardScatter = pow(saturate(dot(-viewDir, SunDir)), 3.0f);
        const float sss = (0.16f * backNdl + 0.10f * forwardScatter) * terrain * lerp(0.35f, 1.0f, canopySun) * leafWeight * sunStrength;
        color += litAlbedo * SunColor * (leafSpec + sssTint * sss)
               + SunColor * lerp(float3(1.0f, 1.0f, 1.0f), litAlbedo, 0.20f) * glint;
    }
#if !defined(NANITE_UNIFIED_VIS) || VIS_ENABLE_COMPLEX
    [branch] if (GeometryOptions & 8u)
        color += litAlbedo * StaticIrradiance(worldPos, n);
#endif
    color += emission;
    return ApplyFog(color, worldPos);
}

#if NANITE_MATERIAL
// Layout read by tools/native_lighting/NativeResolve.hlsl.
struct PSOut
{
    float4 albedo   : SV_Target0; // authored colour without the vertex tint
    float4 normals  : SV_Target1; // octahedral shading normal, vertex normal
    float4 emission : SV_Target2;
    float4 vertex   : SV_Target3; // vertex tint, gloss
    float2 specular : SV_Target4; // colour scale, shininess
#if NANITE_INSPECT
    float4 inspection : SV_Target5;
#endif
};
#else
struct PSOut
{
    float4 color  : SV_Target0;
#if NANITE_INSPECT
    float4 inspection : SV_Target2;
#endif
#if NANITE_GBUFFER
    float4 normal : SV_Target1;   // world-space normal * 0.5 + 0.5 (R10G10B10A2_UNORM)
#endif
};
#endif

#if defined(PHOTO_GATHER)
// Survey before the alpha test. A perforation lost in the cooked atlas must
// still request its original sheet. Stripe the atomics across 16 counters.
RWBuffer<uint> TextureDemand : register(u2);
Texture2D<float> SurveyOpaque : register(t16);
Texture2D<float> SurveyScene : register(t17);
bool NeedsTexture(float4 position)
{
    const int3 pixel = int3(position.xy, 0);
    // Both draws use the same VS and 32-bit reverse-Z depth. Leave a
    // margin for nearly coincident surfaces and D24 projection precision.
    if (position.z + 1e-7f < SurveyOpaque.Load(pixel)) return false;
    if (Phase == 0u) return true;
    const float scene = SurveyScene.Load(pixel);
    const float z = mad(scene, asfloat(Param0), asfloat(Param1));
    return scene >= 1.0f || position.z + 1e-6f >= z;
}
void RequestSource(uint key, uint stripe, float footprint, float scale)
{
    // Bound the smaller texture dimension needed for minification. One
    // extra mip protects the boundary and small camera jitter. The source
    // pass uses the same UV derivatives and the DDS's own mip pyramid.
    const uint pixels = (uint)ceil(min(16384.0f, 2.0f * scale / max(footprint, 1e-8f)));
    InterlockedMax(TextureDemand[stripe * 8192u + key], pixels);
}
#elif defined(PHOTO_SOURCE)
// SM5 needs literal texture indices. Each array groups DDS mip chains of
// identical format and dimensions. Slot zero in the table retains the SATL.
Buffer<uint> SourceKeys : register(t16);
Texture2DArray<float4> SourcePages[80] : register(t17);
float4 ReadSource(uint code, float2 uv, float2 dx, float2 dy, SamplerState state)
{
    const float3 tc = float3(uv, code & 2047u);
#define PAGE(n) case n: return SourcePages[n].SampleGrad(state, tc, dx, dy);
#define EIGHT(n) PAGE(n) PAGE(n+1) PAGE(n+2) PAGE(n+3) PAGE(n+4) PAGE(n+5) PAGE(n+6) PAGE(n+7)
    [forcecase] switch ((code >> 16u) - 1u)
    {
        EIGHT(0) EIGHT(8) EIGHT(16) EIGHT(24) EIGHT(32)
        EIGHT(40) EIGHT(48) EIGHT(56) EIGHT(64) EIGHT(72)
        default: return 0;
    }
#undef EIGHT
#undef PAGE
}
#elif defined(NANITE_STREAMED_MATERIALS) && !defined(PHOTO_GATHER) && !defined(PHOTO_SOURCE) && !NANITE_ALPHA_TEST
// Pure D3D11.0 SM5.0 demand-streamed material page cache. Slot 0 retains the resident .satl fallback.
Buffer<uint> StreamedMatKeys : register(t24);
Texture2DArray<float4> StreamedMatBanks[32] : register(t25);
RWBuffer<uint> StreamedMatDemand : register(u7);
float4 ReadStreamedMat(uint code, float2 uv, float2 dx, float2 dy, SamplerState state)
{
    const float3 tc = float3(uv, code & 2047u);
#define SM_PAGE(n) case n: return StreamedMatBanks[n].SampleGrad(state, tc, dx, dy);
#define SM_EIGHT(n) SM_PAGE(n) SM_PAGE(n+1) SM_PAGE(n+2) SM_PAGE(n+3) SM_PAGE(n+4) SM_PAGE(n+5) SM_PAGE(n+6) SM_PAGE(n+7)
    [forcecase] switch ((code >> 16u) - 1u)
    {
        SM_EIGHT(0) SM_EIGHT(8) SM_EIGHT(16) SM_EIGHT(24)
        default: return 0;
    }
#undef SM_EIGHT
#undef SM_PAGE
}
void RequestStreamedMat(uint key, uint stripe, float footprint, float scale)
{
    const uint pixels = (uint)ceil(min(4096.0f, scale / max(footprint, 1e-8f)));
    InterlockedMax(StreamedMatDemand[stripe * 8192u + key], pixels);
}
#endif

// Read XY and reconstruct positive Z. This also handles BC5 sources baked into the BC3 normal atlas.
float3 SurfaceNormal(VSOut input, float3 n, bool treeLeaf, float detail, float2 dx, float2 dy)
{
    const uint slice = input.mat.z & 0xffffu;
    [branch]
    if (slice != 0u && slice < NormalBanks * 2048u && (!treeLeaf || detail > 0.f))
    {
        float2 xy;
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
        const bool isAlphaTest = (input.alphaMaskFlags & 1u) != 0u;
        const bool isDoubleSided = (input.alphaMaskFlags & 2u) != 0u;
#endif
#if defined(PHOTO_SOURCE)
        const uint source = SourceKeys[4096u + slice];
        [branch] if (source)
        {
            xy = ReadSource(source, input.uv, dx, dy, LinearWrap).rg;
            if (source & 0x8000u) xy = xy * 0.5f + 0.5f; // BC5_SNORM
        }
        else
#elif defined(NANITE_STREAMED_MATERIALS) && !defined(PHOTO_GATHER) && !NANITE_ALPHA_TEST
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
        const uint streamed = isAlphaTest ? 0u : StreamedMatKeys[4096u + slice];
#else
        const uint streamed = StreamedMatKeys[4096u + slice];
#endif
        [branch] if (streamed)
        {
            xy = ReadStreamedMat(streamed, input.uv, dx, dy, LinearWrap).rg;
            if (streamed & 0x8000u) xy = xy * 0.5f + 0.5f; // BC5_SNORM
        }
        else
#endif
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
        {
            [branch]
            if (!isAlphaTest)
            {
                if (slice < 2048u)
                    xy = NormalAtlas.SampleGrad(LinearWrap, float3(input.uv, float(slice)), dx, dy).rg;
                else
                    xy = NormalOverflow.SampleGrad(LinearWrap, float3(input.uv, float(slice - 2048u)), dx, dy).rg;
            }
            else if (isDoubleSided)
            {
                if (slice < 2048u)
                    xy = NormalAtlas.SampleGrad(AlphaLinearWrap, float3(input.uv, float(slice)), dx, dy).rg;
                else
                    xy = NormalOverflow.SampleGrad(AlphaLinearWrap, float3(input.uv, float(slice - 2048u)), dx, dy).rg;
            }
            else
            {
                if (slice < 2048u)
                    xy = NormalAtlas.SampleGrad(AlphaSingleSided, float3(input.uv, float(slice)), dx, dy).rg;
                else
                    xy = NormalOverflow.SampleGrad(AlphaSingleSided, float3(input.uv, float(slice - 2048u)), dx, dy).rg;
            }
        }
#else
        [branch]
        if (slice < 2048u)
            xy = NormalAtlas.SampleGrad(LinearWrap, float3(input.uv, slice), dx, dy).rg;
        else
            xy = NormalOverflow.SampleGrad(LinearWrap, float3(input.uv, slice - 2048u), dx, dy).rg;
#endif
        // Keep the authored crown direction dominant. Full leaf normals
        // increased subpixel variation on minified pine branches.
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
        const float strength = treeLeaf ? 0.5f * detail :
            (NANITE_MATERIAL || ((input.alphaMaskFlags & 1u) == 0u && (MaterialOptions & 2u)) ? 1.0f : 0.75f);
#else
        const float strength = treeLeaf ? 0.5f * detail :
            (NANITE_MATERIAL || (!NANITE_ALPHA_TEST && (MaterialOptions & 2u)) ? 1.0f : 0.75f);
#endif
        xy = (xy * 2.0f - 1.0f) * strength;
        const float3 axis = input.tangent.xyz - n * dot(n, input.tangent.xyz);
        const float3 t = axis * rsqrt(max(dot(axis, axis), 1e-8f));
        const float3 b = cross(n, t) * (input.tangent.w < 0 ? -1.0f : 1.0f);
        const float z = sqrt(max(1.0f - dot(xy, xy), 0.01f));
        n = normalize(t * xy.x + b * xy.y + n * z);
    }
    return n;
}

float4 ReadSurface(uint slice, float2 uv, float2 dx, float2 dy, SamplerState state)
{
    float4 texel;
#if defined(PHOTO_SOURCE)
    const uint source = SourceKeys[min(slice, 4095u)];
    [branch] if (source)
        texel = ReadSource(source, uv, dx, dy, state);
    else
#elif defined(NANITE_STREAMED_MATERIALS) && !defined(PHOTO_GATHER) && !NANITE_ALPHA_TEST
    const uint streamed = StreamedMatKeys[min(slice, 4095u)];
    [branch] if (streamed)
        texel = ReadStreamedMat(streamed, uv, dx, dy, state);
    else
#endif
    [branch] if (slice >= 2048u)
        texel = OverflowAtlas.SampleGrad(state, float3(uv, slice - 2048u), dx, dy);
    else
        texel = DiffuseAtlas.SampleGrad(state, float3(uv, slice), dx, dy);
    return texel;
}
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
float4 ReadSurfaceAtlas(uint slice, float2 uv, float2 dx, float2 dy, SamplerState state)
{
    float4 texel;
    [branch] if (slice >= 2048u)
        texel = OverflowAtlas.SampleGrad(state, float3(uv, float(slice - 2048u)), dx, dy);
    else
        texel = DiffuseAtlas.SampleGrad(state, float3(uv, float(slice)), dx, dy);
    return texel;
}
#endif

#if NANITE_INSPECT
// Both rasterizers identify a triangle by instance, cluster and local primitive.
// The optional extra target never enters the forward lighting or native material buffers.
float3 GeometryColor(uint mode, uint3 ids, float3 n, bool software)
{
    const float ndl = dot(n, SunDir);
    if (mode == DEBUG_TRIANGLES)
        return TriangleColor(ids, ndl);
    if (mode == DEBUG_CLUSTER_ID)
        return HashColor(ids.y * 2654435761u + ids.x) * (0.55f + 0.45f * saturate(ndl));
    const float3 path = software ? float3(1.f, 0.42f, 0.035f) : float3(0.06f, 0.32f, 0.82f);
    return path * (0.65f + 0.35f * saturate(ndl));
}
#endif

#ifdef NANITE_UNIFIED_VIS
PSOut ShadeVisible(VSOut input, bool frontFace, VSOut neighborX, VSOut neighborY, float2 stepXY, uint3 visibleIds, bool isSoftware)
#elif defined(NANITE_RESOLVE)
PSOut ShadeVisible(VSOut input, bool frontFace, VSOut neighborX, VSOut neighborY, float2 stepXY, uint3 visibleIds)
#else
#if defined(NANITE_STREAMED_MATERIALS) && !NANITE_ALPHA_TEST && !defined(PHOTO_GATHER) && !defined(PHOTO_SOURCE)
[earlydepthstencil]
#endif
PSOut PSMain(VSOut input, bool frontFace : SV_IsFrontFace)
#endif
{
    float3 n = normalize(input.normal.xyz);
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    const bool isAlphaTest = (input.alphaMaskFlags & 1u) != 0u;
    const bool isDoubleSided = (input.alphaMaskFlags & 2u) != 0u;
    const bool treeLeaf = isAlphaTest && (input.mat.z & 0x10000u) != 0u;
#else
    // On a two-sided leaf, both faces use the same authored canopy normal.
    const bool treeLeaf = NANITE_ALPHA_TEST && (input.mat.z & 0x10000u) != 0;
#endif
    if (!frontFace && !treeLeaf)
    {
        n = -n;
    }

    const uint slice = input.mat.x & 0xffffu;
    const float leafDetail = treeLeaf ? NearDetailWeight(input.worldPos) : 0.f;
    const float footprint = treeLeaf ? NeedleFootprint(MaterialOptions, 0.55f) : 1.0f;
#ifdef NANITE_RESOLVE
    const float2 dx = (neighborX.uv - input.uv) * stepXY.x;
    const float2 dy = (neighborY.uv - input.uv) * stepXY.y;
#else
    const float2 dx = ddx(input.uv);
    const float2 dy = ddy(input.uv);
#endif
#if defined(PHOTO_GATHER)
    const float grad = max(length(dx), length(dy));
    const uint stripe = (uint(input.position.x) + uint(input.position.y) * 7u) & 15u;
    // Cover 4x anisotropic filtering with a -0.585 bias, and either
    // foliage setting, without re-surveying when the checkbox changes.
    const float leafScale = NearDetailWeight(input.worldPos) > 0.f ? 12.f : 4.f;
    const float scale = NANITE_ALPHA_TEST ? (treeLeaf ? leafScale : 1.f) : ((MaterialOptions & 2u) ? 6.f : 1.f);
    [branch] if (NeedsTexture(input.position))
    {
        if (slice && slice < 4096u) RequestSource(slice, stripe, grad, scale);
        const uint normalKey = treeLeaf && leafDetail == 0.f ? 0u : input.mat.z & 0xffffu;
        if (normalKey && normalKey < NormalBanks * 2048u)
            RequestSource(normalKey + 4096u, stripe, grad, scale);
    }
#elif defined(NANITE_STREAMED_MATERIALS) && !defined(PHOTO_SOURCE) && !NANITE_ALPHA_TEST
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    [branch] if (!isAlphaTest)
#endif
    {
        const float smMajor = max(length(dx), length(dy));
        const float smMinor = min(length(dx), length(dy));
        const float smFootprint = max(smMinor, smMajor * 0.25f);
        const uint smStripe = (uint(input.position.x) + uint(input.position.y) * 7u) & 15u;
        const float smScale = (MaterialOptions & 2u) ? 1.5f : 1.25f;
        if (slice && slice < 4096u) RequestStreamedMat(slice, smStripe, smFootprint, smScale);
        const uint smNormKey = input.mat.z & 0xffffu;
        if (smNormKey && smNormKey < NormalBanks * 2048u)
            RequestStreamedMat(smNormKey + 4096u, smStripe, smFootprint, smScale);
    }
#endif
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    float4 texel;
    [branch] if (!isAlphaTest)
        texel = ReadSurface(slice, input.uv, dx, dy, LinearWrap);
    else if (isDoubleSided)
        texel = ReadSurfaceAtlas(slice, input.uv, dx * footprint, dy * footprint, AlphaLinearWrap);
    else
        texel = ReadSurfaceAtlas(slice, input.uv, dx * footprint, dy * footprint, AlphaSingleSided);
    [branch] if (isAlphaTest && leafDetail > 0.f && slice)
    {
        const float roundness = 2.f * abs(dx.x * dy.y - dx.y * dy.x) / max(dot(dx, dx) + dot(dy, dy), 1e-20f);
        const float weight = leafDetail * (1.f - smoothstep(0.8f, 1.f, roundness));
        [branch] if (weight > 0.f)
        {
            const float leafFootprint = NeedleFootprint(MaterialOptions, 1.f);
            const float4 leaf = ReadSurfaceAtlas(slice, input.uv, dx * leafFootprint, dy * leafFootprint, LeafAnisotropic);
            texel = lerp(texel, leaf, weight);
        }
    }
    const bool missing = !slice && (input.mat.z & DRAW_MISSING_DIFFUSE);
    float4 tex;
    float4 albedo;
    if (isAlphaTest)
    {
        tex = slice > 0 ? texel : float4(1.0f, 1.0f, 1.0f, 1.0f);
        albedo = input.albedo * tex;
    }
    else
    {
        tex = slice > 0 ? texel : (missing ? float4(0.18f, 0.17f, 0.15f, 1.f) : 1.f);
        albedo = float4(input.albedo.rgb * tex.rgb, 1.0f);
    }
    float3 authored = tex.rgb;
#else
    float4 texel = ReadSurface(slice, input.uv, dx * footprint, dy * footprint, LinearWrap);
#if NANITE_ALPHA_TEST
    [branch] if (leafDetail > 0.f && slice)
    {
        // Twice the UV parallelogram area divided by squared gradient lengths
        // is 1 for round footprints and falls to 0.8 at 2:1 elongation.
        // Preserve the calibrated face-on mip. At grazing angles filter along
        // the long axis instead of sharpening the whole card another mip.
        const float roundness = 2.f * abs(dx.x * dy.y - dx.y * dy.x) / max(dot(dx, dx) + dot(dy, dy), 1e-20f);
        const float weight = leafDetail * (1.f - smoothstep(0.8f, 1.f, roundness));
        [branch] if (weight > 0.f)
        {
            const float leafFootprint = NeedleFootprint(MaterialOptions, 1.f);
            const float4 leaf = ReadSurface(slice, input.uv, dx * leafFootprint, dy * leafFootprint, LeafAnisotropic);
            texel = lerp(texel, leaf, weight);
        }
    }
#endif
    const bool missing = !slice && (input.mat.z & DRAW_MISSING_DIFFUSE);
#if NANITE_ALPHA_TEST
    if (missing) discard;
    const float4 tex = slice > 0 ? texel : float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 albedo = input.albedo * tex;
#else
    const float4 tex = slice > 0 ? texel : (missing ? float4(0.18f, 0.17f, 0.15f, 1.f) : 1.f);
    float4 albedo = float4(input.albedo * tex.rgb, 1.0f);
#endif
    float3 authored = tex.rgb;
#endif
#if NANITE_ALPHA_TEST
    // Shared screen-space rank is independent of draw, phase, front face
    // and animation time. Only overlapping DAG cuts pay the dither cost.
    const uint endpoints = input.mat.x >> 16;
    [branch] if (endpoints)
    {
        const float noise = frac(52.982f * frac(dot(floor(input.position.xy), float2(.06711056f, .00583715f))));
        const uint rank = min(uint(noise * 127.0f), 126u);
        if (rank < (endpoints & 127u) || rank >= 127u - (endpoints >> 8))
            discard;
    }
    if (albedo.a < asfloat(input.mat.y))
    {
        discard;
    }
#endif

    const float3 vertexNormal = n;
    // Explicit gradients were captured before discarding empty card texels.
    n = SurfaceNormal(input, n, treeLeaf, leafDetail, dx, dy);
    float highlight = 0.f;
#if !NANITE_ALPHA_TEST
    float bareSurface = 1.f;
#if !defined(NANITE_UNIFIED_VIS) || VIS_ENABLE_SNOW
    // A winning STAT projection applies per placement. Derivatives precede the texture branch
    // so neighboring bare, snowy and second-bank surfaces can share a pixel quad.
    // The game's snow layer binds the rock's own normal map: ledges fill, cracks stay bare.
    const float snowSlope = n.z * input.normal.w;
#ifndef NANITE_RESOLVE
    const float snowSlopeWidth = fwidth(snowSlope);
    const float2 projDx = ddx(input.worldPos.xy);
    const float2 projDy = ddy(input.worldPos.xy);
#endif
    [branch]
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    if (!isAlphaTest && (MaterialOptions & 1u) != 0u && asfloat(input.mat.w) != 0.0f)
#else
    if ((MaterialOptions & 1u) != 0u && asfloat(input.mat.w) != 0.0f)
#endif
    {
#ifdef NANITE_RESOLVE
        // Never mix unrelated surfaces from adjacent visibility pixels.
        const float2 projDx = (neighborX.worldPos.xy - input.worldPos.xy) * stepXY.x;
        const float2 projDy = (neighborY.worldPos.xy - input.worldPos.xy) * stepXY.y;
        const float face = frontFace ? 1.f : -1.f;
        const float sx = SurfaceNormal(neighborX, face * normalize(neighborX.normal.xyz), false, 0.f, dx, dy).z;
        const float sy = SurfaceNormal(neighborY, face * normalize(neighborY.normal.xyz), false, 0.f, dx, dy).z;
        const float snowSlopeWidth = abs(sx * neighborX.normal.w - snowSlope) + abs(sy * neighborY.normal.w - snowSlope);
#endif
        // EncodeSnowMaterial marks a static's own material with a negative first value.
        // EncodeSnowProjection (older caches) folds the light/heavy class and the static's
        // slope restriction into one bias. Both project vertically.
        const float2 projection = asfloat(input.mat.yw);
        const uint2 p = uint2(abs(projection));
        const uint noiseSlice = p.x >> 12;
        const bool own = projection.x < 0.f;
        const float bias = (own ? float(p.x >> 2u & 1023u) / 256.0f : float(p.x & 4095u) / 1024.0f) - 1.0f;
        const float scale = own ? float(p.y >> 2u & 1023u) / 256.0f : float(p.y & 4095u) / 1024.0f;
        const float bumps = own ? float((p.x & 3u) << 2u | (p.y & 3u)) / 10.0f : 0.4f;
        float noise = 0.0f;
        [branch]
        if (noiseSlice != 0u)
        {
            const float uvScale = rcp(max(float(p.y >> 12), 1.0f));
            const float2 uv = input.worldPos.xy * uvScale;
            [branch]
            if (noiseSlice < 2048u)
                noise = DiffuseAtlas.SampleGrad(LinearWrap, float3(uv, noiseSlice), projDx * uvScale, projDy * uvScale).r;
            else
                noise = OverflowAtlas.SampleGrad(LinearWrap, float3(uv, noiseSlice - 2048u), projDx * uvScale, projDy * uvScale).r;
        }
        // The game tests the bumped normal against the noise and cuts every texel off hard.
        // Soften that cut across about a pixel only: anything wider rounds the ledges into patches.
        const float width = 0.35f * snowSlopeWidth + 0.01f;
        // Both classes of older caches keep their strength curves. At 1 the layer covers fully.
        const float deposit = projection.y < 0.f ? SnowStrength : SnowStrength * (2.f - SnowStrength);
        const float coverage = deposit * smoothstep(-width, width, snowSlope - bias - scale * noise);
        bareSurface = 1.f - coverage;
        // The layer has its own texture, and its material flattens or deepens the rock's bumps.
        const float3 upright = vertexNormal * dot(n, vertexNormal);
        n = normalize(lerp(n, normalize(upright + bumps * (n - upright)), coverage));
        const float detail = dot(tex.rgb, float3(0.299f, 0.587f, 0.114f));
        const float3 snow = (MaterialOptions & 4u)
            ? float3((MaterialOptions >> uint3(8, 16, 24)) & 255u) * (1.0f / 255.0f)
            : float3(0.82f, 0.87f, 0.93f) * (0.75f + 0.25f * detail);
        albedo.rgb = lerp(albedo.rgb, snow * input.albedo.rgb, coverage);
        authored = lerp(authored, snow, coverage);
    }
#endif
#if !NANITE_MATERIAL && (!defined(NANITE_UNIFIED_VIS) || VIS_ENABLE_COMPLEX)
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    if (!isAlphaTest)
        highlight = SurfaceHighlight(input, n, bareSurface, dx, dy);
#else
    highlight = SurfaceHighlight(input, n, bareSurface, dx, dy);
#endif
#endif
#endif

    float3 windowEmission = float3(0.0f, 0.0f, 0.0f);
#if !NANITE_ALPHA_TEST && (!defined(NANITE_UNIFIED_VIS) || VIS_ENABLE_EMIT)
    const float2 glowDx = dx;
    const float2 glowDy = dy;
    const uint glowPacked = input.mat.x >> 16u;
    const float3 emitRgb = EmittanceColors[input.mat.z >> 24u].rgb;
    [branch]
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    if (!isAlphaTest && glowPacked != 0u && any(emitRgb > 0.0f))
#else
    if (glowPacked != 0u && any(emitRgb > 0.0f))
#endif
    {
        const uint glowSlice = glowPacked & 0xFFu;
        const float emissive = float(glowPacked >> 8u) * (4.0f / 255.0f);
        const float3 glowMask = GlowAtlas.SampleGrad(LinearWrap, float3(input.uv, float(glowSlice)), glowDx, glowDy).rgb;
        // Linear UNORM glow map with a 0.04 noise floor so dark BC1 wood trim/mullions stay strictly
        // zero while darker vanilla glow maps (e.g. WRWindows01_g.dds ~0.26) emit crisp golden panes.
        const float3 glowLin = saturate((glowMask - 0.04f) * (1.0f / 0.96f));
        windowEmission = emitRgb * min(glowLin * emissive, 2.2f);
    }
    [branch]
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    if (!isAlphaTest && any(input.ownEmit.rgb > 0.0f))
#else
    if (any(input.ownEmit.rgb > 0.0f))
#endif
    {
        const uint ownSlice = uint(input.ownEmit.w + 0.5f);
        float3 ownMask = tex.rgb;
        if (ownSlice > 0u)
        {
            const float3 gm = GlowAtlas.SampleGrad(LinearWrap, float3(input.uv, float(ownSlice)), glowDx, glowDy).rgb;
            ownMask = saturate((gm - 0.04f) * (1.0f / 0.96f));
        }
        windowEmission += min(input.ownEmit.rgb * ownMask, float3(3.0f, 3.0f, 3.0f));
    }
#endif

#if NANITE_INSPECT
#ifdef NANITE_UNIFIED_VIS
    const float3 inspection = GeometryColor(InspectionMode, visibleIds, n, isSoftware);
#elif defined(NANITE_RESOLVE)
    const float3 inspection = GeometryColor(InspectionMode, visibleIds, n, true);
#else
    float3 inspection = GeometryColor(InspectionMode, input.ids.xyz, n, false);
    if (InspectionMode == DEBUG_NORMALS)
        inspection = n * 0.5f + 0.5f;
    if (InspectionMode == DEBUG_LOD_LEVEL)
        inspection = Turbo(float(input.ids.w & 255u) / 10.f) * (0.6f + 0.4f * saturate(dot(n, SunDir)));
    if (InspectionMode == DEBUG_WIREFRAME)
    {
        const float3 a = smoothstep(0.f, fwidth(input.bary) * 1.25f, input.bary);
        inspection = lerp(float3(0.05f, 0.9f, 0.35f), albedo.rgb * 0.6f, min(a.x, min(a.y, a.z)));
    }
#endif
#endif

#if NANITE_MATERIAL
    float2 spec = 0.0f;
#if !NANITE_ALPHA_TEST
#if defined(NANITE_RESOLVE) && defined(SW_MASKED)
    if (!isAlphaTest && input.surfaceGloss != 0u)
#else
    if (input.surfaceGloss != 0u)
#endif
        spec = UnpackHalf2(input.surfaceGloss);
    spec.x *= bareSurface;
#endif
    const bool distantObject = (input.mat.z & DRAW_DISTANT_OBJECT) != 0u;
    // The cooked strength already includes the mean gloss of the normal sheet.
    const float gloss = saturate(spec.x);
    PSOut material;
    // Class in A: distant non-foliage objects = 1.0 (255), non-distant/tree-trunk/foliage solid = 252/255,
    // treeLeaf = 248/255, landscape = 242/255, grass < 0.9.
    material.albedo = float4(saturate(authored),
                             treeLeaf ? (248.0f / 255.0f) : (distantObject ? 1.0f : (252.0f / 255.0f)));
    material.normals = float4(EncodeOctahedral(n), EncodeOctahedral(vertexNormal));
    material.emission = float4(windowEmission, 0.0f);
    material.vertex = float4(saturate(input.albedo.rgb), gloss);
    // Alpha-tested TREE leaves have no specular lobe. Only their class owns
    // these two private half floats. Keep emission RGB and snow gloss intact.
    material.specular = treeLeaf ? input.canopy.xy : float2(spec.x / max(gloss, 1e-4f), spec.y);
#if NANITE_INSPECT
    material.inspection = float4(inspection, input.position.z);
#endif
    return material;
#else
    const bool distantObject = (input.mat.z & DRAW_DISTANT_OBJECT) != 0u;
#if NANITE_LIT_MAIN || NANITE_INSPECT
    float3 color = ShadeLit(albedo.rgb, n, input.worldPos, input.canopy.x, input.canopy.y, treeLeaf, distantObject, windowEmission, highlight);
#if defined(NANITE_RESOLVE) && !NANITE_INSPECT
    if (DebugMode == DEBUG_TRIANGLES)
        color = TriangleColor(visibleIds, dot(n, SunDir));
    else if (DebugMode == DEBUG_CLUSTER_ID)
        color = HashColor(visibleIds.y * 2654435761u + visibleIds.x) * (0.55f + 0.45f * saturate(dot(n, SunDir)));
#endif
#else
    const uint lodLevel = input.ids.w & 0xFF;
    float3 color = float3(0.0f, 0.0f, 0.0f);
    [branch]
    switch (DebugMode)
    {
    case DEBUG_TRIANGLES:
        color = TriangleColor(input.ids.xyz, dot(n, SunDir));
        break;
    case DEBUG_RASTER:
        color = float3(0.06f, 0.32f, 0.82f) * (0.65f + 0.35f * saturate(dot(n, SunDir)));
        break;
    case DEBUG_CLUSTER_ID:
        color = HashColor(input.ids.y * 2654435761u + input.ids.x) * (0.55f + 0.45f * saturate(dot(n, SunDir)));
        break;
    case DEBUG_LOD_LEVEL:
        color = Turbo((float)lodLevel / 10.0f) * (0.6f + 0.4f * saturate(dot(n, SunDir)));
        break;
    case DEBUG_NORMALS:
        color = n * 0.5f + 0.5f;
        break;
    case DEBUG_OVERDRAW:
        color = float3(0.06f, 0.025f, 0.01f);   // additive blend, depth test disabled
        break;
    case DEBUG_WIREFRAME:
    {
        const float3 shaded = ShadeLit(albedo.rgb, n, input.worldPos, input.canopy.x, input.canopy.y, treeLeaf, distantObject, windowEmission, highlight);
        const float3 d = fwidth(input.bary);
        const float3 a = smoothstep(float3(0.0f, 0.0f, 0.0f), d * 1.25f, input.bary);
        const float edge = min(a.x, min(a.y, a.z));
        color = lerp(float3(0.05f, 0.9f, 0.35f), shaded * 0.6f, edge);
        break;
    }
    default:
        color = ShadeLit(albedo.rgb, n, input.worldPos, input.canopy.x, input.canopy.y, treeLeaf, distantObject, windowEmission, highlight);
        break;
    }
#endif
    PSOut o;
#if NANITE_INSPECT
    o.inspection = float4(inspection, input.position.z);
#endif
    // Interpolation can leave a constant just below 1, and zero marks grass.
    o.color = float4(color, 1.0f);
    [branch] if (input.canopy.z < 0.999f) o.color.a = max(input.canopy.z, 1.0f / 512.0f);
#if NANITE_GBUFFER
    // CellTransition reads this private R10G10B10A2 tag. Skyrim's normal
    // output is encoded from xyz alone, and color alpha still marks grass.
    const bool tagLeaf = treeLeaf && (MaterialOptions & 16u) != 0u;
    o.normal = float4(n * 0.5f + 0.5f, tagLeaf ? (1.0f / 3.0f) : 1.0f);
#endif
    return o;
#endif
}
