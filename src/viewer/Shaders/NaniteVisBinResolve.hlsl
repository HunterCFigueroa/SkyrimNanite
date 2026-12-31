// SkyrimNanite - Tiled material-bin resolve for the Unified SW+HW Visibility Buffer.
// Reuses NaniteDraw.hlsl verbatim with compile-time bin specialization and homogeneous
// clip-space barycentrics (exact perspective interpolation even when clip.w <= 0).

#define NANITE_RESOLVE 1
#define NANITE_LIT_MAIN 1
#define NANITE_UNIFIED_VIS 1

#ifndef VIS_MATERIAL_BIN
#define VIS_MATERIAL_BIN 3
#endif

#if VIS_MATERIAL_BIN == 0
#define VIS_ENABLE_SNOW 0
#define VIS_ENABLE_EMIT 0
#define VIS_ENABLE_COMPLEX 0
#elif VIS_MATERIAL_BIN == 1
#define VIS_ENABLE_SNOW 1
#define VIS_ENABLE_EMIT 0
#define VIS_ENABLE_COMPLEX 0
#elif VIS_MATERIAL_BIN == 2
#define VIS_ENABLE_SNOW 0
#define VIS_ENABLE_EMIT 1
#define VIS_ENABLE_COMPLEX 0
#else
#define VIS_ENABLE_SNOW 1
#define VIS_ENABLE_EMIT 1
#define VIS_ENABLE_COMPLEX 1
#endif

#include "NaniteDraw.hlsl"
#include "NaniteVisCommon.hlsli"

StructuredBuffer<uint>  TileLists   : register(t0); // VS stage only
Texture2D<uint>         VisIdTex    : register(t19);
StructuredBuffer<uint4> Survivors   : register(t20);
Texture2D<float>        VisDepthTex : register(t21);

float4 VisTileVS(uint vid : SV_VertexID, uint iid : SV_InstanceID) : SV_Position
{
    static const float2 kCorners[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, 1.0f),
        float2(1.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)
    };
    const uint packed = TileLists[Param1 * Param2 + iid];
    const float2 tileOrigin = float2(float(packed & 0xFFFFu), float(packed >> 16u)) * float(VIS_TILE_SIZE);
    const float2 tileMax = min(tileOrigin + float(VIS_TILE_SIZE), float2(ScreenWidth, ScreenHeight));
    const float2 px = lerp(tileOrigin, tileMax, kCorners[vid]);
    const float ndcX = px.x * (2.0f / ScreenWidth) - 1.0f;
    const float ndcY = 1.0f - px.y * (2.0f / ScreenHeight);
    return float4(ndcX, ndcY, 0.0f, 1.0f);
}

VSOut Interpolate(VSOut a, VSOut b, VSOut c, float3 weights)
{
    const float sum = weights.x + weights.y + weights.z;
    const float safeSum = abs(sum) < 1e-20f ? (sum < 0.0f ? -1e-20f : 1e-20f) : sum;
    const float2 bc = weights.yz / safeSum;
    VSOut o = a;
#define INTERPOLATE(field) o.field = a.field + (b.field - a.field) * bc.x + (c.field - a.field) * bc.y
    INTERPOLATE(worldPos);
    INTERPOLATE(normal);
    INTERPOLATE(albedo);
    INTERPOLATE(uv);
    INTERPOLATE(tangent);
    INTERPOLATE(canopy);
#undef INTERPOLATE
    return o;
}

float Cross2(float2 a, float2 b)
{
    return a.x * b.y - a.y * b.x;
}

// Shift clip coords to the pixel center before taking 2D cross products to avoid
// w^2 catastrophic cancellation on sub-pixel distant triangles (still zero clip.w division).
float3 EvalHomogeneousWeights(float4 p0, float4 p1, float4 p2, float2 ndc)
{
    const float2 d0 = p0.xy - ndc * p0.w;
    const float2 d1 = p1.xy - ndc * p1.w;
    const float2 d2 = p2.xy - ndc * p2.w;
    return float3(Cross2(d1, d2), Cross2(d2, d0), Cross2(d0, d1));
}

PSOut VisBinResolvePS(float4 pos : SV_Position)
{
    const uint visID = VisIdTex.Load(int3(pos.xy, 0));
    if (visID == 0u) discard;

    const bool isHw = (visID & VIS_HW_FLAG) != 0u;
    uint2 key = isHw
        ? Survivors[(visID & 0x7FFFFFFFu) >> 8u].xy
        : SwSurvivors[(visID - 1u) >> 8u];
    const uint localTri = isHw ? (visID & 255u) : ((visID - 1u) & 255u);
    key.y &= NANITE_CLUSTER_INDEX_MASK;

    const NaniteInstance inst = Instances[key.x];
    const SnanGpuCluster cluster = Clusters[key.y];
    const uint matIdx = min(ClusterMaterial(cluster), max(inst.materialCount, 1u) - 1u);
    const NaniteMaterial mat = Materials[inst.materialBase + matIdx];
    if (ClassifyOpaqueBin(inst, mat, MaterialOptions, GeometryOptions, NativeDetail) != VIS_MATERIAL_BIN)
        discard;

    const uint packed = Triangles[cluster.triangleOffset + localTri];
    const VSOut a = ResolveVertex(key, cluster, packed & 255u);
    const VSOut b = ResolveVertex(key, cluster, (packed >> 8u) & 255u);
    const VSOut c = ResolveVertex(key, cluster, (packed >> 16u) & 255u);

    const float2 invSize = float2(2.0f / ScreenWidth, -2.0f / ScreenHeight);
    const float2 ndc = float2(pos.x * invSize.x - 1.0f, pos.y * invSize.y + 1.0f);
    const float3 w = EvalHomogeneousWeights(a.position, b.position, c.position, ndc);
    const float sum = w.x + w.y + w.z;
    // Single-sided triangles already passed backface culling; force front-facing to stay immune to edge rounding.
    const bool doubleSided = ((ClusterFlags(cluster) & CLUSTER_FLAG_DOUBLE_SIDED) != 0u) ||
                             ((MaterialFlags(mat) & MATERIAL_FLAG_DOUBLE_SIDED) != 0u);
    const bool front = !doubleSided || ((sum > 0.0f) == (Param0 != 0u));
    const float2 stepXY = 1.0f - 2.0f * float2(uint2(pos.xy) & 1u);
    const float3 wx = EvalHomogeneousWeights(a.position, b.position, c.position,
                                             ndc + float2(invSize.x * stepXY.x, 0.0f));
    const float3 wy = EvalHomogeneousWeights(a.position, b.position, c.position,
                                             ndc + float2(0.0f, invSize.y * stepXY.y));

    const float3 wSigned = sum < 0.0f ? -w : w;
    float3 wCenter = max(wSigned, 0.0f);
    if (wCenter.x + wCenter.y + wCenter.z < 1e-20f)
        wCenter = float3(1.0f, 0.0f, 0.0f);
    const VSOut vRaw = Interpolate(a, b, c, w);
    VSOut v = Interpolate(a, b, c, wCenter);
    VSOut nx = Interpolate(a, b, c, wx);
    VSOut ny = Interpolate(a, b, c, wy);
    // Keep neighbor forward differences unshifted when center weights are clamped on slivers (L1).
    const float2 uvShift = v.uv - vRaw.uv;
    const float3 wpShift = v.worldPos - vRaw.worldPos;
    nx.uv += uvShift;
    ny.uv += uvShift;
    nx.worldPos += wpShift;
    ny.worldPos += wpShift;
    v.position = pos;
#if NANITE_INSPECT
    v.position.z = VisDepthTex.Load(int3(pos.xy, 0));
#endif
    PSOut o = ShadeVisible(v, front, nx, ny,
                           stepXY, uint3(key, localTri), !isHw);
#if !NANITE_MATERIAL && !NANITE_INSPECT
    if (DebugMode == DEBUG_RASTER)
    {
        const float3 rasterTint = isHw ? float3(0.06f, 0.32f, 0.82f) : float3(1.f, 0.42f, 0.035f);
        o.color.rgb = rasterTint * (0.65f + 0.35f * saturate(dot(normalize(v.normal.xyz), SunDir)));
    }
#endif
    return o;
}
