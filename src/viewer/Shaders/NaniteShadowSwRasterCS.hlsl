// SkyrimNanite - Track A M2: Opt-in SW Micro-Triangle Shadow Depth Rasterizer (SM5.0).
//
// Strictly opt-in (NaniteShadowSwRaster=true). Rasterizes small opaque single/double-sided shadow
// clusters (projected extent <= SwMaxClusterExtentPx, strictly inside [0,1] clip depth) directly in
// compute into a 1024x1024 R32_UINT RWTexture2D using fire-and-forget SM5 32-bit atomic depth min/max,
// then merges ONLY touched 64x64 tiles into the target shadow DSV via VSShadowSwCopyTiles +
// PSShadowSwDepthCopy (DepthFunc = LESS / GREATER so existing vanilla dynamic casters stay intact),
// self-clearing consumed pixels back to clearBits in the same pass so ZERO per-frame UAV Clear is needed.
//
// Clean-room design: depth-only shadows carry no 32-bit visibility payload, so native SM5 32-bit
// InterlockedMin/Max on 2D-tiled R32_UINT uses half the memory bandwidth of 64-bit atomics while
// working identically across Pascal, Ada, AMD, Intel, and WARP.

#define SHADOW_SW_FLAG_ENABLE         1u
#define SHADOW_SW_FLAG_VSM_MASK       2u
#define SHADOW_SW_FLAG_REVERSE_Z      4u
#define SHADOW_SW_FLAG_FRONT_CCW      8u
#define SHADOW_SW_FLAG_VSM_PAGE_MASK  16u

#define DAG_CNT_SW_SURVIVORS          56u
#define DAG_CNT_SW_TILE_MASK          80u
#define SHADOW_DAG_ROW_GROUPS         32768u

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

struct ShadowDagClusterGpu // 80 bytes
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

struct ShadowDagVertexGpu // 16 bytes
{
    float3 pos;
    uint   uvHalf;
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
    // M2 VSM + SW raster fields (bytes 256..367)
    uint4  PageDirtyMask0;         // rows 0..7  (16 bits per row, 2 rows per uint)
    uint4  PageDirtyMask1;         // rows 8..15 (16 bits per row, 2 rows per uint)
    float  QuadWidth;
    float  QuadHeight;
    float  SwMaxClusterExtentPx;
    uint   SwFlags;
    float  DepthBias;
    float  DepthBiasClamp;
    float  SlopeScaledDepthBias;
    uint   SwSurvivorCapacity;
    uint4  VsmExposeRect0;         // [x0, y0, x1, y1] exact exposed pan strip 0
    uint4  VsmExposeRect1;         // [x0, y0, x1, y1] exact exposed pan strip 1
    int4   SwClipRect;             // [minX, minY, maxX, maxY] inclusive local clip bounds
};

#ifndef SHADOW_SW_COPY
StructuredBuffer<uint4>                ShadowDagSwSurvivors     : register(t0);
StructuredBuffer<ShadowDagInstanceGpu> ShadowDagInstances       : register(t1);
StructuredBuffer<ShadowDagClusterGpu>  ShadowDagClusters        : register(t2);
StructuredBuffer<ShadowDagVertexGpu>   ShadowDagVertices        : register(t3);
StructuredBuffer<uint>                 ShadowDagPackedTriangles : register(t4);
ByteAddressBuffer                      DagWorkCounters          : register(t5);

RWTexture2D<uint>                      SwShadowDepth            : register(u0);

groupshared float4 gsClipRow[4];
groupshared int2   gsScreen[64];
groupshared float  gsDepth[64];

bool IsVsmPixelDirty(uint px, uint py)
{
    if (px >= VsmExposeRect0.x && px < VsmExposeRect0.z && py >= VsmExposeRect0.y && py < VsmExposeRect0.w)
    {
        return true;
    }
    if (px >= VsmExposeRect1.x && px < VsmExposeRect1.z && py >= VsmExposeRect1.y && py < VsmExposeRect1.w)
    {
        return true;
    }
    if ((SwFlags & SHADOW_SW_FLAG_VSM_PAGE_MASK) == 0u)
    {
        return false;
    }
    const uint gx = min(px >> 6u, 15u);
    const uint gy = min(py >> 6u, 15u);
    const uint bitIdx = (gy << 4u) | gx;
    const uint wordIdx = bitIdx >> 5u;
    const uint word = wordIdx < 4u ? PageDirtyMask0[wordIdx] : PageDirtyMask1[wordIdx - 4u];
    return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

int Edge2D(int2 ab, int2 ap)
{
    return ab.x * ap.y - ab.y * ap.x;
}

float ComputeD32DepthBias(float maxZ, float maxSlope)
{
    // D3D11 D32_FLOAT minimum resolvable step r = 2^(exponent(maxZ) - 23).
    const uint expMax = asuint(max(maxZ, 0.0f)) & 0x7F800000u;
    const float unit = (expMax > (23u << 23u)) ? asfloat(expMax - (23u << 23u))
                     : (expMax >= (1u << 23u) ? asfloat(1u << ((expMax >> 23u) - 1u)) : asfloat(1u));
    float bias = DepthBias * unit + SlopeScaledDepthBias * maxSlope;
    if (DepthBiasClamp > 0.0f)
    {
        bias = min(bias, DepthBiasClamp);
    }
    else if (DepthBiasClamp < 0.0f)
    {
        bias = max(bias, DepthBiasClamp);
    }
    return bias;
}

[numthreads(64, 1, 1)]
void CSShadowSwRaster(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    const uint slot = gid.y * SHADOW_DAG_ROW_GROUPS + gid.x;
    const uint swCount = min(DagWorkCounters.Load(DAG_CNT_SW_SURVIVORS), SwSurvivorCapacity);
    if (slot >= swCount)
    {
        return;
    }

    const uint4 sv = ShadowDagSwSurvivors[slot];
    const ShadowDagInstanceGpu inst = ShadowDagInstances[sv.x];
    const ShadowDagClusterGpu cl = ShadowDagClusters[sv.y];
    const bool isDoubleSided = (sv.z & 1u) != 0u;
    const uint vertCount = min(cl.packedCounts & 0xFFFFu, 64u);
    const uint triCount = min(cl.packedCounts >> 16u, 128u);

    // Precompute combined object-to-clip matrix rows once per threadgroup (4 lanes).
    if (gi < 4u)
    {
        float4 col;
        if (gi == 0u)      col = float4(inst.worldRow0.x, inst.worldRow1.x, inst.worldRow2.x, 0.0f);
        else if (gi == 1u) col = float4(inst.worldRow0.y, inst.worldRow1.y, inst.worldRow2.y, 0.0f);
        else if (gi == 2u) col = float4(inst.worldRow0.z, inst.worldRow1.z, inst.worldRow2.z, 0.0f);
        else               col = float4(inst.worldRow0.w - PosAdjust.x,
                                        inst.worldRow1.w - PosAdjust.y,
                                        inst.worldRow2.w - PosAdjust.z, 1.0f);
        gsClipRow[gi] = mul(col, CascadeViewProjRel);
    }
    GroupMemoryBarrierWithGroupSync();

    // Transform all <= 64 cluster vertices in parallel into 24.8 fixed-point quadrant pixel coords.
    if (gi < vertCount)
    {
        const float3 p = ShadowDagVertices[cl.vertexOffset + gi].pos;
        const float4 clip = p.x * gsClipRow[0] + p.y * gsClipRow[1] + p.z * gsClipRow[2] + gsClipRow[3];
        const float invW = rcp(max(abs(clip.w), 1e-6f)) * (clip.w < 0.0f ? -1.0f : 1.0f);
        const float3 ndc = clip.xyz * invW;
        const float sx = (ndc.x * 0.5f + 0.5f) * QuadWidth;
        const float sy = (-ndc.y * 0.5f + 0.5f) * QuadHeight;
        gsScreen[gi] = int2(floor(float2(sx, sy) * 256.0f + 0.5f));
        gsDepth[gi] = ndc.z;
    }
    GroupMemoryBarrierWithGroupSync();

    // Intersect SwClipRect with the cluster's marked 64x64 tile bounds (sv.w) so CSShadowSwRaster
    // can never write outside a tile visited by VSShadowSwCopyTiles (guarantees leak-free self-clearing).
    const int2 tileMin = int2((int)(sv.w & 15u) << 6, (int)((sv.w >> 8u) & 15u) << 6);
    const int2 tileMax = int2((((int)((sv.w >> 4u) & 15u) + 1) << 6) - 1,
                              (((int)((sv.w >> 12u) & 15u) + 1) << 6) - 1);
    const int2 clipMin = max(SwClipRect.xy, tileMin);
    const int2 clipMax = min(SwClipRect.zw, tileMax);
    if (clipMin.x > clipMax.x || clipMin.y > clipMax.y)
    {
        return;
    }
    const bool reverseZ = (SwFlags & SHADOW_SW_FLAG_REVERSE_Z) != 0u;
    const bool frontCCW = (SwFlags & SHADOW_SW_FLAG_FRONT_CCW) != 0u;
    const bool useVsmMask = (SwFlags & SHADOW_SW_FLAG_VSM_MASK) != 0u;
    const bool hasBias = (DepthBias != 0.0f || SlopeScaledDepthBias != 0.0f);

    [loop]
    for (uint t = gi; t < triCount; t += 64u)
    {
        const uint packed = ShadowDagPackedTriangles[cl.triangleOffset + t];
        const uint i0 = packed & 255u;
        const uint i1 = (packed >> 8u) & 255u;
        const uint i2 = (packed >> 16u) & 255u;

        int2 a = gsScreen[i0];
        int2 b = gsScreen[i1];
        int2 c = gsScreen[i2];
        float za = gsDepth[i0];
        float zb = gsDepth[i1];
        float zc = gsDepth[i2];

        int area = Edge2D(b - a, c - a);
        if (area == 0)
        {
            continue;
        }
        // In y-down screen coordinates, area > 0 is clockwise (D3D default front-facing).
        const bool isBack = frontCCW ? (area > 0) : (area < 0);
        if (isBack && !isDoubleSided)
        {
            continue;
        }
        if (area < 0)
        {
            int2 tb = b; b = c; c = tb;
            float tzb = zb; zb = zc; zc = tzb;
            area = -area;
        }

        // Exact D3D11 pixel-center (x + 0.5, y + 0.5) bounding box in 24.8 fixed point, clipped to SwClipRect.
        const int2 lo = max((min(a, min(b, c)) + 127) >> 8, clipMin);
        const int2 hi = min((max(a, max(b, c)) - 128) >> 8, clipMax);
        if (lo.x > hi.x || lo.y > hi.y)
        {
            continue;
        }

        const int2 ab = b - a;
        const int2 bc = c - b;
        const int2 ca = a - c;
        const int biasA = (bc.y < 0 || (bc.y == 0 && bc.x > 0)) ? 0 : -1;
        const int biasB = (ca.y < 0 || (ca.y == 0 && ca.x > 0)) ? 0 : -1;
        const int biasC = (ab.y < 0 || (ab.y == 0 && ab.x > 0)) ? 0 : -1;

        const float invArea = rcp((float)area);
        const float dzB = zb - za;
        const float dzC = zc - za;
        const float dzdx = (dzB * (float)(c.y - a.y) + dzC * (float)(a.y - b.y)) * (256.0f * invArea);
        const float dzdy = (dzB * (float)(a.x - c.x) + dzC * (float)(b.x - a.x)) * (256.0f * invArea);
        const float dBias = hasBias ? ComputeD32DepthBias(max(za, max(zb, zc)), max(abs(dzdx), abs(dzdy))) : 0.0f;

        const int2 p0 = (lo << 8) + 128;
        const int wA0 = Edge2D(bc, p0 - b);
        const int wB0 = Edge2D(ca, p0 - c);
        const int wC0 = Edge2D(ab, p0 - a);

        // Fast 1x1 micro-triangle path (dominant case on far cascades): no nested loops or edge stepping.
        if (lo.x == hi.x && lo.y == hi.y)
        {
            if (((wA0 + biasA) | (wB0 + biasB) | (wC0 + biasC)) >= 0)
            {
                if (!useVsmMask || IsVsmPixelDirty((uint)lo.x, (uint)lo.y))
                {
                    const uint zi = asuint(saturate(za + (dzB * (float)wB0 + dzC * (float)wC0) * invArea + dBias));
                    const uint2 coord = uint2((uint)lo.x, (uint)lo.y);
                    if (reverseZ) InterlockedMax(SwShadowDepth[coord], zi);
                    else          InterlockedMin(SwShadowDepth[coord], zi);
                }
            }
            continue;
        }

        float zRow = za + (dzB * (float)wB0 + dzC * (float)wC0) * invArea + dBias;
        int wARow = wA0 + biasA;
        int wBRow = wB0 + biasB;
        int wCRow = wC0 + biasC;

        const int stepAX = -bc.y * 256, stepAY = bc.x * 256;
        const int stepBX = -ca.y * 256, stepBY = ca.x * 256;
        const int stepCX = -ab.y * 256, stepCY = ab.x * 256;

        [loop]
        for (int py = lo.y; py <= hi.y; ++py)
        {
            int wA = wARow;
            int wB = wBRow;
            int wC = wCRow;
            float z = zRow;
            [loop]
            for (int px = lo.x; px <= hi.x; ++px)
            {
                if ((wA | wB | wC) >= 0)
                {
                    if (!useVsmMask || IsVsmPixelDirty((uint)px, (uint)py))
                    {
                        const uint zi = asuint(saturate(z));
                        const uint2 coord = uint2((uint)px, (uint)py);
                        if (reverseZ) InterlockedMax(SwShadowDepth[coord], zi);
                        else          InterlockedMin(SwShadowDepth[coord], zi);
                    }
                }
                wA += stepAX;
                wB += stepBX;
                wC += stepCX;
                z += dzdx;
            }
            wARow += stepAY;
            wBRow += stepBY;
            wCRow += stepCY;
            zRow += dzdy;
        }
    }
}
#else
// Tiled self-clearing depth-merge pass:
//   - VSShadowSwCopyTiles draws 256 64x64 tile quads (1536 verts) and culls every tile untouched by SW
//     clusters via SwTouchedTileMask in DagWorkCounters -> near-zero PS invocations on sparse cascades.
//   - PSShadowSwDepthCopy binds SwShadowDepthUav at u1 alongside the DSV, merges non-empty depths with
//     DepthFunc = LESS / GREATER (preserving vanilla dynamic casters), and resets every consumed pixel back
//     to clearBits in place -> eliminates per-frame ClearUnorderedAccessViewUint (4 MiB) completely!
ByteAddressBuffer DagWorkCounters  : register(t0);
RWTexture2D<uint> SwShadowDepthUav : register(u1);

struct SwCopyVSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

SwCopyVSOut VSShadowSwCopyTiles(uint vid : SV_VertexID)
{
    SwCopyVSOut o;
    const uint pageIdx = vid / 6u;
    const uint corner = vid % 6u;
    const uint gx = pageIdx & 15u;
    const uint gy = pageIdx >> 4u;
    const uint word = DagWorkCounters.Load(DAG_CNT_SW_TILE_MASK + (pageIdx >> 5u) * 4u);
    if (pageIdx >= 256u || (((word >> (pageIdx & 31u)) & 1u) == 0u))
    {
        o.pos = float4(0.0f, 0.0f, 0.0f, 0.0f);
        o.uv = float2(0.0f, 0.0f);
        return o;
    }
    static const float2 kCorners[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(1.0f, 1.0f),
        float2(0.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)
    };
    const float2 c = kCorners[corner];
    const float invW = rcp(max(QuadWidth, 1.0f));
    const float invH = rcp(max(QuadHeight, 1.0f));
    const float u0 = (float)(gx * 64u) * invW;
    const float u1 = min((float)((gx + 1u) * 64u), QuadWidth) * invW;
    const float v0 = (float)(gy * 64u) * invH;
    const float v1 = min((float)((gy + 1u) * 64u), QuadHeight) * invH;
    if (u0 >= 1.0f || v0 >= 1.0f || u1 <= u0 || v1 <= v0)
    {
        o.pos = float4(0.0f, 0.0f, 0.0f, 0.0f);
        o.uv = float2(0.0f, 0.0f);
        return o;
    }
    const float2 uv = float2(lerp(u0, u1, c.x), lerp(v0, v1, c.y));
    o.uv = uv;
    o.pos = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
    return o;
}

void PSShadowSwDepthCopy(SwCopyVSOut i, out float outDepth : SV_Depth)
{
    const uint2 px = uint2(clamp(int2(i.uv * float2(QuadWidth, QuadHeight)), int2(0, 0),
                                 int2(max((int)QuadWidth - 1, 0), max((int)QuadHeight - 1, 0))));
    const uint d = SwShadowDepthUav[px];
    const uint clearBits = (SwFlags & SHADOW_SW_FLAG_REVERSE_Z) != 0u ? 0u : 0x3F800000u;
    if (d == clearBits)
    {
        discard;
    }
    SwShadowDepthUav[px] = clearBits;
    outDepth = asfloat(d);
}
#endif
