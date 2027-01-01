// SkyrimNanite - Track A M2: Opt-in VSM-Lite Dirty-Page Static Shadow Page Cache Shaders (SM5.0).
//
// Strictly opt-in (NaniteVsmPageCache=true). Maintains a cached per-cascade D32_FLOAT static shadow
// target up to 2048x2048 partitioned into a 16x16 (256-bit) grid of 64x64 (<= 1024 px) or 128x128
// (1025..2048 px) texel pages:
//   - VSShadowVsmClearPages : clears ONLY dirty pages in the cached cascade (PS=nullptr, ALWAYS)
//   - PSShadowVsmShift      : shifts surviving clean pixels by exact integer (dx,dy) + deltaZ and
//                             simultaneously clears newly exposed / dirty pages in one pass
//   - PSShadowVsmComposite  : merges cached static shadow cascade into Skyrim's shadow atlas/array DSV
//                             (DepthFunc=LESS/GREATER, discards empty depth to preserve dynamic actors)

cbuffer ShadowVsmCB : register(b0)
{
    uint4 PageDirtyMask0;  // rows 0..7  (16 bits per row, 2 rows per uint)
    uint4 PageDirtyMask1;  // rows 8..15 (16 bits per row, 2 rows per uint)
    int   ShiftPxX;        // newPx = oldPx + ShiftPxX -> oldPx = newPx - ShiftPxX
    int   ShiftPxY;        // newPy = oldPy + ShiftPxY -> oldPy = newPy - ShiftPxY
    float ShiftZ;          // zNew = saturate(zOld + ShiftZ) for slanted sun panning
    float ClearDepth;      // 1.0f (standard depth) or 0.0f (reverse-Z)
    uint  QuadOriginX;     // source cache X offset (0)
    uint  QuadOriginY;     // source cache Y offset (0)
    uint  QuadWidth;       // cascade width (<= 2048)
    uint  QuadHeight;      // cascade height (<= 2048)
};

Texture2D<float> VsmSourceDepth : register(t0);

struct VsmVSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

uint VsmPageShift(uint quadDim)
{
    return (quadDim > 1024u) ? 7u : 6u;
}

bool VsmIsPageDirty(uint gx, uint gy)
{
    const uint bitIdx = (min(gy, 15u) << 4u) | min(gx, 15u);
    const uint wordIdx = bitIdx >> 5u;
    const uint word = wordIdx < 4u ? PageDirtyMask0[wordIdx] : PageDirtyMask1[wordIdx - 4u];
    return ((word >> (bitIdx & 31u)) & 1u) != 0u;
}

VsmVSOut VSShadowVsmFullscreen(uint vid : SV_VertexID)
{
    VsmVSOut o;
    const float2 uv = float2((vid << 1u) & 2u, vid & 2u);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
    return o;
}

// Draws 256 x 6 = 1536 vertices with PS = nullptr and DepthFunc = ALWAYS to clear ONLY dirty VSM pages.
float4 VSShadowVsmClearPages(uint vid : SV_VertexID) : SV_Position
{
    const uint pageIdx = vid / 6u;
    const uint corner = vid % 6u;
    const uint gx = pageIdx & 15u;
    const uint gy = pageIdx >> 4u;
    const uint pageW = 1u << VsmPageShift(QuadWidth);
    const uint pageH = 1u << VsmPageShift(QuadHeight);
    if (pageIdx >= 256u || !VsmIsPageDirty(gx, gy) ||
        gx * pageW >= QuadWidth || gy * pageH >= QuadHeight)
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f); // degenerate culled triangle for clean / out-of-bounds pages
    }
    static const float2 kCorners[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(1.0f, 1.0f),
        float2(0.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)
    };
    const float2 c = kCorners[corner];
    const float x0 = (float)(gx * pageW) / max((float)QuadWidth, 1.0f);
    const float x1 = min((float)((gx + 1u) * pageW), (float)QuadWidth) / max((float)QuadWidth, 1.0f);
    const float y0 = (float)(gy * pageH) / max((float)QuadHeight, 1.0f);
    const float y1 = min((float)((gy + 1u) * pageH), (float)QuadHeight) / max((float)QuadHeight, 1.0f);
    const float u = lerp(x0, x1, c.x);
    const float v = lerp(y0, y1, c.y);
    return float4(u * 2.0f - 1.0f, 1.0f - v * 2.0f, ClearDepth, 1.0f);
}

// Single-pass toroidal/linear page shift + depth-origin shift + dirty-page clear into cached cascade DSV.
void PSShadowVsmShift(VsmVSOut i, out float outDepth : SV_Depth)
{
    const uint shiftX = VsmPageShift(QuadWidth);
    const uint shiftY = VsmPageShift(QuadHeight);
    const int px = clamp((int)(i.uv.x * (float)QuadWidth), 0, max((int)QuadWidth - 1, 0));
    const int py = clamp((int)(i.uv.y * (float)QuadHeight), 0, max((int)QuadHeight - 1, 0));
    const int srcX = px - ShiftPxX;
    const int srcY = py - ShiftPxY;
    if (srcX < 0 || srcX >= (int)QuadWidth || srcY < 0 || srcY >= (int)QuadHeight ||
        VsmIsPageDirty((uint)px >> shiftX, (uint)py >> shiftY))
    {
        outDepth = ClearDepth;
        return;
    }
    const float z = VsmSourceDepth.Load(int3(srcX, srcY, 0));
    if (z == ClearDepth)
    {
        outDepth = ClearDepth;
        return;
    }
    outDepth = saturate(z + ShiftZ);
}

// Composites cached static shadow quadrant into target DSV (DepthFunc=LESS/GREATER preserves dynamic casters).
void PSShadowVsmComposite(VsmVSOut i, out float outDepth : SV_Depth)
{
    const int px = clamp((int)(i.uv.x * (float)QuadWidth), 0, max((int)QuadWidth - 1, 0));
    const int py = clamp((int)(i.uv.y * (float)QuadHeight), 0, max((int)QuadHeight - 1, 0));
    const float z = VsmSourceDepth.Load(int3((int)QuadOriginX + px, (int)QuadOriginY + py, 0));
    if (z == ClearDepth)
    {
        discard;
    }
    outDepth = z;
}
