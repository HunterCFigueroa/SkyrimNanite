// SkyrimNanite - Track A M2: Opt-in VSM-Lite Dirty-Page Static Shadow Page Cache Shaders (SM5.0).
//
// Strictly opt-in (NaniteVsmPageCache=true). Maintains a cached 2048x2048 D32_FLOAT static shadow
// atlas partitioned into four 1024x1024 quadrants of 16x16 (256) 64x64-texel pages:
//   - VSShadowVsmClearPages : clears ONLY dirty 64x64 pages in the cached quadrant (PS=nullptr, ALWAYS)
//   - PSShadowVsmShift      : shifts surviving clean pixels by exact integer (dx,dy) + deltaZ and
//                             simultaneously clears newly exposed / dirty pages in one pass
//   - PSShadowVsmComposite  : merges cached static shadow quadrant into Skyrim's shadow atlas DSV
//                             (DepthFunc=LESS/GREATER, discards empty depth to preserve dynamic actors)

cbuffer ShadowVsmCB : register(b0)
{
    uint4 PageDirtyMask0;  // rows 0..7  (16 bits per row, 2 rows per uint)
    uint4 PageDirtyMask1;  // rows 8..15 (16 bits per row, 2 rows per uint)
    int   ShiftPxX;        // newPx = oldPx + ShiftPxX -> oldPx = newPx - ShiftPxX
    int   ShiftPxY;        // newPy = oldPy + ShiftPxY -> oldPy = newPy - ShiftPxY
    float ShiftZ;          // zNew = saturate(zOld + ShiftZ) for slanted sun panning
    float ClearDepth;      // 1.0f (standard depth) or 0.0f (reverse-Z)
    uint  QuadOriginX;     // atlas quadrant X offset (0 or 1024)
    uint  QuadOriginY;     // atlas quadrant Y offset (0 or 1024)
    uint  QuadWidth;       // quadrant width (1024)
    uint  QuadHeight;      // quadrant height (1024)
};

Texture2D<float> VsmSourceDepth : register(t0);

struct VsmVSOut
{
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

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

// Draws 256 x 6 = 1536 vertices with PS = nullptr and DepthFunc = ALWAYS to clear ONLY dirty 64x64 pages.
float4 VSShadowVsmClearPages(uint vid : SV_VertexID) : SV_Position
{
    const uint pageIdx = vid / 6u;
    const uint corner = vid % 6u;
    const uint gx = pageIdx & 15u;
    const uint gy = pageIdx >> 4u;
    if (pageIdx >= 256u || !VsmIsPageDirty(gx, gy))
    {
        return float4(0.0f, 0.0f, 0.0f, 0.0f); // degenerate culled triangle for clean pages
    }
    static const float2 kCorners[6] = {
        float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(1.0f, 1.0f),
        float2(0.0f, 0.0f), float2(1.0f, 1.0f), float2(0.0f, 1.0f)
    };
    const float2 c = kCorners[corner];
    const float x0 = (float)(gx * 64u) / max((float)QuadWidth, 1.0f);
    const float x1 = min((float)((gx + 1u) * 64u), (float)QuadWidth) / max((float)QuadWidth, 1.0f);
    const float y0 = (float)(gy * 64u) / max((float)QuadHeight, 1.0f);
    const float y1 = min((float)((gy + 1u) * 64u), (float)QuadHeight) / max((float)QuadHeight, 1.0f);
    const float u = lerp(x0, x1, c.x);
    const float v = lerp(y0, y1, c.y);
    return float4(u * 2.0f - 1.0f, 1.0f - v * 2.0f, ClearDepth, 1.0f);
}

// Single-pass toroidal/linear page shift + depth-origin shift + dirty-page clear into cached quadrant DSV.
void PSShadowVsmShift(VsmVSOut i, out float outDepth : SV_Depth)
{
    const int px = clamp((int)(i.uv.x * (float)QuadWidth), 0, max((int)QuadWidth - 1, 0));
    const int py = clamp((int)(i.uv.y * (float)QuadHeight), 0, max((int)QuadHeight - 1, 0));
    const int srcX = px - ShiftPxX;
    const int srcY = py - ShiftPxY;
    if (srcX < 0 || srcX >= (int)QuadWidth || srcY < 0 || srcY >= (int)QuadHeight ||
        VsmIsPageDirty((uint)px >> 6u, (uint)py >> 6u))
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
