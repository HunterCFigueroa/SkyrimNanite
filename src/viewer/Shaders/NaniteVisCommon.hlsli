// SkyrimNanite - shared declarations for opt-in Unified VisBuffer & tiled material-bin resolve.
#ifndef SNAN_NANITE_VIS_COMMON_HLSLI
#define SNAN_NANITE_VIS_COMMON_HLSLI

#define VIS_BIN_SIMPLE   0u
#define VIS_BIN_SNOW     1u
#define VIS_BIN_EMISSIVE 2u
#define VIS_BIN_COMPLEX  3u
#define VIS_BIN_COUNT    4u

#define VIS_HW_FLAG      0x80000000u
#define VIS_TILE_SIZE    8u

// Four exhaustive, mutually exclusive opaque material bins matching NaniteDraw.hlsl branches.
uint ClassifyOpaqueBin(NaniteInstance inst, NaniteMaterial mat,
                       uint materialOptions, uint geometryOptions, float nativeDetail)
{
    const uint mflags = MaterialFlags(mat);
    const bool hasEmit = (mflags & (MATERIAL_FLAG_EXTERNAL_GLOW | MATERIAL_FLAG_OWN_EMIT)) != 0u;
    const bool hasSnow = ((materialOptions & 1u) != 0u) && (asfloat(inst.normal1.w) != 0.0f);
    const bool hasTree = (inst.flags & INSTANCE_FLAG_TREE_PLACEMENT) != 0u;
    const bool hasLamps = (geometryOptions & 8u) != 0u;
    const bool hasSurfMask = (geometryOptions & 16u) != 0u;
    const bool hasSpec = (nativeDetail > 0.0f) && ((mat.bucketAndNormal >> 16u) != 0u) && (mat.specGlossHalf != 0u);
    if (hasTree || hasLamps || hasSurfMask || hasSpec || (hasEmit && hasSnow))
        return VIS_BIN_COMPLEX;
    if (hasEmit)
        return VIS_BIN_EMISSIVE;
    if (hasSnow)
        return VIS_BIN_SNOW;
    return VIS_BIN_SIMPLE;
}

#endif // SNAN_NANITE_VIS_COMMON_HLSLI
