#pragma once

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace snan
{
    inline constexpr std::uint32_t kSnanMagic = 0x4E414E53u; // "SNAN"
    inline constexpr std::uint32_t kSnanVersion = 1u;
    inline constexpr std::uint32_t kMaxClusterVertices = 64u;
    inline constexpr std::uint32_t kMaxClusterTriangles = 128u;

    enum SnanAssetFlags : std::uint32_t
    {
        kAssetFlagNone = 0u,
        kAssetFlagFoliage = 1u << 0u,
        kAssetFlagHasVertexColors = 1u << 1u,
        kAssetFlagHasTangents = 1u << 2u
    };

    enum SnanMaterialFlags : std::uint32_t
    {
        kMaterialFlagNone = 0u,
        kMaterialFlagAlphaTest = 1u << 0u,
        kMaterialFlagDoubleSided = 1u << 1u,
        kMaterialFlagEmissive = 1u << 2u,
        kMaterialFlagSnow = 1u << 3u,
        kMaterialFlagVertexColor = 1u << 4u,
        kMaterialFlagFoliage = 1u << 5u,
        kMaterialFlagAlphaBlend = 1u << 6u,
        kMaterialFlagExternalGlow = 1u << 7u, // Rigid, opaque external-emittance lighting with a glow map.
        kMaterialFlagProjectionAlpha = 1u << 8u, // Opaque vertex alpha weights the projected material.
        kMaterialFlagOwnEmit = 1u << 9u // Rigid opaque self-emissive surface (SLSF1_OWN_EMIT without external emittance).
    };

    enum SnanClusterFlags : std::uint8_t
    {
        kClusterFlagNone = 0u,
        kClusterFlagAlphaTest = 1u << 0u,
        kClusterFlagDoubleSided = 1u << 1u,
        kClusterFlagFoliage = 1u << 2u,
        kClusterFlagTerminalRoot = 1u << 3u
    };

    // -----------------------------------------------------------------------
    // GPU-ready structures (exact 1:1 binary layout with NaniteCommon.hlsli)
    // -----------------------------------------------------------------------

    // 32 bytes per vertex: bit-exact float3 positions guarantee zero inter-cluster cracks.
    struct alignas(16) SnanGpuVertex
    {
        float pos[3];            // mesh-space position
        std::uint32_t octNormal; // snorm16x2 octahedral unit normal
        std::uint32_t octTangent;// snorm16x2 octahedral unit tangent (bitangent sign in pad bit 0)
        std::uint32_t uvHalf;    // f16x2 texture coordinates
        std::uint32_t colorRgba8;// RGBA8 vertex color (default 0xFFFFFFFF)
        std::uint32_t aux;       // bit 0: tangent handedness (0=+1, 1=-1), bits 8..15: baked AO
    };
    static_assert(sizeof(SnanGpuVertex) == 32);

    // 32 bytes per DAG group (maps directly to clusterlod.h clodGroup).
    // Crack-free cut rule for a cluster C in parentGroup P with refinedGroup R:
    //   Render C iff ProjectedError(groups[P]) > threshold
    //            AND (R < 0 || ProjectedError(groups[R]) <= threshold)
    struct alignas(16) SnanGpuGroup
    {
        float center[3];          // simplified group bounding sphere center (mesh space)
        float radius;             // simplified group bounding sphere radius
        float error;              // simplified geometric error (FLT_MAX for coarsest terminal group)
        std::uint32_t clusterOffset;
        std::uint32_t clusterCount;
        std::uint32_t depth;      // DAG level (0 = finest leaf groups)
    };
    static_assert(sizeof(SnanGpuGroup) == 32);

    // 80 bytes per cluster (5 x 16-byte vectors).
    struct alignas(16) SnanGpuCluster
    {
        float center[3];          // tight cluster culling sphere center (mesh space)
        float radius;             // tight cluster culling sphere radius

        float aabbMin[3];         // tight cluster AABB min (mesh space)
        std::uint32_t vertexOffset;

        float aabbMax[3];         // tight cluster AABB max (mesh space)
        std::uint32_t triangleOffset;

        std::int32_t refinedGroup;// -1 for finest original leaf geometry, else local group index
        std::uint32_t parentGroup;// owning local group index
        std::uint32_t packedCounts; // low 16: vertexCount, high 16: triangleCount
        std::uint32_t packedMeta;   // bits 0..15: materialIndex, bits 16..23: lodLevel, bits 24..31: SnanClusterFlags

        float coneApex[3];        // normal cone apex (mesh space)
        std::uint32_t packedCone; // int8x3 axis + int8 cutoff (>=127 disables backface cone cull)
    };
    static_assert(sizeof(SnanGpuCluster) == 80);

    // 32 bytes per spatial BVH node over DAG groups (from clodBuildHierarchy).
    struct alignas(16) SnanGpuBvhNode
    {
        float center[3];
        float radius;
        float error;              // worst-case error of all groups in subtree
        std::int32_t groupIndex;  // >= 0 for leaf node (local group index), -1 for internal node
        std::uint32_t childOffset;// local BVH node index of first child
        std::uint32_t childCount; // number of children
    };
    static_assert(sizeof(SnanGpuBvhNode) == 32);

    // Helper pack/unpack accessors for SnanGpuCluster bitfields.
    inline std::uint32_t PackClusterCounts(std::uint16_t vertexCount, std::uint16_t triangleCount) noexcept
    {
        return static_cast<std::uint32_t>(vertexCount) |
               (static_cast<std::uint32_t>(triangleCount) << 16u);
    }

    inline std::uint16_t UnpackClusterVertexCount(std::uint32_t packedCounts) noexcept
    {
        return static_cast<std::uint16_t>(packedCounts & 0xFFFFu);
    }

    inline std::uint16_t UnpackClusterTriangleCount(std::uint32_t packedCounts) noexcept
    {
        return static_cast<std::uint16_t>((packedCounts >> 16u) & 0xFFFFu);
    }

    inline std::uint32_t PackClusterMeta(std::uint16_t materialIndex, std::uint8_t lodLevel, std::uint8_t flags) noexcept
    {
        return static_cast<std::uint32_t>(materialIndex) |
               (static_cast<std::uint32_t>(lodLevel) << 16u) |
               (static_cast<std::uint32_t>(flags) << 24u);
    }

    inline std::uint16_t UnpackClusterMaterial(std::uint32_t packedMeta) noexcept
    {
        return static_cast<std::uint16_t>(packedMeta & 0xFFFFu);
    }

    inline std::uint8_t UnpackClusterLodLevel(std::uint32_t packedMeta) noexcept
    {
        return static_cast<std::uint8_t>((packedMeta >> 16u) & 0xFFu);
    }

    inline std::uint8_t UnpackClusterFlags(std::uint32_t packedMeta) noexcept
    {
        return static_cast<std::uint8_t>((packedMeta >> 24u) & 0xFFu);
    }

    // -----------------------------------------------------------------------
    // CPU / Serialized Asset Records
    // -----------------------------------------------------------------------

    struct SnanSubmeshRecord
    {
        std::uint32_t materialIndex = 0u;
        std::uint32_t groupOffset = 0u;
        std::uint32_t groupCount = 0u;
        std::uint32_t clusterOffset = 0u;
        std::uint32_t clusterCount = 0u;
        std::uint32_t bvhNodeOffset = 0u;
        std::uint32_t bvhNodeCount = 0u;
        std::uint32_t levelCount = 0u;
        float aabbMin[3] = { 0.0f, 0.0f, 0.0f };
        float aabbMax[3] = { 0.0f, 0.0f, 0.0f };
    };

    struct SnanMaterialRecord
    {
        std::uint32_t flags = kMaterialFlagNone;
        float alphaThreshold = 0.5f;
        float baseColor[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float specularStrength = 1.0f;
        float glossiness = 32.0f;
        float emissiveMultiple = 0.0f;
        std::string diffusePath;
        std::string normalPath;
        std::string maskOrGlowPath;
        std::string envMapPath;
        // CPU only, resolved from the active normal atlas. Never written to DiskMaterialEntry.
        float normalMaskMean = 0.0f;

        [[nodiscard]] bool PbrWithoutGlow(bool pbrShader = false) const;
        void RepairLegacyPbrEmission();
    };

    struct SnanFileHeader
    {
        std::uint32_t magic = kSnanMagic;
        std::uint32_t version = kSnanVersion;
        std::uint32_t flags = kAssetFlagNone;
        std::uint32_t submeshCount = 0u;
        std::uint32_t materialCount = 0u;
        std::uint32_t groupCount = 0u;
        std::uint32_t clusterCount = 0u;
        std::uint32_t bvhNodeCount = 0u;
        std::uint32_t vertexCount = 0u;
        std::uint32_t triangleCount = 0u;
        std::uint32_t stringTableBytes = 0u;
        std::uint32_t reserved = 0u;
        float aabbMin[3] = { 0.0f, 0.0f, 0.0f };
        float aabbMax[3] = { 0.0f, 0.0f, 0.0f };
        float boundingSphere[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        std::uint64_t sourceHash = 0u;
    };

    struct SnanAsset
    {
        std::uint32_t flags = kAssetFlagNone;
        std::uint64_t sourceHash = 0u;
        float aabbMin[3] = { 0.0f, 0.0f, 0.0f };
        float aabbMax[3] = { 0.0f, 0.0f, 0.0f };
        float boundingSphere[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        std::vector<SnanSubmeshRecord> submeshes;
        std::vector<SnanMaterialRecord> materials;
        std::vector<SnanGpuGroup> groups;
        std::vector<SnanGpuCluster> clusters;
        std::vector<SnanGpuBvhNode> bvhNodes;
        std::vector<SnanGpuVertex> vertices;
        std::vector<std::uint32_t> packedTriangles; // i0 | (i1<<8) | (i2<<16)
    };

    struct RigidSpin
    {
        float pivot[3] = { 0.0f, 0.0f, 0.0f }; // Rotation pivot in asset-local space
        float axis[3]  = { 0.0f, 0.0f, 0.0f }; // Unit rotation axis in asset-local space
        float omega    = 0.0f;                 // Angular velocity in radians/second (0 = static)
        float phase    = 0.0f;                 // Base phase offset in radians
        [[nodiscard]] bool Active() const noexcept { return omega != 0.0f; }
        bool operator==(const RigidSpin&) const = default;
    };

    struct SnanValidationResult
    {
        bool ok = false;
        std::string error;
    };

    // Binary .snan serialization, deserialization, and structural invariant verification.
    [[nodiscard]] bool SaveSnanFile(const std::filesystem::path& path, const SnanAsset& asset, std::string* outError = nullptr);
    [[nodiscard]] bool WriteSnan(std::ostream& out, const SnanAsset& asset, std::string* outError = nullptr);
    // Cooker reuse only. Extract diffuse paths and alpha state without loading geometry sections.
    [[nodiscard]] bool ReadSnanDiffuseMaterials(std::istream& in, std::uint64_t bytes, std::uint64_t sourceHash,
                                               std::vector<SnanMaterialRecord>& materials, SnanFileHeader* header = nullptr);
    [[nodiscard]] bool LoadSnanFile(const std::filesystem::path& path, SnanAsset& outAsset, std::string* outError = nullptr);
    [[nodiscard]] SnanValidationResult ValidateSnanAsset(const SnanAsset& asset);
    [[nodiscard]] std::uint64_t ComputeFnv1a64(const void* data, std::size_t bytes) noexcept;
}
