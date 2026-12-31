#include "core/SnanFormat.h"

#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace snan
{
    bool SnanMaterialRecord::PbrWithoutGlow(bool pbrShader) const
    {
        if (!maskOrGlowPath.empty()) return false;
        if (pbrShader) return true;
        // NIF texture paths may be relative to Data or to its textures directory.
        auto path = diffusePath;
        for (char& c : path)
            c = c == '/' ? '\\' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return path.starts_with("textures\\pbr\\") || path.starts_with("pbr\\");
    }

    void SnanMaterialRecord::RepairLegacyPbrEmission()
    {
        // Older cooks stored the emissive tint in place of the neutral diffuse multiplier.
        if ((flags & kMaterialFlagOwnEmit) && PbrWithoutGlow()) {
            flags &= ~kMaterialFlagOwnEmit;
            baseColor[0] = baseColor[1] = baseColor[2] = 1.f;
        }
    }

    namespace
    {
        struct DiskMaterialEntry
        {
            std::uint32_t flags = 0u;
            float alphaThreshold = 0.5f;
            float baseColor[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
            float specularStrength = 1.0f;
            float glossiness = 32.0f;
            float emissiveMultiple = 0.0f;
            std::uint32_t diffuseOffset = 0u;
            std::uint32_t diffuseLength = 0u;
            std::uint32_t normalOffset = 0u;
            std::uint32_t normalLength = 0u;
            std::uint32_t maskOffset = 0u;
            std::uint32_t maskLength = 0u;
            std::uint32_t envOffset = 0u;
            std::uint32_t envLength = 0u;
        };

        template <typename T>
        bool WriteVec(std::ostream& out, const std::vector<T>& v)
        {
            if (v.empty()) {
                return true;
            }
            out.write(reinterpret_cast<const char*>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(T)));
            return static_cast<bool>(out);
        }

        template <typename T>
        bool ReadVec(std::ifstream& in, std::vector<T>& v, std::uint32_t count)
        {
            v.resize(count);
            if (count == 0u) {
                return true;
            }
            in.read(reinterpret_cast<char*>(v.data()),
                static_cast<std::streamsize>(static_cast<std::size_t>(count) * sizeof(T)));
            return static_cast<bool>(in);
        }

        void SetError(std::string* outError, const std::string& msg)
        {
            if (outError) {
                *outError = msg;
            }
        }
    }

    std::uint64_t ComputeFnv1a64(const void* data, std::size_t bytes) noexcept
    {
        std::uint64_t hash = 14695981039346656037ull;
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < bytes; ++i) {
            hash ^= static_cast<std::uint64_t>(p[i]);
            hash *= 1099511628211ull;
        }
        return hash;
    }

    SnanValidationResult ValidateSnanAsset(const SnanAsset& asset)
    {
        auto fail = [](const std::string& msg) {
            return SnanValidationResult{ false, msg };
        };

        if (asset.submeshes.empty() && !asset.clusters.empty()) {
            return fail("Asset has clusters but zero submeshes.");
        }

        for (std::size_t si = 0; si < asset.submeshes.size(); ++si) {
            const auto& s = asset.submeshes[si];
            if (s.materialIndex >= asset.materials.size() && !asset.materials.empty()) {
                return fail("Submesh materialIndex out of range.");
            }
            if (static_cast<std::size_t>(s.groupOffset) + s.groupCount > asset.groups.size()) {
                return fail("Submesh group range out of bounds.");
            }
            if (static_cast<std::size_t>(s.clusterOffset) + s.clusterCount > asset.clusters.size()) {
                return fail("Submesh cluster range out of bounds.");
            }
            if (static_cast<std::size_t>(s.bvhNodeOffset) + s.bvhNodeCount > asset.bvhNodes.size()) {
                return fail("Submesh BVH range out of bounds.");
            }
        }

        for (std::size_t gi = 0; gi < asset.groups.size(); ++gi) {
            const auto& g = asset.groups[gi];
            if (!std::isfinite(g.center[0]) || !std::isfinite(g.center[1]) || !std::isfinite(g.center[2]) ||
                !std::isfinite(g.radius) || g.radius < 0.0f) {
                return fail("Group has invalid bounding sphere.");
            }
            if (std::isnan(g.error) || g.error < 0.0f) {
                return fail("Group has NaN or negative error.");
            }
            if (static_cast<std::size_t>(g.clusterOffset) + g.clusterCount > asset.clusters.size()) {
                return fail("Group cluster range out of bounds.");
            }
        }

        for (std::size_t ci = 0; ci < asset.clusters.size(); ++ci) {
            const auto& c = asset.clusters[ci];
            const std::uint16_t vCount = UnpackClusterVertexCount(c.packedCounts);
            const std::uint16_t tCount = UnpackClusterTriangleCount(c.packedCounts);
            if (vCount == 0u || vCount > kMaxClusterVertices) {
                return fail("Cluster vertexCount out of [1, kMaxClusterVertices].");
            }
            if (tCount == 0u || tCount > kMaxClusterTriangles) {
                return fail("Cluster triangleCount out of [1, kMaxClusterTriangles].");
            }
            if (static_cast<std::size_t>(c.vertexOffset) + vCount > asset.vertices.size()) {
                return fail("Cluster vertex range out of bounds.");
            }
            if (static_cast<std::size_t>(c.triangleOffset) + tCount > asset.packedTriangles.size()) {
                return fail("Cluster triangle range out of bounds.");
            }
            if (c.parentGroup >= asset.groups.size()) {
                return fail("Cluster parentGroup out of bounds.");
            }
            if (c.refinedGroup >= 0 && static_cast<std::size_t>(c.refinedGroup) >= asset.groups.size()) {
                return fail("Cluster refinedGroup out of bounds.");
            }
            if (c.refinedGroup >= 0) {
                const float parentErr = asset.groups[c.parentGroup].error;
                const float refinedErr = asset.groups[static_cast<std::size_t>(c.refinedGroup)].error;
                if (parentErr < refinedErr) {
                    std::ostringstream oss;
                    oss << "Non-monotonic DAG error at cluster " << ci
                        << ": parentGroup(" << c.parentGroup << ").error=" << parentErr
                        << " < refinedGroup(" << c.refinedGroup << ").error=" << refinedErr;
                    return fail(oss.str());
                }
            }
            for (std::uint16_t t = 0; t < tCount; ++t) {
                const std::uint32_t tri = asset.packedTriangles[static_cast<std::size_t>(c.triangleOffset) + t];
                const std::uint32_t i0 = tri & 0xFFu;
                const std::uint32_t i1 = (tri >> 8u) & 0xFFu;
                const std::uint32_t i2 = (tri >> 16u) & 0xFFu;
                if (i0 >= vCount || i1 >= vCount || i2 >= vCount) {
                    return fail("Cluster local triangle index exceeds cluster vertexCount.");
                }
            }
        }

        for (std::size_t ni = 0; ni < asset.bvhNodes.size(); ++ni) {
            const auto& n = asset.bvhNodes[ni];
            if (n.groupIndex >= 0) {
                if (static_cast<std::size_t>(n.groupIndex) >= asset.groups.size()) {
                    return fail("BVH leaf groupIndex out of bounds.");
                }
            } else if (static_cast<std::size_t>(n.childOffset) + n.childCount > asset.bvhNodes.size()) {
                return fail("BVH internal child range out of bounds.");
            }
        }

        return { true, {} };
    }

    bool WriteSnan(std::ostream& out, const SnanAsset& asset, std::string* outError)
    {
        const auto val = ValidateSnanAsset(asset);
        if (!val.ok) {
            SetError(outError, "Validation failed before save: " + val.error);
            return false;
        }

        std::string stringTable;
        std::vector<DiskMaterialEntry> diskMaterials;
        diskMaterials.reserve(asset.materials.size());

        auto appendStr = [&](const std::string& s, std::uint32_t& off, std::uint32_t& len) {
            off = static_cast<std::uint32_t>(stringTable.size());
            len = static_cast<std::uint32_t>(s.size());
            stringTable.append(s);
        };

        for (const auto& m : asset.materials) {
            DiskMaterialEntry dm{};
            dm.flags = m.flags;
            dm.alphaThreshold = m.alphaThreshold;
            std::memcpy(dm.baseColor, m.baseColor, sizeof(dm.baseColor));
            dm.specularStrength = m.specularStrength;
            dm.glossiness = m.glossiness;
            dm.emissiveMultiple = m.emissiveMultiple;
            appendStr(m.diffusePath, dm.diffuseOffset, dm.diffuseLength);
            appendStr(m.normalPath, dm.normalOffset, dm.normalLength);
            appendStr(m.maskOrGlowPath, dm.maskOffset, dm.maskLength);
            appendStr(m.envMapPath, dm.envOffset, dm.envLength);
            diskMaterials.push_back(dm);
        }

        SnanFileHeader hdr{};
        hdr.magic = kSnanMagic;
        hdr.version = kSnanVersion;
        hdr.flags = asset.flags;
        hdr.submeshCount = static_cast<std::uint32_t>(asset.submeshes.size());
        hdr.materialCount = static_cast<std::uint32_t>(diskMaterials.size());
        hdr.groupCount = static_cast<std::uint32_t>(asset.groups.size());
        hdr.clusterCount = static_cast<std::uint32_t>(asset.clusters.size());
        hdr.bvhNodeCount = static_cast<std::uint32_t>(asset.bvhNodes.size());
        hdr.vertexCount = static_cast<std::uint32_t>(asset.vertices.size());
        hdr.triangleCount = static_cast<std::uint32_t>(asset.packedTriangles.size());
        hdr.stringTableBytes = static_cast<std::uint32_t>(stringTable.size());
        std::memcpy(hdr.aabbMin, asset.aabbMin, sizeof(hdr.aabbMin));
        std::memcpy(hdr.aabbMax, asset.aabbMax, sizeof(hdr.aabbMax));
        std::memcpy(hdr.boundingSphere, asset.boundingSphere, sizeof(hdr.boundingSphere));
        hdr.sourceHash = asset.sourceHash;

        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!out ||
            !WriteVec(out, asset.submeshes) ||
            !WriteVec(out, diskMaterials) ||
            !WriteVec(out, asset.groups) ||
            !WriteVec(out, asset.clusters) ||
            !WriteVec(out, asset.bvhNodes) ||
            !WriteVec(out, asset.vertices) ||
            !WriteVec(out, asset.packedTriangles)) {
            SetError(outError, "Failed writing binary sections");
            return false;
        }

        if (!stringTable.empty()) {
            out.write(stringTable.data(), static_cast<std::streamsize>(stringTable.size()));
            if (!out) {
                SetError(outError, "Failed writing string table");
                return false;
            }
        }
        return true;
    }

    bool SaveSnanFile(const std::filesystem::path& path, const SnanAsset& asset, std::string* outError)
    {
        // An invalid asset leaves an existing file alone.
        if (const auto valid = ValidateSnanAsset(asset); !valid.ok) {
            SetError(outError, "Validation failed before save to " + path.string() + ": " + valid.error);
            return false;
        }
        std::error_code ec;
        if (path.has_parent_path()) {
            std::filesystem::create_directories(path.parent_path(), ec);
        }
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) {
            SetError(outError, "Failed to open output file for writing: " + path.string());
            return false;
        }
        if (!WriteSnan(out, asset, outError)) {
            if (outError) *outError += ": " + path.string();
            return false;
        }
        return true;
    }

    bool ReadSnanDiffuseMaterials(std::istream& in, std::uint64_t bytes, std::uint64_t sourceHash,
                                  std::vector<SnanMaterialRecord>& materials, SnanFileHeader* header)
    {
        SnanFileHeader h{};
        if (!in.read(reinterpret_cast<char*>(&h), sizeof(h)) || h.magic != kSnanMagic ||
            h.version != kSnanVersion || h.sourceHash != sourceHash || !h.materialCount ||
            h.materialCount > 65536 || h.stringTableBytes > (16u << 20)) return false;
        // Use the serializer's own record layout and check every offset before allocating.
        const std::uint64_t begin = sizeof(h) + std::uint64_t(h.submeshCount) * sizeof(SnanSubmeshRecord);
        const std::uint64_t table = begin + h.materialCount * sizeof(DiskMaterialEntry) +
            h.groupCount * sizeof(SnanGpuGroup) + h.clusterCount * sizeof(SnanGpuCluster) +
            h.bvhNodeCount * sizeof(SnanGpuBvhNode) + h.vertexCount * sizeof(SnanGpuVertex) +
            h.triangleCount * sizeof(std::uint32_t);
        if (table + h.stringTableBytes != bytes) return false;
        std::vector<DiskMaterialEntry> records(h.materialCount);
        std::string strings(h.stringTableBytes, '\0');
        if (!in.seekg(begin) || !in.read(reinterpret_cast<char*>(records.data()),
                                        std::streamsize(records.size() * sizeof(DiskMaterialEntry))) ||
            !in.seekg(table) || !in.read(strings.data(), std::streamsize(strings.size()))) return false;
        std::vector<SnanMaterialRecord> out;
        std::size_t available = strings.size();
        for (const auto& r : records) {
            if (!std::isfinite(r.alphaThreshold) || r.alphaThreshold < 0 || r.alphaThreshold > 1 ||
                r.diffuseLength > available || std::uint64_t(r.diffuseOffset) + r.diffuseLength > strings.size())
                return false;
            available -= r.diffuseLength;
            auto& m = out.emplace_back();
            m.flags = r.flags;
            m.alphaThreshold = r.alphaThreshold;
            m.baseColor[3] = r.baseColor[3];
            m.diffusePath.assign(strings.data() + r.diffuseOffset, r.diffuseLength);
        }
        materials = std::move(out);
        if (header) *header = h;
        return true;
    }

    bool LoadSnanFile(const std::filesystem::path& path, SnanAsset& outAsset, std::string* outError)
    {
        outAsset = SnanAsset{};
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            SetError(outError, "Failed to open .snan file: " + path.string());
            return false;
        }

        SnanFileHeader hdr{};
        in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!in) {
            SetError(outError, "Failed reading .snan header.");
            return false;
        }
        if (hdr.magic != kSnanMagic) {
            SetError(outError, "Invalid .snan magic.");
            return false;
        }
        if (hdr.version != kSnanVersion) {
            SetError(outError, "Unsupported .snan version.");
            return false;
        }

        outAsset.flags = hdr.flags;
        outAsset.sourceHash = hdr.sourceHash;
        std::memcpy(outAsset.aabbMin, hdr.aabbMin, sizeof(hdr.aabbMin));
        std::memcpy(outAsset.aabbMax, hdr.aabbMax, sizeof(hdr.aabbMax));
        std::memcpy(outAsset.boundingSphere, hdr.boundingSphere, sizeof(hdr.boundingSphere));

        std::vector<DiskMaterialEntry> diskMaterials;
        if (!ReadVec(in, outAsset.submeshes, hdr.submeshCount) ||
            !ReadVec(in, diskMaterials, hdr.materialCount) ||
            !ReadVec(in, outAsset.groups, hdr.groupCount) ||
            !ReadVec(in, outAsset.clusters, hdr.clusterCount) ||
            !ReadVec(in, outAsset.bvhNodes, hdr.bvhNodeCount) ||
            !ReadVec(in, outAsset.vertices, hdr.vertexCount) ||
            !ReadVec(in, outAsset.packedTriangles, hdr.triangleCount)) {
            SetError(outError, "Truncated .snan binary sections.");
            return false;
        }

        std::string stringTable;
        if (hdr.stringTableBytes > 0u) {
            stringTable.resize(hdr.stringTableBytes);
            in.read(stringTable.data(), static_cast<std::streamsize>(hdr.stringTableBytes));
            if (!in) {
                SetError(outError, "Truncated .snan string table.");
                return false;
            }
        }

        auto extractStr = [&](std::uint32_t off, std::uint32_t len, std::string& dst) -> bool {
            if (static_cast<std::size_t>(off) + len > stringTable.size()) {
                return false;
            }
            dst.assign(stringTable.data() + off, len);
            return true;
        };

        outAsset.materials.reserve(diskMaterials.size());
        for (const auto& dm : diskMaterials) {
            SnanMaterialRecord m{};
            m.flags = dm.flags;
            m.alphaThreshold = dm.alphaThreshold;
            std::memcpy(m.baseColor, dm.baseColor, sizeof(m.baseColor));
            m.specularStrength = dm.specularStrength;
            m.glossiness = dm.glossiness;
            m.emissiveMultiple = dm.emissiveMultiple;
            if (!extractStr(dm.diffuseOffset, dm.diffuseLength, m.diffusePath) ||
                !extractStr(dm.normalOffset, dm.normalLength, m.normalPath) ||
                !extractStr(dm.maskOffset, dm.maskLength, m.maskOrGlowPath) ||
                !extractStr(dm.envOffset, dm.envLength, m.envMapPath)) {
                SetError(outError, "Invalid string table slice in .snan material.");
                return false;
            }
            outAsset.materials.push_back(std::move(m));
        }

        const auto val = ValidateSnanAsset(outAsset);
        if (!val.ok) {
            SetError(outError, "Loaded .snan failed validation: " + val.error);
            return false;
        }
        return true;
    }
}
