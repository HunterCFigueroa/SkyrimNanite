#include "PCH.h"
#include "ActiveStaticShadowRegistry.h"
#include "ReadbackBudget.h"
#include "RuntimeBackend.h"
#include "SessionDiagnostics.h"
#include <bit>
#include <chrono>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <RE/B/bhkNiCollisionObject.h>
#include <RE/B/bhkRigidBody.h>
#include <RE/H/hkpRigidBody.h>

namespace snan::skse {
namespace {
using Microsoft::WRL::ComPtr;

shadow::Transform TransformOf(const RE::NiTransform& world) {
    shadow::Transform t;
    t.translate = {world.translate.x, world.translate.y, world.translate.z};
    std::memcpy(t.rotate.data(), world.rotate.entry, sizeof(t.rotate));
    t.scale = world.scale;
    return t;
}

bool EligibleReference(RE::TESObjectREFR& ref, bool trees) {
    using Base = shadow::Base;
    auto* object = ref.GetBaseObject();
    if (!object)
        return false;
    Base base = Base::Other;
    switch (object->GetFormType()) {
    case RE::FormType::Static:
        base = Base::Static;
        break;
    case RE::FormType::StaticCollection:
        base = Base::Collection;
        break;
    case RE::FormType::Tree:
        base = Base::Tree;
        break;
    default:
        return false;
    }
    using Extra = RE::ExtraDataType;
    // Allow kEnableStateParent: TrySuppress validates !ref->IsDisabled() on every draw and auto-evicts immediately.
    const bool unsafe = ref.extraList.HasType(Extra::kRefrPath) || ref.extraList.HasType(Extra::kAnimGraphManager) ||
                        ref.extraList.HasType(Extra::kAttachRef);
    return shadow::ReferenceEligibility{base,
                                        ref.Is(RE::FormType::Reference),
                                        ref.IsActor(),
                                        ref.IsDynamicForm(),
                                        ref.IsDisabled(),
                                        ref.IsDeleted(),
                                        ref.IsDestroyed(),
                                        ref.IsMarkedForDeletion(),
                                        unsafe}
        .Allows(trees);
}

shadow::Collision CollisionOf(RE::NiAVObject& object) {
    if (!object.collisionObject)
        return shadow::Collision::None;
    auto* collision = object.collisionObject->AsBhkNiCollisionObject();
    auto* body = collision && collision->body ? collision->body->AsBhkRigidBody() : nullptr;
    auto* rigid = body ? body->GetRigidBody() : nullptr;
    if (!rigid)
        return shadow::Collision::Fixed; // Static bhkSPCollisionObject / non-rigid collider on STAT/SCOL
    using Motion = RE::hkpMotion::MotionType;
    const auto mt = rigid->motion.type.get();
    if (mt == Motion::kFixed || mt == Motion::kKeyframed || mt == Motion::kInvalid)
        return shadow::Collision::Fixed;
    return shadow::Collision::UnverifiedOrMoving;
}

struct ShadowMaterial {
    std::uint32_t atlasSlice{};
    float alphaThreshold{};
    bool operator==(const ShadowMaterial&) const = default;
};
struct RebuildStats {
    unsigned refsTotal{}, refsEligible{}, branchRejected{}, shapesSeen{}, shapeRejected{}, extractFailed{};
    unsigned alphaMatched{}, alphaNoAtlas{}, treeInstances{};
};
bool EligibleShape(RE::BSTriShape& geom, bool includeAlphaTest, const IRuntimeNaniteBackend* atlas,
                   ShadowMaterial& material, bool& twoSided, RebuildStats& stats) {
    using Flag = RE::BSShaderProperty::EShaderPropertyFlag;
    auto& data = geom.GetGeometryRuntimeData();
    auto* prop = netimmerse_cast<RE::BSLightingShaderProperty*>(data.shaderProperty.get());
    if (!prop || prop->GetControllers() || (data.alphaProperty && data.alphaProperty->GetControllers()))
        return false;
    const auto flags = prop->flags;
    const bool excluded =
        data.skinInstance ||
        flags.any(Flag::kSkinned, Flag::kDecal, Flag::kDynamicDecal, Flag::kLODObjects, Flag::kHDLODObjects,
                  Flag::kLODLandscape, Flag::kRefraction, Flag::kTempRefraction, Flag::kTreeAnim, Flag::kBillboard);
    const bool test = data.alphaProperty && data.alphaProperty->GetAlphaTesting();
    const bool blend = data.alphaProperty && data.alphaProperty->GetAlphaBlending();
    twoSided = flags.any(Flag::kTwoSided);
    const shadow::ShapeEligibility eligibility{!geom.AsDynamicTriShape() &&
                                                   geom.GetType().get() == RE::BSGeometry::Type::kTriShape,
                                               true,
                                               flags.any(Flag::kCastShadows),
                                               excluded,
                                               blend,
                                               test};
    if (!eligibility.Allows(includeAlphaTest))
        return false;
    if (!test)
        return true;
    if (!atlas || !data.vertexDesc.HasFlag(RE::BSGraphics::Vertex::VF_UV) || !prop->material ||
        prop->material->GetType() != RE::BSShaderMaterial::Type::kLighting || flags.any(Flag::kVertexAlpha))
        return false;
    auto* lighting = static_cast<RE::BSLightingShaderMaterialBase*>(prop->material);
    if (lighting->materialAlpha != 1 || lighting->texCoordOffset[0].x != 0 || lighting->texCoordOffset[0].y != 0 ||
        lighting->texCoordScale[0].x != 1 || lighting->texCoordScale[0].y != 1)
        return false;
    const auto func = static_cast<RE::NiAlphaProperty::TestFunction>((data.alphaProperty->alphaFlags >> 10) & 7);
    using Test = RE::NiAlphaProperty::TestFunction;
    if (func != Test::kGreater && func != Test::kGreaterEqual)
        return false;
    material.alphaThreshold = data.alphaProperty->alphaThreshold / 255.f;
    if (func == Test::kGreater)
        material.alphaThreshold = std::nextafter(material.alphaThreshold, 2.f);
    const auto textures = lighting->GetTextureSet();
    const char* path = textures ? textures->GetTexturePath(RE::BSTextureSet::Texture::kDiffuse) : nullptr;
    material.atlasSlice = path && *path ? atlas->ResolveShadowDiffuseAtlasSlice(path) : 0;
    if (material.atlasSlice != 0)
        ++stats.alphaMatched;
    else
        ++stats.alphaNoAtlas;
    return material.atlasSlice != 0;
}

bool ValidateReadbackBuffer(ID3D11Device* device, ID3D11Buffer* src, UINT bytes, UINT binding, bool& outCacheable) {
    outCacheable = false;
    if (!src || !bytes)
        return false;
    D3D11_BUFFER_DESC desc{};
    src->GetDesc(&desc);
    if (desc.ByteWidth < bytes || !(desc.BindFlags & binding))
        return false;
    ComPtr<ID3D11Device> owner;
    src->GetDevice(&owner);
    if (owner.Get() != device)
        return false;
    const bool gpuWritable = (desc.BindFlags & (D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_STREAM_OUTPUT)) != 0u;
    outCacheable =
        !gpuWritable &&
        ((desc.Usage == D3D11_USAGE_IMMUTABLE) || (desc.Usage == D3D11_USAGE_DEFAULT && desc.CPUAccessFlags == 0u));
    return true;
}

struct Buffers {
    ID3D11Buffer *vertex{}, *index{};
    bool operator==(const Buffers&) const = default;
};
struct BufferHash {
    size_t operator()(const Buffers& b) const {
        return std::hash<void*>{}(b.vertex) ^ std::rotl(std::hash<void*>{}(b.index), 17);
    }
};
struct GeoCacheKey {
    ID3D11Buffer *vertex{}, *index{};
    std::uint64_t descriptor{};
    unsigned vertices{}, triangles{};
    bool needUV{};
    bool operator==(const GeoCacheKey&) const = default;
};
struct GeoCacheKeyHash {
    size_t operator()(const GeoCacheKey& k) const noexcept {
        std::size_t h = std::hash<void*>{}(k.vertex) ^ std::rotl(std::hash<void*>{}(k.index), 17);
        h ^= std::rotl(std::hash<std::uint64_t>{}(k.descriptor), 31);
        h ^= std::rotl(static_cast<std::size_t>(k.vertices) * 0x9E3779B97F4A7C15ull ^
                           (static_cast<std::size_t>(k.triangles) << 1u) ^ static_cast<std::size_t>(k.needUV),
                       7);
        return h;
    }
};
using BufferPin = std::pair<ComPtr<ID3D11Buffer>, ComPtr<ID3D11Buffer>>;
using PersistentGeoCache = shadow::BoundedGeoCache<GeoCacheKey, BufferPin, GeoCacheKeyHash>;

struct Layout {
    std::uint64_t descriptor{};
    unsigned vertices{}, triangles{};
    ShadowMaterial material{};
    bool operator==(const Layout&) const = default;
};
struct CachedMesh {
    Layout layout;
    std::uint32_t index{UINT32_MAX};
};

struct PendingMeshSlot {
    ShadowMeshData mesh;
    bool ready{false};
};

struct PendingMiss {
    std::uint32_t slot{};
    ComPtr<ID3D11Buffer> vbPin;
    ComPtr<ID3D11Buffer> ibPin;
    GeoCacheKey geoKey{};
    unsigned stride{};
    unsigned vertexCount{};
    unsigned triangleCount{};
    unsigned uvOffset{};
    UINT vbBytes{};
    UINT ibBytes{};
    bool needUV{};
    bool cacheable{};
};

struct PendingInstance {
    RE::NiPointer<RE::TESObjectREFR> ref;
    RE::NiPointer<RE::BSGeometry> geometry;
    shadow::Transform transform;
    std::uint32_t slot{};
    std::uint32_t flags{};
    bool isTree{};
    bool isPrimaryHit{};
};

struct MeshCache {
    ID3D11Device* device{};
    ID3D11DeviceContext* context{};
    PersistentGeoCache& persistent;
    std::unordered_map<Buffers, CachedMesh, BufferHash> byBuffers;
    std::vector<PendingMeshSlot> slots;
    std::vector<PendingMiss> misses;
    unsigned efNoRd{}, efVb{}, efIb{}, efCol{};
    unsigned geoHits{}, geoMisses{};
    bool readbackTimedOut{};

    // A shared buffer pair can only be substituted when both the draw range and material agree.
    // Cache misses are validated purely on CPU here and batched into 1-2 staging Map/Flush calls in FlushMisses().
    std::uint32_t Resolve(RE::BSTriShape& shape, const ShadowMaterial& material, bool& outPrimary) {
        outPrimary = true;
        auto& data = shape.GetGeometryRuntimeData();
        auto* renderer = data.rendererData;
        if (!renderer || !renderer->vertexBuffer || !renderer->indexBuffer) {
            ++efNoRd;
            return UINT32_MAX;
        }
        auto& counts = shape.GetTrishapeRuntimeData();
        // Use renderer->vertexDesc (the actual GPU vertex buffer's descriptor) as authoritative.
        const auto descBits = std::bit_cast<std::uint64_t>(renderer->vertexDesc);
        Layout layout{descBits, counts.vertexCount, counts.triangleCount, material};
        Buffers buffers{reinterpret_cast<ID3D11Buffer*>(renderer->vertexBuffer),
                        reinterpret_cast<ID3D11Buffer*>(renderer->indexBuffer)};
        auto [it, inserted] = byBuffers.try_emplace(buffers, CachedMesh{layout});
        auto& cached = it->second;
        outPrimary = inserted;
        if (inserted) {
            using V = RE::BSGraphics::Vertex;
            const bool needUV = material.atlasSlice != 0 && renderer->vertexDesc.HasFlag(V::VF_UV);
            const GeoCacheKey geoKey{buffers.vertex, buffers.index, descBits, counts.vertexCount, counts.triangleCount,
                                     needUV};
            PendingMeshSlot slot;
            slot.mesh.diffuseAtlasSlice = material.atlasSlice;
            slot.mesh.isAlphaTest = material.atlasSlice != 0;
            slot.mesh.alphaThreshold = material.alphaThreshold;
            if (const auto* hit = persistent.Find(geoKey)) {
                ++geoHits;
                slot.mesh.vertices = hit->vertices;
                slot.mesh.indices = hit->indices;
                slot.mesh.localSphere = hit->localSphere;
                slot.ready = true;
                cached.index = static_cast<std::uint32_t>(slots.size());
                slots.push_back(std::move(slot));
            } else {
                ++geoMisses;
                // BSGraphics::VertexDesc layout on Skyrim SE/AE (NIF stream 100):
                //   bits 0..3: vertex stride in DWORDs (4-byte units)
                //   VA_POSITION is ALWAYS at byte offset 0 and ALWAYS 32-bit float3 (16-byte float4 slot) on Skyrim SE/AE.
                const unsigned stride = static_cast<unsigned>(descBits & 15u) * 4u;
                const unsigned uvOffset = renderer->vertexDesc.GetAttributeOffset(V::VA_TEXCOORD0);
                if (!renderer->vertexDesc.HasFlag(V::VF_VERTEX) || renderer->vertexDesc.HasFlag(V::VF_SKINNED) ||
                    renderer->vertexDesc.HasFlag(V::VF_INSTANCEDATA) || !counts.vertexCount || !counts.triangleCount ||
                    stride < 12u) {
                    ++efVb;
                    return UINT32_MAX;
                }
                const std::uint64_t vbBytes64 = static_cast<std::uint64_t>(stride) * counts.vertexCount;
                const std::uint64_t ibBytes64 = static_cast<std::uint64_t>(counts.triangleCount) * 6ull;
                if (vbBytes64 == 0u || vbBytes64 > UINT32_MAX - 32u) {
                    ++efVb;
                    return UINT32_MAX;
                }
                if (ibBytes64 == 0u || ibBytes64 > UINT32_MAX - 32u) {
                    ++efIb;
                    return UINT32_MAX;
                }
                const auto vbBytes = static_cast<UINT>(vbBytes64);
                const auto ibBytes = static_cast<UINT>(ibBytes64);
                bool vbCacheable = false;
                if (!ValidateReadbackBuffer(device, buffers.vertex, vbBytes, D3D11_BIND_VERTEX_BUFFER, vbCacheable)) {
                    ++efVb;
                    return UINT32_MAX;
                }
                bool ibCacheable = false;
                if (!ValidateReadbackBuffer(device, buffers.index, ibBytes, D3D11_BIND_INDEX_BUFFER, ibCacheable)) {
                    ++efIb;
                    return UINT32_MAX;
                }
                cached.index = static_cast<std::uint32_t>(slots.size());
                slots.push_back(std::move(slot));
                misses.push_back(PendingMiss{cached.index,
                                             buffers.vertex,
                                             buffers.index,
                                             geoKey,
                                             stride,
                                             counts.vertexCount,
                                             counts.triangleCount,
                                             uvOffset,
                                             vbBytes,
                                             ibBytes,
                                             needUV,
                                             vbCacheable && ibCacheable});
            }
        }
        if (cached.index == UINT32_MAX || layout != cached.layout) {
            ++efCol;
            return UINT32_MAX;
        }
        return cached.index;
    }

    void FlushMisses() {
        if (misses.empty())
            return;
        std::vector<shadow::BatchReadbackSpan> spans;
        spans.reserve(misses.size());
        for (const auto& m : misses)
            spans.push_back({m.vbBytes, m.ibBytes});

        auto plan = shadow::PlanBatchedReadback(spans, shadow::kDefaultReadbackChunkBytes);
        if (plan.chunks.empty()) {
            efVb += static_cast<unsigned>(misses.size());
            return;
        }

        auto makeStaging = [&](UINT bytes, ComPtr<ID3D11Buffer>& out) {
            D3D11_BUFFER_DESC stage{};
            stage.ByteWidth = bytes;
            stage.Usage = D3D11_USAGE_STAGING;
            stage.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            return SUCCEEDED(device->CreateBuffer(&stage, nullptr, out.ReleaseAndGetAddressOf()));
        };

        ComPtr<ID3D11Buffer> staging;
        if (!makeStaging(plan.maxChunkBytes, staging)) {
            // Fall back to smaller 1 MiB staging chunks under severe host/GPU memory pressure.
            plan = shadow::PlanBatchedReadback(spans, 1024u * 1024u);
            if (plan.chunks.empty() || !makeStaging(plan.maxChunkBytes, staging)) {
                efVb += static_cast<unsigned>(misses.size());
                return;
            }
        }

        ReadbackBudget budget;
        for (const auto& chunk : plan.chunks) {
            for (std::size_t i = chunk.begin; i < chunk.end; ++i) {
                const auto& m = misses[i];
                const auto& pl = plan.placements[i];
                const D3D11_BOX vbRange{0u, 0u, 0u, m.vbBytes, 1u, 1u};
                context->CopySubresourceRegion(staging.Get(), 0u, pl.vbOffset, 0u, 0u, m.vbPin.Get(), 0u, &vbRange);
                const D3D11_BOX ibRange{0u, 0u, 0u, m.ibBytes, 1u, 1u};
                context->CopySubresourceRegion(staging.Get(), 0u, pl.ibOffset, 0u, 0u, m.ibPin.Get(), 0u, &ibRange);
            }
            D3D11_MAPPED_SUBRESOURCE mapped{};
            if (!budget.Map(context, staging.Get(), mapped)) {
                efVb += static_cast<unsigned>(misses.size() - chunk.begin);
                readbackTimedOut = true;
                break;
            }
            const auto* base = static_cast<const std::byte*>(mapped.pData);
            for (std::size_t i = chunk.begin; i < chunk.end; ++i) {
                const auto& m = misses[i];
                const auto& pl = plan.placements[i];
                shadow::DecodedShadowGeometry geo;
                bool failedVb = false;
                if (!shadow::DecodeShadowGeometryFromBytes(base + pl.vbOffset, m.stride, m.vertexCount, m.needUV,
                                                           m.uvOffset, base + pl.ibOffset, m.triangleCount, geo,
                                                           failedVb)) {
                    if (failedVb)
                        ++efVb;
                    else
                        ++efIb;
                    continue;
                }
                auto& dst = slots[m.slot];
                dst.mesh.localSphere = geo.localSphere;
                if (m.cacheable) {
                    dst.mesh.vertices = geo.vertices;
                    dst.mesh.indices = geo.indices;
                    persistent.Insert(m.geoKey, BufferPin{m.vbPin, m.ibPin}, std::move(geo));
                } else {
                    dst.mesh.vertices = std::move(geo.vertices);
                    dst.mesh.indices = std::move(geo.indices);
                }
                dst.ready = true;
            }
            context->Unmap(staging.Get(), 0u);
        }
    }
};

template <class Visit> void Walk(RE::NiAVObject& object, Visit& visit, RebuildStats& stats, unsigned depth = 0) {
    if (depth >= 128 || !shadow::AllowsBranch(object.GetAppCulled(), object.GetControllers() != nullptr,
                              object.AsSwitchNode() != nullptr, CollisionOf(object))) {
        ++stats.branchRejected;
        return;
    }
    if (auto* shape = object.AsTriShape()) {
        ++stats.shapesSeen;
        visit(*shape);
    } else if (auto* node = object.AsNode())
        for (auto& child : node->GetChildren())
            if (child)
                Walk(*child, visit, stats, depth + 1);
}
} // namespace

struct ActiveStaticShadowRegistry::Impl {
    struct RegisteredEntry {
        RE::NiPointer<RE::TESObjectREFR> ref;
        RE::NiPointer<RE::BSGeometry> geometry; // Pin both identities across asynchronous detach notifications.
        shadow::Registration registration;
    };
    std::unordered_map<const RE::BSGeometry*, RegisteredEntry> entries;
    PersistentGeoCache geoCache;
    ID3D11Device* geoCacheDevice{};
    bool lastRebuildTimedOut{};
};
ActiveStaticShadowRegistry::ActiveStaticShadowRegistry() : impl_(std::make_unique<Impl>()) {}
ActiveStaticShadowRegistry::~ActiveStaticShadowRegistry() = default;
bool ActiveStaticShadowRegistry::LastRebuildTimedOut() const noexcept { return impl_->lastRebuildTimedOut; }

void ActiveStaticShadowRegistry::Clear() { impl_->entries.clear(); }
void ActiveStaticShadowRegistry::ClearGeometryCache() {
    impl_->geoCache.Clear();
    impl_->geoCacheDevice = nullptr;
}

void ActiveStaticShadowRegistry::RebuildFromActiveGrid(ID3D11Device* device, ID3D11DeviceContext* context,
                                                       RE::TESWorldSpace* world, bool trees, bool alphaTest,
                                                       std::vector<ShadowMeshData>& meshes,
                                                       std::vector<ShadowInstanceData>& instances,
                                                       const IRuntimeNaniteBackend* atlas) {
    RebuildFromActiveScene(device, context, world, nullptr, trees, alphaTest, meshes, instances, atlas);
}

void ActiveStaticShadowRegistry::RebuildFromActiveScene(ID3D11Device* device, ID3D11DeviceContext* context,
                                                        RE::TESWorldSpace* world, RE::TESObjectCELL* interiorCell,
                                                        bool trees, bool alphaTest, std::vector<ShadowMeshData>& meshes,
                                                        std::vector<ShadowInstanceData>& instances,
                                                        const IRuntimeNaniteBackend* atlas) {
    const auto start = std::chrono::steady_clock::now();
    Clear();
    impl_->lastRebuildTimedOut = false;
    meshes.clear();
    instances.clear();
    if (!device || !context) {
        ClearGeometryCache();
        return;
    }
    if (impl_->geoCacheDevice != device) {
        impl_->geoCache.Clear();
        impl_->geoCacheDevice = device;
    }
    std::vector<RE::TESObjectCELL*> targetCells;
    const bool isInterior = interiorCell != nullptr;
    if (isInterior) {
        targetCells.push_back(interiorCell);
    } else {
        auto* tes = RE::TES::GetSingleton();
        auto* grid = tes ? tes->gridCells : nullptr;
        if (!grid || !grid->cells || !world) {
            ClearGeometryCache();
            return;
        }
        targetCells.reserve(static_cast<size_t>(grid->length) * grid->length);
        for (unsigned x = 0; x < grid->length; ++x)
            for (unsigned y = 0; y < grid->length; ++y)
                if (auto* cell = grid->GetCell(x, y))
                    targetCells.push_back(cell);
    }
    impl_->geoCache.BeginGeneration();
    MeshCache cache{device, context, impl_->geoCache, {}, {}, {}};
    cache.byBuffers.reserve(1024u);
    cache.slots.reserve(1024u);
    std::unordered_set<const RE::BSGeometry*> seenShapes;
    seenShapes.reserve(8192u);
    std::vector<PendingInstance> pendingInstances;
    pendingInstances.reserve(6144u);
    RebuildStats rstats{};
    unsigned cells{};
    for (auto* cell : targetCells) {
        std::vector<RE::NiPointer<RE::TESObjectREFR>> refs;
        {
            auto& cd = cell->GetRuntimeData();
            const diagnostics::LockScope breadcrumb("shadow-cell");
            RE::BSSpinLockGuard lock(cd.spinLock);
            if (!cell->IsAttached() || !cd.loadedData || !cd.loadedData->refsFullyLoaded)
                continue;
            if (isInterior) {
                if (!cell->IsInteriorCell())
                    continue;
            } else if (cd.worldSpace != world) {
                continue;
            }
            refs.assign(cd.references.begin(), cd.references.end());
        }
        ++cells;
        for (auto& ref : refs) {
            ++rstats.refsTotal;
            if (!ref || !EligibleReference(*ref, trees))
                continue;
            ++rstats.refsEligible;
            RE::NiPointer<RE::NiAVObject> root(ref->Get3D());
            if (!root)
                continue;
            const bool isTree = ref->GetBaseObject() && ref->GetBaseObject()->GetFormType() == RE::FormType::Tree;
            auto visit = [&](RE::BSTriShape& shape) {
                bool twoSided{};
                ShadowMaterial material;
                if (!seenShapes.insert(&shape).second)
                    return;
                if (!EligibleShape(shape, alphaTest, atlas, material, twoSided, rstats)) {
                    ++rstats.shapeRejected;
                    return;
                }
                bool isPrimary = true;
                const auto slotIndex = cache.Resolve(shape, material, isPrimary);
                if (slotIndex == UINT32_MAX) {
                    ++rstats.extractFailed;
                    return;
                }
                std::uint32_t flags = twoSided ? kShadowFlagDoubleSided : kShadowFlagNone;
                if (material.atlasSlice)
                    flags |= kShadowFlagAlphaTest;
                pendingInstances.push_back(PendingInstance{ref, RE::NiPointer<RE::BSGeometry>(&shape),
                                                           TransformOf(shape.world), slotIndex, flags, isTree,
                                                           isPrimary});
            };
            Walk(*root, visit, rstats);
        }
    }
    cache.FlushMisses();
    impl_->lastRebuildTimedOut = cache.readbackTimedOut;

    std::vector<std::uint32_t> slotToMeshIndex(cache.slots.size(), UINT32_MAX);
    meshes.reserve(cache.slots.size());
    for (std::size_t s = 0u; s < cache.slots.size(); ++s) {
        if (!cache.slots[s].ready)
            continue;
        slotToMeshIndex[s] = static_cast<std::uint32_t>(meshes.size());
        meshes.push_back(std::move(cache.slots[s].mesh));
    }
    instances.reserve(pendingInstances.size());
    impl_->entries.reserve(pendingInstances.size());
    for (auto& pi : pendingInstances) {
        const auto meshIndex = slotToMeshIndex[pi.slot];
        if (meshIndex == UINT32_MAX) {
            if (!pi.isPrimaryHit)
                ++cache.efCol;
            ++rstats.extractFailed;
            continue;
        }
        auto instance = shadow::MakeInstance(pi.transform, meshes[meshIndex].localSphere);
        if (!std::ranges::all_of(instance.worldSphere, [](float v) { return std::isfinite(v); }))
            continue;
        instance.meshIndex = meshIndex;
        instance.flags = pi.flags;
        if (pi.isTree)
            ++rstats.treeInstances;
        const auto index = static_cast<std::uint32_t>(instances.size());
        instances.push_back(instance);
        const auto* geomKey = pi.geometry.get();
        impl_->entries.emplace(geomKey,
                               Impl::RegisteredEntry{std::move(pi.ref), std::move(pi.geometry), {pi.transform, index}});
    }
    const std::size_t pruned = impl_->geoCache.PruneUnseen();
    const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    spdlog::info("ActiveStaticShadowRegistry: {} meshes, {} instances registered from {} {} cell(s) (id={:08X}) in "
                 "{:.1f} ms (geoCache hits={} misses={} pruned={} {:.2f} MiB; refs {}/{}, trees={}, alpha={}/{} "
                 "matched/noAtlas, branchRej {}, shapes {}, shapeRej {}, extractFail {} [noRd={} vb={} ib={} col={}])",
                 meshes.size(), instances.size(), cells, isInterior ? "interior" : "exterior",
                 isInterior ? interiorCell->GetFormID() : world->GetFormID(), ms, cache.geoHits, cache.geoMisses,
                 pruned, static_cast<double>(impl_->geoCache.Bytes()) / 1048576.0, rstats.refsEligible,
                 rstats.refsTotal, rstats.treeInstances, rstats.alphaMatched, rstats.alphaNoAtlas,
                 rstats.branchRejected, rstats.shapesSeen, rstats.shapeRejected, rstats.extractFailed, cache.efNoRd,
                 cache.efVb, cache.efIb, cache.efCol);
}
bool ActiveStaticShadowRegistry::TrySuppress(const RE::BSGeometry* geom, std::uint32_t& evictedIndex,
                                             std::uint32_t* outSuppressedInstanceIndex) {
    evictedIndex = UINT32_MAX;
    auto it = impl_->entries.find(geom);
    if (it == impl_->entries.end() || it->second.registration.evicted)
        return false;
    auto& entry = it->second;
    const bool live = entry.ref && !entry.ref->IsDisabled() && !entry.ref->IsDeleted() && !geom->GetAppCulled();
    if (!entry.registration.TrySuppress(live, TransformOf(geom->world), evictedIndex))
        return false;
    if (outSuppressedInstanceIndex)
        *outSuppressedInstanceIndex = entry.registration.instanceIndex;
    return true;
}
} // namespace snan::skse
