#include "PCH.h"
#include "ActiveCellWhitelistCensus.h"
#include "RuntimeBackend.h"
#include "core/SnanFormat.h"
#include "viewer/SceneBuilder.h"
#include "world/BsaReader.h"
#include <RE/B/bhkNiCollisionObject.h>
#include <RE/B/bhkRigidBody.h>
#include <RE/H/hkpRigidBody.h>
#include <RE/T/TESObjectSTAT.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace snan::skse::whitelist_census {
namespace {

template <class T>
std::uintptr_t Key(const T* p) noexcept {
    return reinterpret_cast<std::uintptr_t>(p);
}

enum class Zone : std::uint8_t { Ring0 = 0, Ring1 = 1, Ring2 = 2, SkyCell = 3, Persistent = 4, Count = 5 };
enum class Kind : std::uint8_t { Other = 0, Static, StaticCollection, Tree, MovableStatic, Actor, Count };

enum class RejectReason : std::uint8_t {
    None = 0,
    DynamicOrDisabled,
    EnableParent,
    NonRigidOrMoving,
    Skinned,
    AlphaBlend,
    AlphaTest,
    Decal,
    TwoSided,
    NonLightingOrLod,
    Parallax,
    TruePbr,
    VertexAlpha,
    AltTexture,
    ProjectedSnow,
    EnvOrEmit,
    NotCooked,
    CookedCondition,
    BosBaseMismatch,
    TransformMismatch,
    CookedAnimatedOrQuest,
    CookedMaterialUnsupported,
    Count
};

constexpr const char* RejectName(RejectReason r) noexcept {
    switch (r) {
    case RejectReason::None: return "none";
    case RejectReason::DynamicOrDisabled: return "dynOrDisabled";
    case RejectReason::EnableParent: return "enableParent";
    case RejectReason::NonRigidOrMoving: return "nonRigid";
    case RejectReason::Skinned: return "skinned";
    case RejectReason::AlphaBlend: return "alphaBlend";
    case RejectReason::AlphaTest: return "alphaTest";
    case RejectReason::Decal: return "decal";
    case RejectReason::TwoSided: return "twoSided";
    case RejectReason::NonLightingOrLod: return "nonLightingOrLod";
    case RejectReason::Parallax: return "parallax";
    case RejectReason::TruePbr: return "truePbr";
    case RejectReason::VertexAlpha: return "vertexAlpha";
    case RejectReason::AltTexture: return "altTex";
    case RejectReason::ProjectedSnow: return "projSnow";
    case RejectReason::EnvOrEmit: return "envOrEmit";
    case RejectReason::NotCooked: return "notCooked";
    case RejectReason::CookedCondition: return "cookedCond";
    case RejectReason::BosBaseMismatch: return "bosBaseMismatch";
    case RejectReason::TransformMismatch: return "xformMismatch";
    case RejectReason::CookedAnimatedOrQuest: return "cookedAnim";
    case RejectReason::CookedMaterialUnsupported: return "cookedMat";
    default: return "unknown";
    }
}

struct Owner {
    std::uintptr_t root{};
    std::uint32_t form{};
    std::uint32_t base{};
    Zone zone{Zone::Ring2};
    Kind kind{Kind::Other};
    StaticCategory category{StaticCategory::Other};
    bool persistent{};
    bool parent{};
    bool altTex{};
    bool excluded{};
    viewer::CookedPlacementQuery cooked{};
    std::string model;
};

struct Bucket {
    std::uint64_t draws{};
    std::uint64_t tris{};
    std::uint64_t ns{};
    void Add(std::uint64_t t, std::uint64_t dt) noexcept {
        ++draws;
        tris += t;
        ns += dt;
    }
};

struct TierStats {
    Bucket normal{};
    Bucket depthPrepass{};
    std::unordered_set<std::uint32_t> refs;
    std::unordered_set<std::uintptr_t> shapes;
    std::array<Bucket, 5> byCatNormal{};
    std::array<Bucket, 5> byCatDepth{};
    std::array<Bucket, static_cast<std::size_t>(Zone::Count)> byZoneNormal{};
    std::array<Bucket, static_cast<std::size_t>(Zone::Count)> byZoneDepth{};
    std::unordered_map<std::string, Bucket> byModel;
};

struct Sample {
    std::uint64_t frame{};
    std::uint32_t world{};
    int centerX{}, centerY{};
    unsigned cells{};
    unsigned skyRefs{}, persistentRefs{};
    bool datasetReady{};
    bool paused{};
    std::unordered_map<std::uintptr_t, Owner> owners;

    // Whole-frame breakdown by render mode
    Bucket modeNormal{};
    Bucket modeDepthPrepass{}; // 0x01..0x0C (primarily kShadowMask 0x0C)
    Bucket modeShadowMap{};    // 0x0D..0x10
    Bucket modeOther{};        // > 0x10

    // kNormal breakdown by BSShader::Type
    Bucket shLighting{}, shGrass{}, shDistantTree{}, shWater{}, shSky{}, shEffect{}, shParticle{}, shOther{};

    // Matched active-cell draws (kNormal & kShadowMask)
    Bucket matchedNormal{};
    Bucket matchedDepth{};
    std::array<Bucket, static_cast<std::size_t>(Kind::Count)> byKindNormal{};
    std::array<Bucket, static_cast<std::size_t>(Kind::Count)> byKindDepth{};
    std::array<Bucket, 5> rawStatByCatNormal{};
    std::array<Bucket, 5> rawStatByCatDepth{};

    // Rejection funnel for primary target categories (Mountain | RockCliff | Architecture) in kNormal
    std::array<Bucket, static_cast<std::size_t>(RejectReason::Count)> rejectNormal{};
    std::unordered_map<std::string, std::pair<RejectReason, Bucket>> rejectedModels;

    // Whitelist tiers
    TierStats strictClean{};
    TierStats strictPlusSnowEnv{};
    TierStats strictPlusParallax{};
    TierStats strictPlusPbr{};
    TierStats strictAllStatics{};
};

thread_local std::unique_ptr<Sample> sample;

bool IsExcludedRef(RE::TESObjectREFR& ref) {
    return ref.IsDynamicForm() || ref.IsDisabled() || ref.IsDeleted() || ref.IsDestroyed() ||
           ref.IsMarkedForDeletion() || ref.extraList.HasType(RE::ExtraDataType::kRefrPath) ||
           ref.extraList.HasType(RE::ExtraDataType::kAnimGraphManager) ||
           ref.extraList.HasType(RE::ExtraDataType::kAttachRef);
}

Owner ReadOwner(RE::TESObjectREFR& ref, Zone zone, const IRuntimeNaniteBackend* backend) {
    Owner o{};
    o.form = ref.GetFormID();
    o.zone = zone;
    o.persistent = ref.IsPersistent();
    o.parent = ref.extraList.HasType(RE::ExtraDataType::kEnableStateParent);
    o.excluded = IsExcludedRef(ref);

    auto* base = ref.GetBaseObject();
    if (ref.IsActor()) {
        o.kind = Kind::Actor;
        return o;
    }
    if (!base) return o;
    o.base = base->GetFormID();
    switch (base->GetFormType()) {
    case RE::FormType::Static:
        o.kind = Kind::Static;
        break;
    case RE::FormType::StaticCollection:
        o.kind = Kind::StaticCollection;
        break;
    case RE::FormType::Tree:
        o.kind = Kind::Tree;
        return o;
    case RE::FormType::MovableStatic:
        o.kind = Kind::MovableStatic;
        return o;
    default:
        o.kind = Kind::Other;
        return o;
    }

    if (auto* data = ref.loadedData) {
        o.root = Key(data->data3D.get());
    }
    if (auto* stat = base->As<RE::TESObjectSTAT>()) {
        o.altTex = stat->numAlternateTextures != 0;
        if (const auto* path = stat->GetModel(); path && *path) {
            o.model = world::NormalizeVirtualPath(path);
        }
    } else if (auto* model = base->As<RE::TESModel>()) {
        if (const auto* path = model->GetModel(); path && *path) {
            o.model = world::NormalizeVirtualPath(path);
        }
    }
    o.category = ClassifyStaticCategory(o.model);
    if (backend && o.form) {
        const auto pos = ref.GetPosition();
        const auto rot = ref.GetAngle();
        o.cooked = backend->QueryCookedPlacement(o.form, o.base, {pos.x, pos.y, pos.z}, {rot.x, rot.y, rot.z},
                                                 ref.GetScale());
    }
    return o;
}

struct ShapeCheck {
    bool rigid{};
    bool skinned{};
    bool alphaBlend{};
    bool alphaTest{};
    bool decal{};
    bool twoSided{};
    bool nonLightingOrLod{};
    bool parallax{};
    bool truePbr{};
    bool vertexAlpha{};
    bool projectedSnow{};
    bool envOrEmit{};
};

ShapeCheck InspectShape(RE::BSRenderPass& pass, std::uintptr_t root, bool alphaTestArg, bool isNormalPass) {
    using Flag = RE::BSShaderProperty::EShaderPropertyFlag;
    using Feature = RE::BSShaderMaterial::Feature;
    ShapeCheck out{};

    auto* geom = pass.geometry;
    const auto& data = geom->GetGeometryRuntimeData();
    // On kShadowMask depth prepass, pass.shaderProperty may be a depth-only helper; always inspect the
    // geometry's own BSLightingShaderProperty when present so kShadowMask and kNormal classify consistently.
    const auto* geomLighting = netimmerse_cast<RE::BSLightingShaderProperty*>(data.shaderProperty.get());
    const auto* prop = isNormalPass && pass.shaderProperty ? pass.shaderProperty :
                       (geomLighting ? static_cast<const RE::BSShaderProperty*>(geomLighting) : pass.shaderProperty);

    out.skinned = data.skinInstance || (prop && prop->flags.any(Flag::kSkinned));
    const bool blend = data.alphaProperty && data.alphaProperty->GetAlphaBlending();
    const bool test = alphaTestArg || (data.alphaProperty && data.alphaProperty->GetAlphaTesting());
    out.alphaBlend = blend;
    out.alphaTest = test && !blend;
    out.decal = prop && prop->flags.any(Flag::kDecal, Flag::kDynamicDecal);
    out.twoSided = prop && prop->flags.any(Flag::kTwoSided);

    bool animated = (prop && prop->GetControllers()) ||
                    (data.alphaProperty && data.alphaProperty->GetControllers());
    bool moving = false;
    bool rooted = false;
    auto* node = static_cast<RE::NiAVObject*>(geom);
    for (unsigned n = 0; node && n < 64u; ++n, node = node->parent) {
        animated |= (node->GetControllers() != nullptr) || (node->AsSwitchNode() != nullptr);
        if (node->collisionObject) {
            auto* collision = node->collisionObject->AsBhkNiCollisionObject();
            auto* body = collision && collision->body ? collision->body->AsBhkRigidBody() : nullptr;
            auto* rigid = body ? body->GetRigidBody() : nullptr;
            if (rigid) {
                const auto mt = rigid->motion.type.get();
                if (mt != RE::hkpMotion::MotionType::kFixed && mt != RE::hkpMotion::MotionType::kInvalid) {
                    moving = true;
                }
            }
        }
        if (Key(node) == root) {
            rooted = true;
            break;
        }
    }
    const bool triShape = !geom->AsDynamicTriShape() &&
                          geom->GetType().get() == RE::BSGeometry::Type::kTriShape;
    out.rigid = (root != 0) && rooted && !animated && !moving && triShape;

    const bool lightingShader = isNormalPass
        ? (pass.shader && pass.shader->shaderType.get() == RE::BSShader::Type::Lighting)
        : (geomLighting != nullptr);
    const bool badShaderFlags = !prop || !prop->material ||
        prop->flags.any(Flag::kTreeAnim, Flag::kBillboard, Flag::kRefraction, Flag::kTempRefraction,
                        Flag::kRefractionFalloff, Flag::kLODObjects, Flag::kHDLODObjects, Flag::kLODLandscape,
                        Flag::kMultiTextureLandscape);
    out.nonLightingOrLod = !lightingShader || badShaderFlags;

    const auto feature = (prop && prop->material) ? prop->material->GetFeature() : Feature::kNone;
    out.parallax = feature == Feature::kParallax || feature == Feature::kParallaxOcc ||
                   feature == Feature::kMultilayerParallax ||
                   (prop && prop->flags.any(Flag::kParallax, Flag::kParallaxOcclusion, Flag::kMultiLayerParallax));
    // SLSF2_UNUSED01 (kMenuScreen) is repurposed by Community Shaders True PBR.
    out.truePbr = prop && prop->flags.any(Flag::kMenuScreen);
    out.vertexAlpha = prop && prop->flags.any(Flag::kVertexAlpha);
    out.projectedSnow = prop && prop->flags.any(Flag::kProjectedUV, Flag::kSnow, Flag::kMultiIndexSnow);
    const auto* lightingProp =
        netimmerse_cast<const RE::BSLightingShaderProperty*>(prop);
    const bool activeOwnEmit = prop && prop->flags.any(Flag::kOwnEmit) && lightingProp &&
                               lightingProp->emissiveMult > 0.001f && lightingProp->emissiveColor &&
                               (lightingProp->emissiveColor->red > 0.001f ||
                                lightingProp->emissiveColor->green > 0.001f ||
                                lightingProp->emissiveColor->blue > 0.001f);
    out.envOrEmit = feature == Feature::kEnvironmentMap ||
                    (prop && prop->flags.any(Flag::kEnvMap, Flag::kGlowMap)) || activeOwnEmit;
    return out;
}

bool CookedMaterialCleanOpaque(const viewer::CookedPlacementQuery& q) noexcept {
    constexpr std::uint32_t kDisallowed =
        kMaterialFlagAlphaTest | kMaterialFlagDoubleSided | kMaterialFlagFoliage | viewer::kMissingDiffuse;
    return (q.materialFlagsOr & kDisallowed) == 0u;
}

RejectReason ClassifyCookedFailure(const viewer::CookedPlacementQuery& q) noexcept {
    using S = viewer::CookedMatchStatus;
    switch (q.status) {
    case S::Missing: return RejectReason::NotCooked;
    case S::DisabledCondition: return RejectReason::CookedCondition;
    case S::BaseMismatch: return RejectReason::BosBaseMismatch;
    case S::TransformMismatch: return RejectReason::TransformMismatch;
    case S::AnimatedOrQuest: return RejectReason::CookedAnimatedOrQuest;
    case S::Matched:
        return CookedMaterialCleanOpaque(q) ? RejectReason::None : RejectReason::CookedMaterialUnsupported;
    }
    return RejectReason::NotCooked;
}

void RecordTier(TierStats& tier, const Owner& owner, std::uintptr_t shapeKey,
                bool isNormalPass, std::uint64_t tris, std::uint64_t drawNs) {
    const auto catIdx = static_cast<std::size_t>(owner.category);
    const auto zoneIdx = static_cast<std::size_t>(owner.zone);
    if (isNormalPass) {
        tier.normal.Add(tris, drawNs);
        tier.byCatNormal[catIdx].Add(tris, drawNs);
        tier.byZoneNormal[zoneIdx].Add(tris, drawNs);
        if (!owner.model.empty()) {
            tier.byModel[owner.model].Add(tris, drawNs);
        }
    } else {
        tier.depthPrepass.Add(tris, drawNs);
        tier.byCatDepth[catIdx].Add(tris, drawNs);
        tier.byZoneDepth[zoneIdx].Add(tris, drawNs);
    }
    tier.refs.insert(owner.form);
    tier.shapes.insert(shapeKey);
}

std::string FormatTopModels(const std::unordered_map<std::string, Bucket>& map, std::size_t limit = 12) {
    std::vector<std::pair<std::string, Bucket>> items(map.begin(), map.end());
    std::ranges::sort(items, [](const auto& a, const auto& b) {
        if (a.second.draws != b.second.draws) return a.second.draws > b.second.draws;
        return a.second.tris > b.second.tris;
    });
    if (items.size() > limit) items.resize(limit);
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i) out += "; ";
        out += std::format("{}({}d/{}t/{:.3f}ms)",
                           items[i].first, items[i].second.draws, items[i].second.tris,
                           static_cast<double>(items[i].second.ns) * 1e-6);
    }
    return out.empty() ? "-" : out;
}

std::string FormatTopRejected(const std::unordered_map<std::string, std::pair<RejectReason, Bucket>>& map,
                              std::size_t limit = 12) {
    std::vector<std::pair<std::string, std::pair<RejectReason, Bucket>>> items(map.begin(), map.end());
    std::ranges::sort(items, [](const auto& a, const auto& b) {
        if (a.second.second.draws != b.second.second.draws) return a.second.second.draws > b.second.second.draws;
        return a.second.second.tris > b.second.second.tris;
    });
    if (items.size() > limit) items.resize(limit);
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i) out += "; ";
        out += std::format("{}[{}]({}d/{}t)",
                           items[i].first, RejectName(items[i].second.first),
                           items[i].second.second.draws, items[i].second.second.tris);
    }
    return out.empty() ? "-" : out;
}

void LogTier(const char* name, std::uint64_t frame, const TierStats& t) {
    const auto combDraws = t.normal.draws + t.depthPrepass.draws;
    const auto combTris = t.normal.tris + t.depthPrepass.tris;
    const double combMs = static_cast<double>(t.normal.ns + t.depthPrepass.ns) * 1e-6;
    spdlog::info(
        "[WhitelistCensus] frame={} tier={} combDraws={} combTris={} combMs={:.3f} "
        "normal=({}d/{}t/{:.3f}ms) depth=({}d/{}t/{:.3f}ms) refs={} shapes={} "
        "catN(mtn={},rock={},arch={},dng={},oth={}) catD(mtn={},rock={},arch={},dng={},oth={}) "
        "zoneN(r0={},r1={},r2={},sky={},pers={}) zoneD(r0={},r1={},r2={},sky={},pers={})",
        frame, name, combDraws, combTris, combMs,
        t.normal.draws, t.normal.tris, static_cast<double>(t.normal.ns) * 1e-6,
        t.depthPrepass.draws, t.depthPrepass.tris, static_cast<double>(t.depthPrepass.ns) * 1e-6,
        t.refs.size(), t.shapes.size(),
        t.byCatNormal[1].draws, t.byCatNormal[2].draws, t.byCatNormal[3].draws,
        t.byCatNormal[4].draws, t.byCatNormal[0].draws,
        t.byCatDepth[1].draws, t.byCatDepth[2].draws, t.byCatDepth[3].draws,
        t.byCatDepth[4].draws, t.byCatDepth[0].draws,
        t.byZoneNormal[0].draws, t.byZoneNormal[1].draws, t.byZoneNormal[2].draws,
        t.byZoneNormal[3].draws, t.byZoneNormal[4].draws,
        t.byZoneDepth[0].draws, t.byZoneDepth[1].draws, t.byZoneDepth[2].draws,
        t.byZoneDepth[3].draws, t.byZoneDepth[4].draws);
}

} // namespace

void Begin(RE::TESWorldSpace& world, RE::GridCellArray& grid, std::uint64_t frame,
           const IRuntimeNaniteBackend* backend, bool paused) noexcept try {
    sampling = false;
    activeFrame.store(false, std::memory_order_relaxed);
    offThreadDraws.store(0, std::memory_order_relaxed);
    if (!grid.cells || grid.length == 0u) {
        spdlog::warn("[WhitelistCensus] frame={} skipped: grid empty (cells={} length={})",
                     frame, fmt::ptr(grid.cells), grid.length);
        return;
    }
    auto* center = grid.GetCell(grid.length / 2u, grid.length / 2u);
    if (!center) {
        spdlog::warn("[WhitelistCensus] frame={} skipped: null center cell (length={})", frame, grid.length);
        return;
    }

    sample = std::make_unique<Sample>();
    auto& s = *sample;
    s.frame = frame;
    s.world = world.GetFormID();
    s.datasetReady = backend && backend->IsDatasetReady();
    s.paused = paused;
    {
        RE::BSSpinLockGuard lock(center->GetRuntimeData().spinLock);
        auto* pos = center->GetCoordinates();
        if (!pos) {
            sample.reset();
            spdlog::warn("[WhitelistCensus] frame={} skipped: center cell has no coordinates", frame);
            return;
        }
        s.centerX = pos->cellX;
        s.centerY = pos->cellY;
    }

    struct PendingRef {
        RE::NiPointer<RE::TESObjectREFR> ref;
        Zone zone{};
    };
    std::vector<PendingRef> pending;
    pending.reserve(4096u);

    const int halfGrid = static_cast<int>(grid.length / 2u);
    for (unsigned gx = 0; gx < grid.length; ++gx) {
        for (unsigned gy = 0; gy < grid.length; ++gy) {
            auto* cell = grid.GetCell(gx, gy);
            if (!cell) continue;
            auto& d = cell->GetRuntimeData();
            RE::BSSpinLockGuard lock(d.spinLock);
            auto* pos = cell->GetCoordinates();
            if (!pos || d.worldSpace != &world || !cell->IsAttached() || !d.loadedData ||
                !d.loadedData->refsFullyLoaded)
                continue;
            const int radius = std::max(std::abs(pos->cellX - s.centerX), std::abs(pos->cellY - s.centerY));
            if (radius > halfGrid) continue;
            const Zone zone = radius == 0 ? Zone::Ring0 : (radius == 1 ? Zone::Ring1 : Zone::Ring2);
            for (const auto& ref : d.references) {
                if (ref) pending.push_back({ref, zone});
            }
            ++s.cells;
        }
    }

    std::vector<RE::NiPointer<RE::TESObjectREFR>> skyRefs;
    if (auto* skyCell = world.skyCell) {
        auto& d = skyCell->GetRuntimeData();
        RE::BSSpinLockGuard lock(d.spinLock);
        skyRefs.assign(d.references.begin(), d.references.end());
    }

    std::vector<RE::NiPointer<RE::TESObjectREFR>> persRefs;
    if (auto* persCell = world.persistentCell) {
        auto& d = persCell->GetRuntimeData();
        RE::BSSpinLockGuard lock(d.spinLock);
        if (d.worldSpace == &world) {
            persRefs.assign(d.references.begin(), d.references.end());
        }
    }

    // All cell spinlocks released: inspect references, 3D, and backend safely without lock-order inversion.
    for (const auto& p : pending) {
        if (p.ref) {
            s.owners.try_emplace(Key(p.ref.get()), ReadOwner(*p.ref, p.zone, backend));
        }
    }
    for (const auto& ref : skyRefs) {
        if (!ref) continue;
        if (s.owners.try_emplace(Key(ref.get()), ReadOwner(*ref, Zone::SkyCell, backend)).second) {
            ++s.skyRefs;
        }
    }
    if (!persRefs.empty()) {
        const float centerWorldX = (static_cast<float>(s.centerX) + 0.5f) * 4096.0f;
        const float centerWorldY = (static_cast<float>(s.centerY) + 0.5f) * 4096.0f;
        const float maxDist = (static_cast<float>(halfGrid) + 1.5f) * 4096.0f;
        for (const auto& ref : persRefs) {
            if (!ref) continue;
            const auto pos = ref->GetPosition();
            if (std::abs(pos.x - centerWorldX) > maxDist || std::abs(pos.y - centerWorldY) > maxDist) continue;
            if (s.owners.try_emplace(Key(ref.get()), ReadOwner(*ref, Zone::Persistent, backend)).second) {
                ++s.persistentRefs;
            }
        }
    }

    sampling = true;
    activeFrame.store(true, std::memory_order_release);
} catch (const std::exception& e) {
    sampling = false;
    activeFrame.store(false, std::memory_order_relaxed);
    sample.reset();
    spdlog::warn("[WhitelistCensus] frame={} Begin exception: {}", frame, e.what());
} catch (...) {
    sampling = false;
    activeFrame.store(false, std::memory_order_relaxed);
    sample.reset();
    spdlog::warn("[WhitelistCensus] frame={} Begin unknown exception", frame);
}

void Observe(RE::BSRenderPass& pass, std::uint32_t /*technique*/, bool alphaTest,
             std::uint32_t renderMode, std::uint64_t drawNs) noexcept try {
    if (!sampling || !sample || !pass.geometry) return;
    auto& s = *sample;

    std::uint64_t tris = 0;
    if (auto* shape = pass.geometry->AsTriShape()) {
        tris = shape->GetTrishapeRuntimeData().triangleCount;
    }

    using Mode = RE::BSShaderAccumulator::RENDER_MODE;
    const auto mode = static_cast<Mode>(renderMode);
    const bool isNormal = mode == Mode::kNormal;
    const bool isDepthPrepass = !isNormal && renderMode <= static_cast<std::uint32_t>(Mode::kShadowMask);
    const bool isShadowMap = mode == Mode::kShadowMapPlain || mode == Mode::kShadowMapClamped ||
                             mode == Mode::kShadowMapCube || mode == Mode::kShadowMapPb;

    if (isNormal) {
        s.modeNormal.Add(tris, drawNs);
        const auto sh = pass.shader ? pass.shader->shaderType.get() : RE::BSShader::Type::None;
        switch (sh) {
        case RE::BSShader::Type::Lighting: s.shLighting.Add(tris, drawNs); break;
        case RE::BSShader::Type::Grass: s.shGrass.Add(tris, drawNs); break;
        case RE::BSShader::Type::DistantTree: s.shDistantTree.Add(tris, drawNs); break;
        case RE::BSShader::Type::Water: s.shWater.Add(tris, drawNs); break;
        case RE::BSShader::Type::Sky: s.shSky.Add(tris, drawNs); break;
        case RE::BSShader::Type::Effect: s.shEffect.Add(tris, drawNs); break;
        case RE::BSShader::Type::Particle: s.shParticle.Add(tris, drawNs); break;
        default: s.shOther.Add(tris, drawNs); break;
        }
    } else if (isDepthPrepass) {
        s.modeDepthPrepass.Add(tris, drawNs);
    } else if (isShadowMap) {
        s.modeShadowMap.Add(tris, drawNs);
        return;
    } else {
        s.modeOther.Add(tris, drawNs);
        return;
    }

    const auto it = s.owners.find(Key(pass.geometry->GetUserData()));
    if (it == s.owners.end()) return;
    const auto& owner = it->second;

    if (isNormal) {
        s.matchedNormal.Add(tris, drawNs);
        s.byKindNormal[static_cast<std::size_t>(owner.kind)].Add(tris, drawNs);
    } else {
        s.matchedDepth.Add(tris, drawNs);
        s.byKindDepth[static_cast<std::size_t>(owner.kind)].Add(tris, drawNs);
    }

    if (owner.kind != Kind::Static && owner.kind != Kind::StaticCollection) return;

    const auto catIdx = static_cast<std::size_t>(owner.category);
    if (isNormal) s.rawStatByCatNormal[catIdx].Add(tris, drawNs);
    else s.rawStatByCatDepth[catIdx].Add(tris, drawNs);

    const bool primary = IsPrimaryTarget(owner.category);
    const auto shapeKey = Key(pass.geometry);

    const auto recordReject = [&](RejectReason reason) {
        if (!primary || !isNormal) return;
        s.rejectNormal[static_cast<std::size_t>(reason)].Add(tris, drawNs);
        if (!owner.model.empty()) {
            auto& entry = s.rejectedModels[owner.model];
            if (entry.second.draws == 0) entry.first = reason;
            entry.second.Add(tris, drawNs);
        }
    };

    if (owner.excluded) {
        recordReject(RejectReason::DynamicOrDisabled);
        return;
    }
    if (owner.parent) {
        recordReject(RejectReason::EnableParent);
        return;
    }

    const auto chk = InspectShape(pass, owner.root, alphaTest, isNormal);
    if (chk.skinned) {
        recordReject(RejectReason::Skinned);
        return;
    }
    if (!chk.rigid) {
        recordReject(RejectReason::NonRigidOrMoving);
        return;
    }
    if (chk.alphaBlend) {
        recordReject(RejectReason::AlphaBlend);
        return;
    }
    if (chk.alphaTest) {
        recordReject(RejectReason::AlphaTest);
        return;
    }
    if (chk.decal) {
        recordReject(RejectReason::Decal);
        return;
    }
    if (chk.twoSided) {
        recordReject(RejectReason::TwoSided);
        return;
    }
    if (chk.nonLightingOrLod) {
        recordReject(RejectReason::NonLightingOrLod);
        return;
    }
    if (owner.altTex) {
        recordReject(RejectReason::AltTexture);
        return;
    }
    if (chk.vertexAlpha) {
        recordReject(RejectReason::VertexAlpha);
        return;
    }

    const RejectReason cookedReject = ClassifyCookedFailure(owner.cooked);

    // Check parallax / TruePBR / snow / env separately so we can measure BOTH the strict funnel AND
    // how much additional headroom each shader feature represents on LoreRim/CS.
    if (cookedReject == RejectReason::None) {
        const bool cleanBase = !chk.parallax && !chk.truePbr;
        if (primary) {
            if (cleanBase && !chk.projectedSnow && !chk.envOrEmit) {
                RecordTier(s.strictClean, owner, shapeKey, isNormal, tris, drawNs);
            }
            if (cleanBase) {
                RecordTier(s.strictPlusSnowEnv, owner, shapeKey, isNormal, tris, drawNs);
            }
            if (!chk.truePbr) {
                RecordTier(s.strictPlusParallax, owner, shapeKey, isNormal, tris, drawNs);
            }
            if (!chk.parallax) {
                RecordTier(s.strictPlusPbr, owner, shapeKey, isNormal, tris, drawNs);
            }
        }
        if (cleanBase) {
            RecordTier(s.strictAllStatics, owner, shapeKey, isNormal, tris, drawNs);
        }
    }

    // Strict funnel primary rejection reason (ordered by strict M1 whitelist rules).
    if (chk.parallax) {
        recordReject(RejectReason::Parallax);
        return;
    }
    if (chk.truePbr) {
        recordReject(RejectReason::TruePbr);
        return;
    }
    if (chk.projectedSnow) {
        recordReject(RejectReason::ProjectedSnow);
        return;
    }
    if (chk.envOrEmit) {
        recordReject(RejectReason::EnvOrEmit);
        return;
    }
    if (cookedReject != RejectReason::None) {
        recordReject(cookedReject);
        return;
    }
} catch (...) {}

void End() noexcept {
    if (!sampling || !sample) {
        sampling = false;
        activeFrame.store(false, std::memory_order_relaxed);
        sample.reset();
        return;
    }
    sampling = false;
    activeFrame.store(false, std::memory_order_relaxed);
    const auto offThread = offThreadDraws.exchange(0, std::memory_order_relaxed);
    const auto& s = *sample;
    try {
        const double totalCpuMs =
            static_cast<double>(s.modeNormal.ns + s.modeDepthPrepass.ns + s.modeShadowMap.ns + s.modeOther.ns) * 1e-6;
        spdlog::info(
            "[WhitelistCensus] frame={} world={:08X} center=({},{}) cells={} skyRefs={} persRefs={} datasetReady={} "
            "paused={} offThread={} totalCpuMs={:.3f} normal=({}d/{}t/{:.3f}ms) depth=({}d/{}t/{:.3f}ms) "
            "shadow=({}d/{}t/{:.3f}ms) other=({}d/{}t/{:.3f}ms)",
            s.frame, s.world, s.centerX, s.centerY, s.cells, s.skyRefs, s.persistentRefs, s.datasetReady, s.paused,
            offThread, totalCpuMs,
            s.modeNormal.draws, s.modeNormal.tris, static_cast<double>(s.modeNormal.ns) * 1e-6,
            s.modeDepthPrepass.draws, s.modeDepthPrepass.tris, static_cast<double>(s.modeDepthPrepass.ns) * 1e-6,
            s.modeShadowMap.draws, s.modeShadowMap.tris, static_cast<double>(s.modeShadowMap.ns) * 1e-6,
            s.modeOther.draws, s.modeOther.tris, static_cast<double>(s.modeOther.ns) * 1e-6);

        spdlog::info(
            "[WhitelistCensus] frame={} shadersNormal light=({}d/{}t/{:.3f}ms) grass=({}d/{}t/{:.3f}ms) "
            "dtree=({}d/{}t/{:.3f}ms) water=({}d/{}t/{:.3f}ms) sky=({}d/{}t/{:.3f}ms) "
            "fx=({}d/{}t/{:.3f}ms) part=({}d/{}t/{:.3f}ms) oth=({}d/{}t/{:.3f}ms)",
            s.frame,
            s.shLighting.draws, s.shLighting.tris, static_cast<double>(s.shLighting.ns) * 1e-6,
            s.shGrass.draws, s.shGrass.tris, static_cast<double>(s.shGrass.ns) * 1e-6,
            s.shDistantTree.draws, s.shDistantTree.tris, static_cast<double>(s.shDistantTree.ns) * 1e-6,
            s.shWater.draws, s.shWater.tris, static_cast<double>(s.shWater.ns) * 1e-6,
            s.shSky.draws, s.shSky.tris, static_cast<double>(s.shSky.ns) * 1e-6,
            s.shEffect.draws, s.shEffect.tris, static_cast<double>(s.shEffect.ns) * 1e-6,
            s.shParticle.draws, s.shParticle.tris, static_cast<double>(s.shParticle.ns) * 1e-6,
            s.shOther.draws, s.shOther.tris, static_cast<double>(s.shOther.ns) * 1e-6);

        spdlog::info(
            "[WhitelistCensus] frame={} matched normal=({}d/{}t/{:.3f}ms) depth=({}d/{}t/{:.3f}ms) "
            "kindN(stat={},scol={},tree={},mstt={},actor={},oth={}) "
            "rawCatN(mtn={}d/{}t, rock={}d/{}t, arch={}d/{}t, dng={}d/{}t, oth={}d/{}t) "
            "rawCatD(mtn={}d, rock={}d, arch={}d, dng={}d, oth={}d)",
            s.frame,
            s.matchedNormal.draws, s.matchedNormal.tris, static_cast<double>(s.matchedNormal.ns) * 1e-6,
            s.matchedDepth.draws, s.matchedDepth.tris, static_cast<double>(s.matchedDepth.ns) * 1e-6,
            s.byKindNormal[static_cast<std::size_t>(Kind::Static)].draws,
            s.byKindNormal[static_cast<std::size_t>(Kind::StaticCollection)].draws,
            s.byKindNormal[static_cast<std::size_t>(Kind::Tree)].draws,
            s.byKindNormal[static_cast<std::size_t>(Kind::MovableStatic)].draws,
            s.byKindNormal[static_cast<std::size_t>(Kind::Actor)].draws,
            s.byKindNormal[static_cast<std::size_t>(Kind::Other)].draws,
            s.rawStatByCatNormal[1].draws, s.rawStatByCatNormal[1].tris,
            s.rawStatByCatNormal[2].draws, s.rawStatByCatNormal[2].tris,
            s.rawStatByCatNormal[3].draws, s.rawStatByCatNormal[3].tris,
            s.rawStatByCatNormal[4].draws, s.rawStatByCatNormal[4].tris,
            s.rawStatByCatNormal[0].draws, s.rawStatByCatNormal[0].tris,
            s.rawStatByCatDepth[1].draws, s.rawStatByCatDepth[2].draws,
            s.rawStatByCatDepth[3].draws, s.rawStatByCatDepth[4].draws, s.rawStatByCatDepth[0].draws);

        std::string funnel;
        for (std::size_t i = 1; i < static_cast<std::size_t>(RejectReason::Count); ++i) {
            const auto& b = s.rejectNormal[i];
            if (b.draws == 0) continue;
            if (!funnel.empty()) funnel += ' ';
            funnel += std::format("{}={}d/{}t", RejectName(static_cast<RejectReason>(i)), b.draws, b.tris);
        }
        spdlog::info("[WhitelistCensus] frame={} rejectFunnelPrimaryNormal {}", s.frame,
                     funnel.empty() ? "none" : funnel);

        LogTier("StrictClean", s.frame, s.strictClean);
        LogTier("StrictPlusSnowEnv", s.frame, s.strictPlusSnowEnv);
        LogTier("StrictPlusParallax", s.frame, s.strictPlusParallax);
        LogTier("StrictPlusPbr", s.frame, s.strictPlusPbr);
        LogTier("StrictAllStatics", s.frame, s.strictAllStatics);

        spdlog::info("[WhitelistCensus] frame={} topStrictClean {}", s.frame, FormatTopModels(s.strictClean.byModel));
        spdlog::info("[WhitelistCensus] frame={} topStrictPlusSnowEnv {}", s.frame,
                     FormatTopModels(s.strictPlusSnowEnv.byModel));
        spdlog::info("[WhitelistCensus] frame={} topRejectedPrimary {}", s.frame,
                     FormatTopRejected(s.rejectedModels));
        if (auto logger = spdlog::default_logger()) logger->flush();
    } catch (const std::exception& e) {
        spdlog::warn("[WhitelistCensus] frame={} End exception: {}", s.frame, e.what());
    } catch (...) {
        spdlog::warn("[WhitelistCensus] frame={} End unknown exception", s.frame);
    }
    sample.reset();
}

} // namespace snan::skse::whitelist_census
