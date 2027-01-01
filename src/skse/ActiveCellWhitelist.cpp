#include "PCH.h"
#include "ActiveCellWhitelist.h"
#include "RuntimeBackend.h"
#include "SessionDiagnostics.h"
#include "core/SnanFormat.h"
#include "viewer/SceneBuilder.h"
#include <RE/B/bhkNiCollisionObject.h>
#include <RE/B/bhkRigidBody.h>
#include <RE/H/hkpRigidBody.h>
#include <RE/T/TESObjectSTAT.h>
#include <algorithm>
#include <cmath>

namespace snan::skse::whitelist {
namespace {

constexpr std::uint32_t kBaseDisallowedCookedMaterialFlags =
    kMaterialFlagAlphaTest | kMaterialFlagFoliage | viewer::kMissingDiffuse;

bool IsExcludedRef(RE::TESObjectREFR& ref) {
    return !ref.Is(RE::FormType::Reference) || ref.IsActor() || ref.IsDynamicForm() ||
           ref.IsDisabled() || ref.IsDeleted() || ref.IsDestroyed() || ref.IsMarkedForDeletion() ||
           ref.extraList.HasType(RE::ExtraDataType::kEnableStateParent) ||
           ref.extraList.HasType(RE::ExtraDataType::kRefrPath) ||
           ref.extraList.HasType(RE::ExtraDataType::kAnimGraphManager) ||
           ref.extraList.HasType(RE::ExtraDataType::kAttachRef);
}

bool StillFadingIn(RE::NiAVObject& model) {
    auto* fade = model.AsFadeNode();
    return fade && fade->GetRuntimeData().currentFade < 0.99f;
}

bool NodeHasDynamicBehavior(RE::NiAVObject& node) {
    if (node.GetControllers() != nullptr || node.AsSwitchNode() != nullptr) {
        return true;
    }
    if (node.collisionObject) {
        auto* collision = node.collisionObject->AsBhkNiCollisionObject();
        auto* body = collision && collision->body ? collision->body->AsBhkRigidBody() : nullptr;
        auto* rigid = body ? body->GetRigidBody() : nullptr;
        if (rigid) {
            const auto mt = rigid->motion.type.get();
            if (mt != RE::hkpMotion::MotionType::kFixed && mt != RE::hkpMotion::MotionType::kInvalid) {
                return true;
            }
        }
    }
    return false;
}

ShapeEligibilityFlags InspectTriShape(RE::BSGeometry& geom, bool rigidAncestry) {
    using Flag = RE::BSShaderProperty::EShaderPropertyFlag;
    using Feature = RE::BSShaderMaterial::Feature;
    ShapeEligibilityFlags out{};

    const auto& data = geom.GetGeometryRuntimeData();
    const auto* lightingProp = netimmerse_cast<RE::BSLightingShaderProperty*>(data.shaderProperty.get());
    const auto* prop = static_cast<const RE::BSShaderProperty*>(lightingProp);

    const bool triShape = !geom.AsDynamicTriShape() &&
                          geom.GetType().get() == RE::BSGeometry::Type::kTriShape;
    const bool animatedProp = (prop && prop->GetControllers() != nullptr) ||
                              (data.alphaProperty && data.alphaProperty->GetControllers() != nullptr);
    out.rigid = rigidAncestry && triShape && !animatedProp;

    out.skinned = data.skinInstance || (prop && prop->flags.any(Flag::kSkinned));
    out.alphaBlend = data.alphaProperty && data.alphaProperty->GetAlphaBlending();
    out.alphaTest = data.alphaProperty && data.alphaProperty->GetAlphaTesting();
    out.decal = prop && prop->flags.any(Flag::kDecal, Flag::kDynamicDecal);
    out.twoSided = prop && prop->flags.any(Flag::kTwoSided);

    const bool badShaderFlags = !lightingProp || !prop->material ||
        prop->material->GetType() == RE::BSShaderMaterial::Type::kWater ||
        prop->flags.any(Flag::kTreeAnim, Flag::kBillboard, Flag::kRefraction, Flag::kTempRefraction,
                        Flag::kRefractionFalloff, Flag::kLODObjects, Flag::kHDLODObjects, Flag::kLODLandscape,
                        Flag::kMultiTextureLandscape);
    out.nonLightingOrLod = badShaderFlags;

    const auto feature = (prop && prop->material) ? prop->material->GetFeature() : Feature::kNone;
    out.parallax = feature == Feature::kParallax || feature == Feature::kParallaxOcc ||
                   feature == Feature::kMultilayerParallax ||
                   (prop && prop->flags.any(Flag::kParallax, Flag::kParallaxOcclusion, Flag::kMultiLayerParallax));
    // SLSF2_UNUSED01 (kMenuScreen) is repurposed by Community Shaders True PBR.
    out.truePbr = prop && prop->flags.any(Flag::kMenuScreen);
    out.vertexAlpha = prop && prop->flags.any(Flag::kVertexAlpha);
    out.projectedSnow = prop && prop->flags.any(Flag::kProjectedUV, Flag::kSnow, Flag::kMultiIndexSnow);
    out.envMap = feature == Feature::kEnvironmentMap || (prop && prop->flags.any(Flag::kEnvMap));

    const bool activeOwnEmit = prop && prop->flags.any(Flag::kOwnEmit) && lightingProp &&
                               lightingProp->emissiveMult > 0.001f && lightingProp->emissiveColor &&
                               (lightingProp->emissiveColor->red > 0.001f ||
                                lightingProp->emissiveColor->green > 0.001f ||
                                lightingProp->emissiveColor->blue > 0.001f);
    out.glowOrActiveEmit = (prop && prop->flags.any(Flag::kGlowMap)) || activeOwnEmit;
    return out;
}

// Strict whole-reference tree walk: returns false if ANY child node or shape is culled or fails eligibility.
bool CollectRigidOpaqueShapes(RE::NiAVObject& obj, bool allowEnvMap, bool allowTwoSided,
                              std::vector<RE::BSGeometry*>& outShapes, unsigned depth = 0u) {
    if (depth >= 64u) return false;
    if (obj.GetAppCulled()) return false;
    if (NodeHasDynamicBehavior(obj)) return false;

    if (auto* geom = obj.AsGeometry()) {
        const auto flags = InspectTriShape(*geom, true);
        if (!ShapeEligible(flags, allowEnvMap, allowTwoSided)) return false;
        outShapes.push_back(geom);
        return true;
    }

    if (auto* node = obj.AsNode()) {
        for (const auto& child : node->GetChildren()) {
            if (child && !CollectRigidOpaqueShapes(*child, allowEnvMap, allowTwoSided, outShapes, depth + 1u)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

CollectedWhitelist Build(RE::TESWorldSpace& world, RE::GridCellArray& grid,
                         const IRuntimeNaniteBackend& backend, const Options& opts,
                         int largeRefMaxRadius, std::span<const std::uint32_t> excludedFormIds,
                         PinShapeFn pinShape, void* pinUser) noexcept try {
    CollectedWhitelist out{};
    if (!grid.cells || grid.length == 0u || !backend.IsDatasetReady()) return out;

    auto* center = grid.GetCell(grid.length / 2u, grid.length / 2u);
    if (!center) return out;
    int centerX = 0, centerY = 0;
    {
        const diagnostics::LockScope breadcrumb("wl-cell");
        RE::BSSpinLockGuard lock(center->GetRuntimeData().spinLock);
        auto* pos = center->GetCoordinates();
        if (!pos) return out;
        centerX = pos->cellX;
        centerY = pos->cellY;
    }

    struct CandidateRef {
        RE::NiPointer<RE::TESObjectREFR> ref;
        std::uint8_t zone{}; // 0=r0, 1=r1, 2=r2, 3=sky
    };
    std::vector<CandidateRef> candidates;
    candidates.reserve(8192u);

    const int halfGrid = static_cast<int>(grid.length / 2u);
    for (unsigned gx = 0; gx < grid.length; ++gx) {
        for (unsigned gy = 0; gy < grid.length; ++gy) {
            auto* cell = grid.GetCell(gx, gy);
            if (!cell) continue;
            auto& d = cell->GetRuntimeData();
            const diagnostics::LockScope breadcrumb("wl-cell");
            RE::BSSpinLockGuard lock(d.spinLock);
            auto* pos = cell->GetCoordinates();
            if (!pos || d.worldSpace != &world || !cell->IsAttached() || !d.loadedData ||
                !d.loadedData->refsFullyLoaded) {
                continue;
            }
            const int radius = std::max(std::abs(pos->cellX - centerX), std::abs(pos->cellY - centerY));
            if (radius > halfGrid || radius < static_cast<int>(opts.minRing)) continue;
            const std::uint8_t zone = radius == 0 ? 0u : (radius == 1 ? 1u : 2u);
            for (const auto& ref : d.references) {
                if (ref) candidates.push_back({ref, zone});
            }
        }
    }

    if (auto* skyCell = world.skyCell) {
        auto& d = skyCell->GetRuntimeData();
        std::vector<RE::NiPointer<RE::TESObjectREFR>> skyRefs;
        skyRefs.reserve(8192u);
        {
            const diagnostics::LockScope breadcrumb("wl-cell");
            RE::BSSpinLockGuard lock(d.spinLock);
            skyRefs.assign(d.references.begin(), d.references.end());
        }
        const int maxSkyR = std::max(largeRefMaxRadius, halfGrid);
        for (auto& ref : skyRefs) {
            if (!ref) continue;
            const auto pos = ref->GetPosition();
            if (!(std::abs(pos.x) < 32768.0f * 4096.0f && std::abs(pos.y) < 32768.0f * 4096.0f)) continue;
            const int cx = static_cast<int>(std::floor(pos.x / 4096.0f));
            const int cy = static_cast<int>(std::floor(pos.y / 4096.0f));
            const int radius = std::max(std::abs(cx - centerX), std::abs(cy - centerY));
            if (radius < static_cast<int>(opts.minRing) || radius > maxSkyR) continue;
            candidates.push_back({std::move(ref), 3u});
        }
    }

    std::vector<RE::BSGeometry*> refShapes;
    refShapes.reserve(16u);
    std::unordered_set<std::uint32_t> seenForms;
    seenForms.reserve(candidates.size());

    for (const auto& cand : candidates) {
        auto& ref = *cand.ref;
        ++out.stats.refsScanned;
        if (IsExcludedRef(ref)) continue;

        const std::uint32_t formId = ref.GetFormID();
        if (!formId || !seenForms.insert(formId).second) continue;
        if (!excludedFormIds.empty() &&
            std::binary_search(excludedFormIds.begin(), excludedFormIds.end(), formId)) {
            continue;
        }

        auto* base = ref.GetBaseObject();
        if (!base || !base->Is(RE::FormType::Static)) continue;
        auto* stat = base->As<RE::TESObjectSTAT>();
        if (!stat || stat->numAlternateTextures != 0) continue;

        const char* rawModel = stat->GetModel();
        if (!rawModel || !*rawModel) continue;
        const std::string_view modelView(rawModel);
        if (!ModelEligibleForScope(modelView, opts.scope)) continue;
        const auto cat = whitelist_census::ClassifyStaticCategory(modelView);

        RE::NiPointer<RE::NiAVObject> root(ref.Get3D());
        if (!root || root->GetAppCulled() || !root->parent || StillFadingIn(*root)) continue;

        const bool allowTwoSidedRef = opts.allowTwoSided && CategoryAllowsTwoSided(cat);
        const std::uint32_t disallowedCooked =
            kBaseDisallowedCookedMaterialFlags | (allowTwoSidedRef ? 0u : kMaterialFlagDoubleSided);

        const auto pos = ref.GetPosition();
        const auto rot = ref.GetAngle();
        const auto cooked = backend.QueryCookedPlacement(
            formId, stat->GetFormID(), {pos.x, pos.y, pos.z}, {rot.x, rot.y, rot.z}, ref.GetScale());
        if (!CookedPlacementEligible(cooked, disallowedCooked)) {
            ++out.stats.refsRejectedCooked;
            continue;
        }

        // Require EVERY cooked submesh of the reference to be double-sided (materialFlagsAnd) before
        // admitting live two-sided shapes, so mixed single/double-sided meshes fail closed cleanly.
        const bool cookedAllowsTwoSided =
            allowTwoSidedRef && ((cooked.materialFlagsAnd & kMaterialFlagDoubleSided) != 0u);
        refShapes.clear();
        if (!CollectRigidOpaqueShapes(*root, opts.allowEnvMap, cookedAllowsTwoSided, refShapes) || refShapes.empty()) {
            ++out.stats.refsRejectedShape;
            continue;
        }

        // Atomically admit all shapes of this reference together with its FormID.
        std::uint32_t addedShapes = 0u;
        for (RE::BSGeometry* geom : refShapes) {
            if (out.shapes.insert(geom).second) {
                if (pinShape) pinShape(pinUser, geom);
                ++addedShapes;
            }
        }
        if (addedShapes == 0u) continue;

        out.formIds.push_back(formId);
        ++out.stats.refsAdmitted;
        if (cand.zone == 3u) ++out.stats.skyRefsAdmitted;
        out.stats.shapesAdmitted += addedShapes;
        ++out.stats.refsByCat[static_cast<std::size_t>(cat)];
        ++out.stats.refsByZone[cand.zone];
    }

    std::sort(out.formIds.begin(), out.formIds.end());
    return out;
} catch (const std::exception& e) {
    spdlog::warn("[Whitelist] Build exception: {}", e.what());
    return {};
} catch (...) {
    spdlog::warn("[Whitelist] Build unknown exception");
    return {};
}

} // namespace snan::skse::whitelist
