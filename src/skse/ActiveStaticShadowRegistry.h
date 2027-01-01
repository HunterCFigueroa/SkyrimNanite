#pragma once
#include "core/ShadowBatchFormat.h"
#include <DirectXPackedVector.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

struct ID3D11Device;
struct ID3D11DeviceContext;
namespace RE {
class TESObjectCELL;
class TESWorldSpace;
class BSGeometry;
} // namespace RE

namespace snan::skse {
namespace shadow {

enum class Base { Other, Static, Collection, Tree };
struct ReferenceEligibility {
    Base base{};
    bool reference{}, actor{}, dynamic{}, disabled{}, deleted{}, destroyed{}, pendingDelete{}, unsafeExtra{};
    bool Allows(bool trees) const {
        return reference && !actor && !dynamic && !disabled && !deleted && !destroyed && !pendingDelete &&
               !unsafeExtra && (base == Base::Static || base == Base::Collection || (trees && base == Base::Tree));
    }
};
enum class Collision { None, Fixed, UnverifiedOrMoving };
inline bool AllowsBranch(bool culled, bool controlled, bool switchNode, Collision collision) {
    return !culled && !controlled && !switchNode && collision != Collision::UnverifiedOrMoving;
}
struct ShapeEligibility {
    bool staticTriangles{}, lighting{}, castsShadow{}, unsupportedFlags{}, blend{}, test{};
    bool Allows(bool alphaTest) const {
        return staticTriangles && lighting && castsShadow && !unsupportedFlags && (!blend || test) &&
               (!test || alphaTest);
    }
};
struct Transform {
    std::array<float, 3> translate{};
    std::array<float, 9> rotate{};
    float scale{1};
};
inline bool Matches(const Transform& a, const Transform& b) {
    auto close = [](float x, float y) { return std::abs(x - y) <= 1e-3f; };
    return close(a.scale, b.scale) && std::equal(a.translate.begin(), a.translate.end(), b.translate.begin(), close) &&
           std::equal(a.rotate.begin(), a.rotate.end(), b.rotate.begin(), close);
}
struct Registration {
    Transform baked;
    std::uint32_t instanceIndex{};
    bool evicted{};
    bool TrySuppress(bool live, const Transform& current, std::uint32_t& evictedIndex) {
        evictedIndex = UINT32_MAX;
        if (evicted)
            return false;
        if (live && Matches(baked, current))
            return true;
        evicted = true;
        evictedIndex = instanceIndex;
        return false;
    }
};

// NiPlane uses dot(normal, point) - constant for signed distance on its positive side.
// Normalize all four coefficients so a world-space sphere radius can be compared directly.
inline bool WorldPlane(float x, float y, float z, float constant, DirectX::XMFLOAT4& plane) {
    const float len = std::hypot(x, y, z);
    if (!(len > 0.f) || !std::isfinite(len) || !std::isfinite(constant))
        return false;
    plane = {x / len, y / len, z / len, -constant / len};
    return std::isfinite(plane.w);
}

inline float ReadHalf(const std::byte* src) {
    std::uint16_t bits;
    std::memcpy(&bits, src, sizeof(bits));
    return DirectX::PackedVector::XMConvertHalfToFloat(bits);
}
inline bool DecodeVertex(std::span<const std::byte> src, unsigned pos, bool full, bool hasUV, unsigned uv,
                         ShadowVertex& out) {
    const unsigned bytes = full ? 12u : 8u;
    if (pos > src.size() || bytes > src.size() - pos || (hasUV && (uv > src.size() || 4 > src.size() - uv)))
        return false;
    const auto* p = src.data() + pos;
    if (full) {
        std::array<float, 3> xyz;
        std::memcpy(xyz.data(), p, sizeof(xyz));
        out = {xyz[0], xyz[1], xyz[2]};
    } else
        out = {ReadHalf(p), ReadHalf(p + 2), ReadHalf(p + 4)};
    if (hasUV) {
        out.u = ReadHalf(src.data() + uv);
        out.v = ReadHalf(src.data() + uv + 2);
    }
    return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z) && std::isfinite(out.u) &&
           std::isfinite(out.v);
}
inline ShadowInstanceData MakeInstance(const Transform& t, const std::array<float, 4>& sphere) {
    ShadowInstanceData instance;
    auto row = [&](unsigned i, std::array<float, 4>& r) {
        for (unsigned j = 0; j < 3; ++j)
            r[j] = t.rotate[3 * i + j] * t.scale;
        r[3] = t.translate[i];
        instance.worldSphere[i] = r[0] * sphere[0] + r[1] * sphere[1] + r[2] * sphere[2] + r[3];
    };
    row(0, instance.worldRow0);
    row(1, instance.worldRow1);
    row(2, instance.worldRow2);
    instance.worldSphere[3] = std::abs(t.scale) * sphere[3];
    return instance;
}

inline bool KeepExteriorWarm(bool hadExterior, bool hasWorld, bool interior, bool mainMenu, bool loading,
                             unsigned& nullFrames) {
    if (!hadExterior || hasWorld || interior || mainMenu || loading) {
        nullFrames = 0;
        return hadExterior && !hasWorld && !interior && !mainMenu && loading;
    }
    nullFrames = std::min(nullFrames + 1, 120u);
    return nullFrames < 120;
}

// Coalesces bursts of TESCellAttachDetachEvent / TESCellFullyLoadedEvent during exterior traversal
// (e.g. 7 consecutive cell-load events over 1.5-2 s -> 1 rebuild) using a real monotonic time window
// so behavior stays identical at 30 FPS, 60 FPS, and 144+ FPS, while still flushing immediately on
// worldspace/interior changes, initial enable, or config changes, and bounding max deferral during
// continuous high-speed movement.
struct ShadowRebuildDebounce {
    static constexpr std::uint64_t kDefaultQuietMs = 300u;
    static constexpr std::uint64_t kDefaultMaxWaitMs = 1500u;

    bool dirty{true};
    bool immediate{true};
    bool hasTimestamps{false};
    std::uint64_t firstEventMs{0u};
    std::uint64_t lastEventMs{0u};
    std::uint32_t coalescedEvents{0u};

    static std::uint64_t SteadyNowMs() noexcept {
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        return ms > 0 ? static_cast<std::uint64_t>(ms) : 0u;
    }

    void MarkCellEvent(std::uint64_t nowMs) noexcept {
        if (dirty && !immediate)
            ++coalescedEvents;
        if (!dirty || !hasTimestamps || nowMs < firstEventMs)
            firstEventMs = nowMs;
        lastEventMs = nowMs;
        hasTimestamps = true;
        dirty = true;
    }
    void MarkImmediate() noexcept {
        dirty = true;
        immediate = true;
        hasTimestamps = false;
        firstEventMs = 0u;
        lastEventMs = 0u;
    }
    void Reset(bool startDirty = false) noexcept {
        dirty = startDirty;
        immediate = startDirty;
        hasTimestamps = false;
        firstEventMs = 0u;
        lastEventMs = 0u;
        coalescedEvents = 0u;
    }
    bool IsPending() const noexcept { return dirty; }
    bool IsImmediatePending() const noexcept { return dirty && immediate; }

    bool ConsumeReady(std::uint64_t nowMs, std::uint64_t requiredQuietMs = kDefaultQuietMs,
                      std::uint64_t maxWaitMs = kDefaultMaxWaitMs,
                      std::uint32_t* outCoalesced = nullptr) noexcept {
        if (!dirty)
            return false;
        if (immediate) {
            if (outCoalesced)
                *outCoalesced = coalescedEvents;
            Reset(false);
            return true;
        }
        if (!hasTimestamps) {
            firstEventMs = nowMs;
            lastEventMs = nowMs;
            hasTimestamps = true;
        }
        // Guard against clock anomalies (non-monotonic jump / wrap): re-anchor cleanly instead of
        // underflowing unsigned subtraction and firing early.
        if (nowMs < lastEventMs || nowMs < firstEventMs) {
            firstEventMs = nowMs;
            lastEventMs = nowMs;
            return false;
        }
        const std::uint64_t quietElapsed = nowMs - lastEventMs;
        const std::uint64_t totalElapsed = nowMs - firstEventMs;
        if (quietElapsed >= requiredQuietMs || (maxWaitMs > 0u && totalElapsed >= maxWaitMs)) {
            if (outCoalesced)
                *outCoalesced = coalescedEvents;
            Reset(false);
            return true;
        }
        return false;
    }
};

struct DecodedShadowGeometry {
    std::vector<ShadowVertex> vertices;
    std::vector<std::uint32_t> indices;
    std::array<float, 4> localSphere{};

    std::size_t ByteSize() const noexcept {
        return vertices.size() * sizeof(ShadowVertex) + indices.size() * sizeof(std::uint32_t);
    }
};

struct BatchReadbackSpan {
    std::uint32_t vbBytes{};
    std::uint32_t ibBytes{};
};

struct BatchReadbackPlacement {
    std::uint32_t vbOffset{};
    std::uint32_t ibOffset{};
};

struct BatchReadbackChunk {
    std::size_t begin{};
    std::size_t end{};
    std::uint32_t totalBytes{};
};

struct BatchReadbackPlan {
    std::vector<BatchReadbackPlacement> placements;
    std::vector<BatchReadbackChunk> chunks;
    std::uint32_t maxChunkBytes{};
};

inline constexpr std::uint32_t kDefaultReadbackChunkBytes = 16u * 1024u * 1024u;

inline std::uint32_t AlignReadback16(std::uint32_t bytes) noexcept { return (bytes + 15u) & ~15u; }

// Packs N (VB, IB) readback pairs into 16-byte-aligned staging chunks <= maxChunkBytes so a rebuild
// issues 1 GPU Flush + Map per chunk (~1-2 total) instead of 2 serial GPU flushes per mesh (~1,190).
inline BatchReadbackPlan PlanBatchedReadback(std::span<const BatchReadbackSpan> items,
                                             std::uint32_t maxChunkBytes = kDefaultReadbackChunkBytes) {
    BatchReadbackPlan plan;
    plan.placements.resize(items.size());
    if (items.empty())
        return plan;
    const std::uint64_t budget = std::max<std::uint64_t>(maxChunkBytes, 64u);
    std::size_t i = 0u;
    while (i < items.size()) {
        const std::size_t chunkBegin = i;
        std::uint64_t cursor = 0u;
        while (i < items.size()) {
            const auto& item = items[i];
            if (item.vbBytes == 0u || item.ibBytes == 0u || item.vbBytes > UINT32_MAX - 32u ||
                item.ibBytes > UINT32_MAX - 32u) {
                if (i == chunkBegin)
                    ++i;
                break;
            }
            const std::uint64_t vbAligned = AlignReadback16(item.vbBytes);
            const std::uint64_t ibAligned = AlignReadback16(item.ibBytes);
            const std::uint64_t itemTotal = vbAligned + ibAligned;
            if (itemTotal > UINT32_MAX - 16u) {
                if (i == chunkBegin)
                    ++i;
                break;
            }
            if (i > chunkBegin && cursor + itemTotal > budget)
                break;
            plan.placements[i].vbOffset = static_cast<std::uint32_t>(cursor);
            plan.placements[i].ibOffset = static_cast<std::uint32_t>(cursor + vbAligned);
            cursor += itemTotal;
            ++i;
            if (cursor >= budget)
                break;
        }
        if (cursor > 0u) {
            const auto chunkBytes = static_cast<std::uint32_t>(cursor);
            plan.chunks.push_back(BatchReadbackChunk{chunkBegin, i, chunkBytes});
            plan.maxChunkBytes = std::max(plan.maxChunkBytes, chunkBytes);
        }
    }
    return plan;
}

inline bool DecodeShadowGeometryFromBytes(const std::byte* vbData, unsigned stride, unsigned vertexCount, bool needUV,
                                          unsigned uvOffset, const std::byte* ibData, unsigned triangleCount,
                                          DecodedShadowGeometry& geo, bool& outFailedVb) {
    outFailedVb = false;
    if (!vbData || !ibData || !vertexCount || !triangleCount || stride < 12u) {
        outFailedVb = true;
        return false;
    }
    geo.vertices.resize(vertexCount);
    const std::byte* vp = vbData;
    for (auto& v : geo.vertices) {
        if (!DecodeVertex({vp, stride}, 0u, /*full=*/true, needUV, uvOffset, v)) {
            outFailedVb = true;
            return false;
        }
        vp += stride;
    }
    const unsigned indexCount = 3u * triangleCount;
    geo.indices.resize(indexCount);
    const std::byte* ip = ibData;
    for (auto& outIdx : geo.indices) {
        std::uint16_t idx{};
        std::memcpy(&idx, ip, sizeof(idx));
        if (idx >= vertexCount)
            return false;
        outIdx = idx;
        ip += sizeof(idx);
    }
    auto lo = geo.vertices.front();
    auto hi = lo;
    for (const auto& v : geo.vertices) {
        lo.x = std::min(lo.x, v.x);
        hi.x = std::max(hi.x, v.x);
        lo.y = std::min(lo.y, v.y);
        hi.y = std::max(hi.y, v.y);
        lo.z = std::min(lo.z, v.z);
        hi.z = std::max(hi.z, v.z);
    }
    auto& s = geo.localSphere;
    s = {std::midpoint(lo.x, hi.x), std::midpoint(lo.y, hi.y), std::midpoint(lo.z, hi.z), 0.f};
    float maxDistSq = 0.f;
    for (const auto& v : geo.vertices) {
        const float dx = v.x - s[0];
        const float dy = v.y - s[1];
        const float dz = v.z - s[2];
        maxDistSq = std::max(maxDistSq, dx * dx + dy * dy + dz * dz);
    }
    if (std::isfinite(maxDistSq)) {
        s[3] = std::sqrt(maxDistSq);
    } else {
        float maxDist = 0.f;
        for (const auto& v : geo.vertices)
            maxDist = std::max(maxDist, std::hypot(v.x - s[0], v.y - s[1], v.z - s[2]));
        s[3] = maxDist;
    }
    return std::isfinite(s[3]);
}

// Bounded CPU geometry cache pinned by strong buffer references (e.g. ComPtr<ID3D11Buffer> in live use).
// Strong pinning prevents ABA pointer reuse while an entry is cached. Entries are never evicted mid-rebuild
// (avoiding Belady/FIFO thrashing when a scene slightly exceeds the cap -> guaranteed >= cap/scene hit rate);
// PruneUnseen() at the end of every rebuild immediately frees detached cells and their strong buffer pins.
template <class Key, class Pin, class KeyHash = std::hash<Key>>
class BoundedGeoCache {
  public:
    BoundedGeoCache(std::size_t maxEntries = 8192u, std::size_t maxBytes = 128ull * 1024ull * 1024ull) noexcept
        : maxEntries_(maxEntries), maxBytes_(maxBytes) {}

    void BeginGeneration() noexcept { ++generation_; }

    const DecodedShadowGeometry* Find(const Key& key) noexcept {
        auto it = entries_.find(key);
        if (it == entries_.end())
            return nullptr;
        it->second.lastUsedGen = generation_;
        return &it->second.geometry;
    }

    const DecodedShadowGeometry* Insert(const Key& key, Pin pin, DecodedShadowGeometry geometry) {
        const std::size_t bytes = geometry.ByteSize();
        if (auto it = entries_.find(key); it != entries_.end()) {
            const std::size_t prevBytes = it->second.bytes;
            if (bytes > prevBytes && totalBytes_ - prevBytes + bytes > maxBytes_)
                return nullptr;
            totalBytes_ = (totalBytes_ - std::min(totalBytes_, prevBytes)) + bytes;
            it->second.pin = std::move(pin);
            it->second.geometry = std::move(geometry);
            it->second.bytes = bytes;
            it->second.lastUsedGen = generation_;
            return &it->second.geometry;
        }
        if (maxEntries_ == 0u || entries_.size() >= maxEntries_ || bytes > maxBytes_ || totalBytes_ + bytes > maxBytes_)
            return nullptr;
        auto [it, ok] = entries_.emplace(key, Entry{std::move(pin), std::move(geometry), bytes, generation_});
        if (!ok)
            return nullptr;
        totalBytes_ += bytes;
        return &it->second.geometry;
    }

    // Immediately releases every cached entry (and its strong Pin) not visited during the current generation.
    std::size_t PruneUnseen() noexcept {
        std::size_t removed = 0u;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.lastUsedGen != generation_) {
                totalBytes_ -= std::min(totalBytes_, it->second.bytes);
                it = entries_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    void Clear() noexcept {
        entries_.clear();
        totalBytes_ = 0u;
    }

    std::size_t Size() const noexcept { return entries_.size(); }
    std::size_t Bytes() const noexcept { return totalBytes_; }

  private:
    struct Entry {
        Pin pin;
        DecodedShadowGeometry geometry;
        std::size_t bytes{};
        std::uint64_t lastUsedGen{};
    };

    std::size_t maxEntries_{};
    std::size_t maxBytes_{};
    std::uint64_t generation_{0u};
    std::size_t totalBytes_{0u};
    std::unordered_map<Key, Entry, KeyHash> entries_;
};

// Resolves the expected Skyrim depth-stencil slot index from the matched ShadowmapDescriptor::renderTarget
// (directional sun cascades typically target kSHADOWMAPS_ESRAM = 2; local lights target kSHADOWMAPS = 4).
// Returns -1 when a matched descriptor specifies an out-of-bounds target index.
inline std::int32_t ResolveShadowDepthTargetIndex(bool hasDescriptorMatch, std::int32_t descRenderTarget,
                                                  bool isDirectional, std::int32_t directionalDefaultRt,
                                                  std::int32_t localDefaultRt,
                                                  std::int32_t depthStencilCount) noexcept {
    if (depthStencilCount <= 0)
        return -1;
    const std::int32_t rt = hasDescriptorMatch ? descRenderTarget
                                               : (isDirectional ? directionalDefaultRt : localDefaultRt);
    return (rt >= 0 && rt < depthStencilCount) ? rt : -1;
}

struct MultiViewRect {
    std::int32_t left{}, top{}, right{}, bottom{};
};

struct MultiViewDeferredSlot {
    const void* resource{};
    std::uint32_t firstSlice{};
    MultiViewRect rect{};
};

struct MultiViewDeferCheck {
    bool isDirectional{};
    bool multiViewEnabled{};
    bool isNestedCascade{};
    bool isEnb{};
    bool matchesDescriptorTarget{};
    bool isProperSubRect{};
    bool isSingleArraySliceTarget{};
    const void* resource{};
    std::uint32_t firstSlice{};
    MultiViewRect rect{};
};

inline bool RectsOverlap(const MultiViewRect& a, const MultiViewRect& b) noexcept {
    return a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
}

// Pure multi-view directional cascade deferral gate:
// Defers only non-ENB top-level directional cascades targeting independent storage inside the matched
// ShadowmapDescriptor::renderTarget texture (disjoint proper 2D sub-quadrants OR distinct single-slice
// Texture2DArray views) with zero (resource, slice, rect) overlap against earlier deferred cascades.
inline bool CanDeferMultiViewCascade(const MultiViewDeferCheck& c,
                                     std::span<const MultiViewDeferredSlot> existing,
                                     std::size_t maxDeferred = 4u) noexcept {
    if (!c.isDirectional || !c.multiViewEnabled || c.isNestedCascade || c.isEnb || !c.matchesDescriptorTarget ||
        !c.resource)
        return false;
    if (!c.isProperSubRect && !c.isSingleArraySliceTarget)
        return false;
    if (c.rect.left >= c.rect.right || c.rect.top >= c.rect.bottom)
        return false;
    if (existing.size() >= maxDeferred)
        return false;
    for (const auto& prev : existing) {
        if (prev.resource == c.resource && prev.firstSlice == c.firstSlice && RectsOverlap(prev.rect, c.rect))
            return false;
    }
    return true;
}
} // namespace shadow

class IRuntimeNaniteBackend;
class ActiveStaticShadowRegistry {
  public:
    ActiveStaticShadowRegistry();
    ~ActiveStaticShadowRegistry();
    void RebuildFromActiveGrid(ID3D11Device*, ID3D11DeviceContext*, RE::TESWorldSpace*, bool includeTrees,
                               bool includeAlphaTest, std::vector<ShadowMeshData>&, std::vector<ShadowInstanceData>&,
                               const IRuntimeNaniteBackend* atlas = nullptr);
    void RebuildFromActiveScene(ID3D11Device*, ID3D11DeviceContext*, RE::TESWorldSpace*, RE::TESObjectCELL* interiorCell,
                                bool includeTrees, bool includeAlphaTest, std::vector<ShadowMeshData>&,
                                std::vector<ShadowInstanceData>&, const IRuntimeNaniteBackend* atlas = nullptr);
    bool TrySuppress(const RE::BSGeometry*, std::uint32_t& outEvictedInstanceIndex,
                     std::uint32_t* outSuppressedInstanceIndex = nullptr);
    [[nodiscard]] bool LastRebuildTimedOut() const noexcept;
    void Clear();
    void ClearGeometryCache();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace snan::skse
