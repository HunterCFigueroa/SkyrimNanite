#include "core/DagBuilder.h"
#include "core/Quantization.h"

#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <meshoptimizer.h>
#define CLUSTERLOD_IMPLEMENTATION
#include <clusterlod.h>

namespace snan
{
namespace
{
using V3 = std::array<float, 3>;
V3 sub(V3 a, V3 b)
{
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
V3 mul(V3 a, float s)
{
    return {a[0] * s, a[1] * s, a[2] * s};
}
float dot(V3 a, V3 b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
V3 cross(V3 a, V3 b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
V3 unit(V3 a, V3 fallback)
{
    float len = std::sqrt(dot(a, a));
    return len > 0 && std::isfinite(len) ? mul(a, 1.f / len) : fallback;
}

template <class T> T narrow(size_t n)
{
    if (n > static_cast<size_t>(std::numeric_limits<T>::max()))
        throw std::length_error("Geometry exceeds SNAN index range");
    return static_cast<T>(n);
}

struct Box
{
    V3 lo{FLT_MAX, FLT_MAX, FLT_MAX}, hi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    void include(const float *p)
    {
        for (int k = 0; k < 3; ++k)
        {
            lo[k] = std::min(lo[k], p[k]);
            hi[k] = std::max(hi[k], p[k]);
        }
    }
    void store(float *minCorner, float *maxCorner) const
    {
        std::copy(lo.begin(), lo.end(), minCorner);
        std::copy(hi.begin(), hi.end(), maxCorner);
    }
};

void prepare(const RawSubmeshInput &input, std::vector<RawVertex> &vertices, std::vector<unsigned> &indices)
{
    if (input.indices.empty() || input.indices.size() % 3 || input.vertices.empty())
        throw std::invalid_argument("Expected indexed triangles in " + input.name);
    narrow<unsigned>(input.vertices.size());
    narrow<unsigned>(input.indices.size());
    for (auto i : input.indices)
        if (i >= input.vertices.size())
            throw std::invalid_argument("Triangle index outside vertex array");
    for (const auto &v : input.vertices)
    {
        auto finite = [](auto &a) { return std::ranges::all_of(a, [](float f) { return std::isfinite(f); }); };
        if (!finite(v.position) || !finite(v.normal) || !finite(v.tangent) || !finite(v.uv) ||
            !std::isfinite(v.tangentSign))
            throw std::invalid_argument("Non-finite vertex");
    }

    const bool missingNormals =
        std::ranges::any_of(input.vertices, [](const auto &v) { return v.normal == V3{}; });
    const bool missingTangents =
        std::ranges::any_of(input.vertices, [](const auto &v) { return v.tangent == V3{}; });
    std::vector<RawVertex> wedges;
    const unsigned *sourceIndices = input.indices.data();
    if (missingNormals || missingTangents)
    {
        // Mirrored UVs may need opposite signs at corners that formerly shared an index.
        if (input.indices.size() >= (3ull << 30))
            throw std::length_error("Too many corners for tangent generation");
        wedges.reserve(input.indices.size());
        for (auto i : input.indices)
            wedges.push_back(input.vertices[i]);
        sourceIndices = nullptr;
    }
    else
    {
        wedges = input.vertices;
    }
    std::vector<V3> generatedNormals;
    if (missingNormals)
    {
        generatedNormals.resize(wedges.size());
        meshopt_generateNormals(generatedNormals.front().data(), input.indices.data(), input.indices.size(),
                                input.vertices.front().position.data(), input.vertices.size(), sizeof(RawVertex),
                                1.04719755f, 0);
    }
    for (size_t i = 0; i < wedges.size(); ++i)
    {
        auto &v = wedges[i];
        if (missingNormals && v.normal == V3{})
            v.normal = generatedNormals[i];
        v.normal = unit(v.normal, {0, 0, 1});
    }
    std::vector<std::array<float, 4>> generatedTangents;
    if (missingTangents)
    {
        generatedTangents.resize(wedges.size());
        const auto &v = wedges.front();
        meshopt_generateTangents(generatedTangents.front().data(), nullptr, wedges.size(), v.position.data(),
                                 wedges.size(), sizeof(RawVertex), v.normal.data(), sizeof(RawVertex), v.uv.data(),
                                 sizeof(RawVertex), meshopt_TangentCompatible);
    }
    for (size_t i = 0; i < wedges.size(); ++i)
    {
        auto &v = wedges[i];
        if (missingTangents && v.tangent == V3{})
        {
            std::copy_n(generatedTangents[i].data(), 3, v.tangent.data());
            v.tangentSign = generatedTangents[i][3];
        }
        V3 axis = std::abs(v.normal[0]) < 0.9f ? V3{1, 0, 0} : V3{0, 1, 0};
        v.tangent =
            unit(sub(v.tangent, mul(v.normal, dot(v.normal, v.tangent))), unit(cross(axis, v.normal), {0, 1, 0}));
    }
    // Compare complete wedges, including handedness and color, to retain seams.
    static_assert(sizeof(RawVertex) == 12 * sizeof(float) + sizeof(uint32_t));
    std::vector<unsigned> remap(wedges.size());
    auto count = meshopt_generateVertexRemap(remap.data(), sourceIndices, input.indices.size(), wedges.data(),
                                             wedges.size(), sizeof(RawVertex));
    vertices.resize(count);
    indices.resize(input.indices.size());
    meshopt_remapVertexBuffer(vertices.data(), wedges.data(), wedges.size(), sizeof(RawVertex), remap.data());
    meshopt_remapIndexBuffer(indices.data(), sourceIndices, indices.size(), remap.data());
}

SnanGpuVertex pack(const RawVertex &v)
{
    SnanGpuVertex result{};
    std::copy_n(v.position.data(), 3, result.pos);
    result.octNormal = EncodeOctahedralSnorm16(v.normal[0], v.normal[1], v.normal[2]);
    result.octTangent = EncodeOctahedralSnorm16(v.tangent[0], v.tangent[1], v.tangent[2]);
    result.uvHalf = PackHalf2(v.uv[0], v.uv[1]);
    result.colorRgba8 = v.color;
    result.aux = (255u << 8) | unsigned(v.tangentSign < 0);
    return result;
}

// Material boundaries never enter the same simplification group. Lock shared
// positions on both sides so independently selected cuts meet along the seam.
// Remap a position to its first occurrence, treating +0 and -0 alike. If the
// first occurrence predates this submesh, the position belongs to both.
std::vector<unsigned char> sharedPositions(const std::vector<RawSubmeshInput> &submeshes, size_t count)
{
    if (submeshes.size() < 2 || !count)
        return {};
    narrow<unsigned>(count);
    std::vector<V3> positions;
    positions.reserve(count);
    for (const auto &input : submeshes)
        for (const auto &v : input.vertices)
            positions.push_back(v.position);
    std::vector<unsigned> first(count);
    meshopt_generatePositionRemap(first.data(), positions.front().data(), count, sizeof(V3));

    std::vector<unsigned char> locks(count);
    size_t start = 0;
    for (const auto &input : submeshes)
    {
        for (auto index : std::span(first).subspan(start, input.vertices.size()))
            if (index < start)
                locks[index] = meshopt_SimplifyVertex_Lock;
        start += input.vertices.size();
    }
    for (size_t i = 0; i < count; ++i)
        locks[i] = locks[first[i]];
    return locks;
}

uint8_t SampleAlphaBilinear(const FoliageAlphaMip &mip, float u, float v) noexcept
{
    if (!mip.width || !mip.height || mip.alpha.size() < size_t(mip.width) * size_t(mip.height))
        return 255u;
    const float wu = u - std::floor(u);
    const float wv = v - std::floor(v);
    const float fx = wu * float(mip.width) - 0.5f;
    const float fy = wv * float(mip.height) - 0.5f;
    const int x0 = int(std::floor(fx));
    const int y0 = int(std::floor(fy));
    const float tx = fx - float(x0);
    const float ty = fy - float(y0);
    auto wrap = [](int c, int dim) {
        int r = c % dim;
        return r < 0 ? r + dim : r;
    };
    const int wx0 = wrap(x0, int(mip.width));
    const int wx1 = wrap(x0 + 1, int(mip.width));
    const int wy0 = wrap(y0, int(mip.height));
    const int wy1 = wrap(y0 + 1, int(mip.height));
    const float a00 = float(mip.alpha[size_t(wy0) * mip.width + size_t(wx0)]);
    const float a10 = float(mip.alpha[size_t(wy0) * mip.width + size_t(wx1)]);
    const float a01 = float(mip.alpha[size_t(wy1) * mip.width + size_t(wx0)]);
    const float a11 = float(mip.alpha[size_t(wy1) * mip.width + size_t(wx1)]);
    const float top = a00 + (a10 - a00) * tx;
    const float bot = a01 + (a11 - a01) * tx;
    return static_cast<uint8_t>(std::clamp(top + (bot - top) * ty + 0.5f, 0.f, 255.f));
}

float ComputeBloomRatio(const FoliageAlphaMask *mask, uint8_t thrByte) noexcept
{
    if (!mask || mask->mips.size() < 2u)
        return 1.0f;
    auto cov = [thrByte](const FoliageAlphaMip &mip) -> float {
        const size_t n = size_t(mip.width) * size_t(mip.height);
        if (!n || mip.alpha.size() < n)
            return 0.f;
        size_t pass = 0;
        for (size_t i = 0; i < n; ++i)
            if (mip.alpha[i] >= thrByte) ++pass;
        return float(pass) / float(n);
    };
    const float cov0 = cov(mask->mips[0]);
    if (cov0 < 1e-4f)
        return 1.0f;
    const size_t hiIdx = std::min<size_t>(4u, mask->mips.size() - 1u);
    const float covHi = cov(mask->mips[hiIdx]);
    return covHi / cov0;
}

uint8_t MipBoxMaxAlpha(const FoliageAlphaMip &mip, std::array<float, 2> uv0, std::array<float, 2> uv1,
                       std::array<float, 2> uv2) noexcept
{
    if (!mip.width || !mip.height || mip.alpha.size() < size_t(mip.width) * size_t(mip.height))
        return 255u;
    const float uMin = std::min({uv0[0], uv1[0], uv2[0]});
    const float uMax = std::max({uv0[0], uv1[0], uv2[0]});
    const float vMin = std::min({uv0[1], uv1[1], uv2[1]});
    const float vMax = std::max({uv0[1], uv1[1], uv2[1]});
    // Conservatively keep triangles spanning >= 1 full tile on both axes.
    if ((uMax - uMin) >= 1.0f && (vMax - vMin) >= 1.0f)
        return 255u;
    int x0 = 0, x1 = int(mip.width) - 1;
    if ((uMax - uMin) < 1.0f)
    {
        const float uBase = std::floor(uMin);
        x0 = int(std::floor((uMin - uBase) * float(mip.width))) - 1;
        x1 = int(std::ceil((uMax - uBase) * float(mip.width)));
        if ((x1 - x0 + 1) >= int(mip.width))
        {
            x0 = 0;
            x1 = int(mip.width) - 1;
        }
    }
    int y0 = 0, y1 = int(mip.height) - 1;
    if ((vMax - vMin) < 1.0f)
    {
        const float vBase = std::floor(vMin);
        y0 = int(std::floor((vMin - vBase) * float(mip.height))) - 1;
        y1 = int(std::ceil((vMax - vBase) * float(mip.height)));
        if ((y1 - y0 + 1) >= int(mip.height))
        {
            y0 = 0;
            y1 = int(mip.height) - 1;
        }
    }
    auto wrap = [](int c, int dim) {
        int r = c % dim;
        return r < 0 ? r + dim : r;
    };
    uint8_t best = 0u;
    for (int y = y0; y <= y1; ++y)
    {
        const size_t row = size_t(wrap(y, int(mip.height))) * mip.width;
        for (int x = x0; x <= x1; ++x)
        {
            best = std::max(best, mip.alpha[row + size_t(wrap(x, int(mip.width)))]);
            if (best == 255u) return 255u;
        }
    }
    return best;
}

uint8_t TriangleMaxAlpha(const FoliageAlphaMask *mask, std::array<float, 2> uv0, std::array<float, 2> uv1,
                         std::array<float, 2> uv2, uint8_t thrByte) noexcept
{
    if (!mask || mask->mips.empty())
        return 255u;
    uint8_t best = MipBoxMaxAlpha(mask->mips[0], uv0, uv1, uv2);
    if (best < thrByte && thrByte <= 48u && mask->mips.size() >= 2u)
        best = std::max(best, MipBoxMaxAlpha(mask->mips[1], uv0, uv1, uv2));
    return best;
}

float TriangleEffectiveAlphaCoverage(const FoliageAlphaMask *mask, std::array<float, 2> uv0,
                                     std::array<float, 2> uv1, std::array<float, 2> uv2, uint8_t thrByte) noexcept
{
    if (!mask || mask->mips.empty())
        return 1.0f;
    const auto &mip = mask->mips[0];
    // 7-point symmetric stencil (centroid, 3 edge midpoints, 3 inset corners).
    constexpr std::array<std::array<float, 3>, 7> kBary{{
        {1.f / 3.f, 1.f / 3.f, 1.f / 3.f},
        {0.5f, 0.5f, 0.f},
        {0.f, 0.5f, 0.5f},
        {0.5f, 0.f, 0.5f},
        {0.7f, 0.15f, 0.15f},
        {0.15f, 0.7f, 0.15f},
        {0.15f, 0.15f, 0.7f},
    }};
    int pass = 0;
    for (const auto &b : kBary)
    {
        const float u = b[0] * uv0[0] + b[1] * uv1[0] + b[2] * uv2[0];
        const float v = b[0] * uv0[1] + b[1] * uv1[1] + b[2] * uv2[1];
        if (SampleAlphaBilinear(mip, u, v) >= thrByte)
            ++pass;
    }
    return float(pass) / float(kBary.size());
}

float TriangleArea3D(const RawVertex &a, const RawVertex &b, const RawVertex &c) noexcept
{
    const V3 cr = cross(sub(b.position, a.position), sub(c.position, a.position));
    return 0.5f * std::sqrt(dot(cr, cr));
}

struct BoundaryArea
{
    float eff = 0.f;
    float geom = 0.f;
};

BoundaryArea FoliageBoundaryEffectiveArea(const std::vector<RawVertex> &vertices, const std::vector<unsigned> &indices,
                                          const std::vector<unsigned char> &locks, const std::vector<unsigned> &remap,
                                          const FoliageAlphaMask *mask, uint8_t thrByte,
                                          std::vector<unsigned long long> &table)
{
    std::fill(table.begin(), table.end(), ~0ull);
    for (size_t i = 0; i < indices.size(); i += 3)
        for (int e = 0; e < 3; ++e)
        {
            const unsigned a = remap[indices[i + e]];
            const unsigned b = remap[indices[i + (e == 2 ? 0 : e + 1)]];
            const unsigned long long id = (unsigned long long)a << 32 | b;
            *clod::edgeLookup(table, id) = id;
        }
    BoundaryArea area;
    for (size_t i = 0; i < indices.size(); i += 3)
    {
        bool border = false;
        for (int e = 0; e < 3; ++e)
        {
            const unsigned a = remap[indices[i + e]];
            const unsigned b = remap[indices[i + (e == 2 ? 0 : e + 1)]];
            const unsigned long long rev = (unsigned long long)b << 32 | a;
            border |= (locks[a] & locks[b] & meshopt_SimplifyVertex_Lock) == 0 && *clod::edgeLookup(table, rev) == ~0ull;
        }
        if (!border) continue;
        const auto &va = vertices[indices[i + 0]];
        const auto &vb = vertices[indices[i + 1]];
        const auto &vc = vertices[indices[i + 2]];
        const float triA = TriangleArea3D(va, vb, vc);
        const float cov = TriangleEffectiveAlphaCoverage(mask, va.uv, vb.uv, vc.uv, thrByte);
        area.eff += triA * cov;
        area.geom += triA;
    }
    return area;
}

void DilateFoliageBordersAlphaAware(std::vector<RawVertex> &vertices, const std::vector<unsigned> &merged,
                                    const std::vector<unsigned> &simplified, const std::vector<unsigned char> &locks,
                                    const std::vector<unsigned> &remap, clodBounds &bounds,
                                    const V3 &envLo, const V3 &envHi,
                                    const FoliageAlphaMask *mask, uint8_t thrByte, float bloomAtten,
                                    float maxRatio, std::vector<float> &dilateOffsets,
                                    std::vector<unsigned long long> &edgeTable)
{
    if (bloomAtten <= 0.f || maxRatio <= 0.f)
        return;
    size_t tableSize = 16;
    while (tableSize < merged.size() + merged.size() / 2)
        tableSize *= 2;
    edgeTable.resize(tableSize);

    const BoundaryArea oldA = FoliageBoundaryEffectiveArea(vertices, merged, locks, remap, mask, thrByte, edgeTable);
    if (oldA.eff <= 0.f)
        return;
    const BoundaryArea newA = FoliageBoundaryEffectiveArea(vertices, simplified, locks, remap, mask, thrByte, edgeTable);
    if (newA.eff <= 0.f || newA.geom <= 0.f || newA.eff >= oldA.eff)
        return;

    if (dilateOffsets.size() < vertices.size() * 4)
        dilateOffsets.resize(vertices.size() * 4, 0.f);
    std::vector<float> edgeLenSum(vertices.size(), 0.f);
    std::vector<unsigned> edgeLenCount(vertices.size(), 0u);
    float perimeter = 0.f;

    for (size_t i = 0; i < simplified.size(); i += 3)
    {
        for (int e = 0; e < 3; ++e)
        {
            const unsigned ia = simplified[i + e];
            const unsigned ib = simplified[i + (e == 2 ? 0 : e + 1)];
            const unsigned ic = simplified[i + (e + 2) % 3];
            const unsigned a = remap[ia], b = remap[ib];
            const unsigned long long rev = (unsigned long long)b << 32 | a;
            if ((locks[a] & locks[b] & meshopt_SimplifyVertex_Lock) != 0 || *clod::edgeLookup(edgeTable, rev) != ~0ull)
                continue;
            const V3 ev = sub(vertices[ib].position, vertices[ia].position);
            const float el = std::sqrt(dot(ev, ev));
            const V3 cv = sub(vertices[ia].position, vertices[ic].position);
            const float cp = dot(cv, ev) / (el > 0.f ? el * el : 1.f);
            const V3 nv = sub(cv, mul(ev, cp));
            const float nl = std::sqrt(dot(nv, nv));
            const float ns = nl > 0.f ? el / nl : 0.f;
            if ((locks[a] & meshopt_SimplifyVertex_Lock) == 0)
            {
                dilateOffsets[a * 4 + 0] += nv[0] * ns;
                dilateOffsets[a * 4 + 1] += nv[1] * ns;
                dilateOffsets[a * 4 + 2] += nv[2] * ns;
                dilateOffsets[a * 4 + 3] += el;
                edgeLenSum[a] += el;
                ++edgeLenCount[a];
            }
            if ((locks[b] & meshopt_SimplifyVertex_Lock) == 0)
            {
                dilateOffsets[b * 4 + 0] += nv[0] * ns;
                dilateOffsets[b * 4 + 1] += nv[1] * ns;
                dilateOffsets[b * 4 + 2] += nv[2] * ns;
                dilateOffsets[b * 4 + 3] += el;
                edgeLenSum[b] += el;
                ++edgeLenCount[b];
            }
            perimeter += el;
        }
    }
    if (perimeter <= 0.f)
        return;

    // Convert lost effective opaque area back into geometric expansion using surviving border coverage.
    const float avgCov = newA.eff / newA.geom;
    const float neededGeomGain = std::min((oldA.eff - newA.eff) / std::max(avgCov, 0.05f), newA.geom * 1.5f);
    const float distance = bloomAtten * neededGeomGain / perimeter;
    for (unsigned idx : simplified)
    {
        const unsigned r = remap[idx];
        if (locks[r] & meshopt_SimplifyVertex_Lock)
            continue;
        float *n = &dilateOffsets[r * 4];
        if (n[3] > 0.f)
        {
            const float nx = n[0] / n[3], ny = n[1] / n[3], nz = n[2] / n[3];
            const float nn = nx * nx + ny * ny + nz * nz;
            float ns = distance / std::max(nn, 0.15f);
            const float avgEdge = edgeLenCount[r] ? (edgeLenSum[r] / float(edgeLenCount[r])) : 0.f;
            const float shift = std::sqrt(nn) * ns;
            const float maxShift = maxRatio * avgEdge;
            if (avgEdge > 0.f && shift > maxShift)
                ns *= maxShift / shift;
            vertices[r].position[0] = std::clamp(vertices[r].position[0] + nx * ns, envLo[0], envHi[0]);
            vertices[r].position[1] = std::clamp(vertices[r].position[1] + ny * ns, envLo[1], envHi[1]);
            vertices[r].position[2] = std::clamp(vertices[r].position[2] + nz * ns, envLo[2], envHi[2]);
            n[0] = n[1] = n[2] = n[3] = 0.f;
            const float dx = vertices[r].position[0] - bounds.center[0];
            const float dy = vertices[r].position[1] - bounds.center[1];
            const float dz = vertices[r].position[2] - bounds.center[2];
            bounds.radius = std::max(bounds.radius, std::sqrt(dx * dx + dy * dy + dz * dz));
        }
        vertices[idx].position = vertices[r].position;
    }
}

struct CardComponent
{
    std::vector<size_t> triStarts; // offsets in merged (multiples of 3)
    float effArea = 0.f;
    float geomArea = 0.f;
    V3 centroid{};
    V3 avgNormal{};
    float radius = 0.f;
    bool locked = false;
    size_t uniqueVerts = 0;
};

int DominantNormalBin(const V3 &n) noexcept
{
    const float ax = std::abs(n[0]), ay = std::abs(n[1]), az = std::abs(n[2]);
    if (ax >= ay && ax >= az) return n[0] >= 0.f ? 0 : 1;
    if (ay >= ax && ay >= az) return n[1] >= 0.f ? 2 : 3;
    return n[2] >= 0.f ? 4 : 5;
}

std::vector<CardComponent> ExtractCards(const std::vector<RawVertex> &vertices, const std::vector<unsigned> &merged,
                                        const std::vector<unsigned char> &locks, const std::vector<unsigned> &remap,
                                        const FoliageAlphaMask *mask, uint8_t thrByte)
{
    const size_t triCount = merged.size() / 3;
    std::vector<size_t> parent(triCount);
    std::iota(parent.begin(), parent.end(), 0);
    auto findRoot = [&](size_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](size_t a, size_t b) {
        a = findRoot(a); b = findRoot(b);
        if (a != b) parent[b] = a;
    };

    std::unordered_map<unsigned, size_t> owner;
    owner.reserve(merged.size());
    for (size_t t = 0; t < triCount; ++t)
    {
        for (size_t e = 0; e < 3; ++e)
        {
            const unsigned r = remap[merged[t * 3 + e]];
            auto [it, inserted] = owner.emplace(r, t);
            if (!inserted) unite(t, it->second);
        }
    }

    std::unordered_map<size_t, size_t> rootToCard;
    std::vector<CardComponent> cards;
    for (size_t t = 0; t < triCount; ++t)
    {
        const size_t root = findRoot(t);
        auto [it, inserted] = rootToCard.emplace(root, cards.size());
        if (inserted) cards.emplace_back();
        cards[it->second].triStarts.push_back(t * 3);
    }

    for (auto &card : cards)
    {
        double areaSum = 0.0;
        double cx = 0.0, cy = 0.0, cz = 0.0;
        double nx = 0.0, ny = 0.0, nz = 0.0;
        std::vector<unsigned> used;
        used.reserve(card.triStarts.size() * 3);
        for (size_t base : card.triStarts)
        {
            const unsigned i0 = merged[base + 0], i1 = merged[base + 1], i2 = merged[base + 2];
            used.push_back(i0); used.push_back(i1); used.push_back(i2);
            if ((locks[i0] | locks[i1] | locks[i2] | locks[remap[i0]] | locks[remap[i1]] | locks[remap[i2]]) &
                meshopt_SimplifyVertex_Lock)
                card.locked = true;
            const auto &v0 = vertices[i0];
            const auto &v1 = vertices[i1];
            const auto &v2 = vertices[i2];
            const float triA = TriangleArea3D(v0, v1, v2);
            const float cov = TriangleEffectiveAlphaCoverage(mask, v0.uv, v1.uv, v2.uv, thrByte);
            const float effA = triA * cov;
            const float w = std::max(effA, triA * 0.05f);
            card.effArea += effA;
            card.geomArea += triA;
            areaSum += w;
            cx += double((v0.position[0] + v1.position[0] + v2.position[0]) / 3.f) * w;
            cy += double((v0.position[1] + v1.position[1] + v2.position[1]) / 3.f) * w;
            cz += double((v0.position[2] + v1.position[2] + v2.position[2]) / 3.f) * w;
            nx += double(v0.normal[0] + v1.normal[0] + v2.normal[0]) * w;
            ny += double(v0.normal[1] + v1.normal[1] + v2.normal[1]) * w;
            nz += double(v0.normal[2] + v1.normal[2] + v2.normal[2]) * w;
        }
        std::sort(used.begin(), used.end());
        used.erase(std::unique(used.begin(), used.end()), used.end());
        card.uniqueVerts = used.size();
        if (areaSum > 0.0)
        {
            card.centroid = {float(cx / areaSum), float(cy / areaSum), float(cz / areaSum)};
            card.avgNormal = unit({float(nx), float(ny), float(nz)}, {0.f, 0.f, 1.f});
        }
        float r2 = 0.f;
        for (unsigned idx : used)
        {
            const V3 d = sub(vertices[idx].position, card.centroid);
            r2 = std::max(r2, dot(d, d));
        }
        card.radius = std::sqrt(r2);
    }
    return cards;
}

std::vector<size_t> SelectNormalDiverseCards(const std::vector<CardComponent> &cards,
                                             const std::vector<size_t> &unlockedIndices,
                                             size_t targetKeep, size_t maxTris, size_t maxVerts)
{
    std::array<std::vector<size_t>, 6> bins;
    for (size_t ci : unlockedIndices)
        bins[size_t(DominantNormalBin(cards[ci].avgNormal))].push_back(ci);
    for (auto &bin : bins)
        std::sort(bin.begin(), bin.end(), [&](size_t a, size_t b) {
            if (maxTris > 0u)
            {
                const float da = cards[a].effArea / std::max(1.0f, float(cards[a].triStarts.size()));
                const float db = cards[b].effArea / std::max(1.0f, float(cards[b].triStarts.size()));
                if (da != db)
                    return da > db;
            }
            if (cards[a].effArea != cards[b].effArea)
                return cards[a].effArea > cards[b].effArea;
            return a < b;
        });

    std::vector<size_t> chosen;
    std::array<size_t, 6> cursor{};
    size_t trisUsed = 0, vertsUsed = 0;
    bool progressed = true;
    while (chosen.size() < targetKeep && progressed)
    {
        progressed = false;
        for (size_t b = 0; b < 6 && chosen.size() < targetKeep; ++b)
        {
            while (cursor[b] < bins[b].size())
            {
                const size_t ci = bins[b][cursor[b]++];
                const size_t ct = cards[ci].triStarts.size();
                const size_t cv = cards[ci].uniqueVerts;
                if (!chosen.empty() && ((maxTris && trisUsed + ct > maxTris) || (maxVerts && vertsUsed + cv > maxVerts)))
                    continue;
                chosen.push_back(ci);
                trisUsed += ct;
                vertsUsed += cv;
                progressed = true;
                break;
            }
        }
    }
    return chosen;
}

// Appends centroid-scaled copies of chosen unlocked cards so prior levels' vertex buffers remain untouched.
void EmitScaledCardTriangles(const std::vector<CardComponent> &cards, const std::vector<size_t> &keptCards,
                             const std::vector<size_t> &lockedCards, const std::vector<unsigned> &merged,
                             float scale, float maxCumScale, const V3 &envLo, const V3 &envHi,
                             std::vector<float> &vertCumScale, std::vector<RawVertex> &vertices,
                             std::vector<std::array<float, 5>> &attributes, std::vector<SnanGpuVertex> &packed,
                             std::vector<unsigned char> &baseLocks, std::vector<unsigned> &outIndices,
                             clodBounds &bounds)
{
    outIndices.clear();
    for (size_t ci : lockedCards)
    {
        for (size_t base : cards[ci].triStarts)
        {
            outIndices.push_back(merged[base + 0]);
            outIndices.push_back(merged[base + 1]);
            outIndices.push_back(merged[base + 2]);
        }
    }
    for (size_t ci : keptCards)
    {
        const auto &card = cards[ci];
        float cardMaxCum = 1.0f;
        for (size_t base : card.triStarts)
            for (size_t k = 0; k < 3; ++k)
                cardMaxCum = std::max(cardMaxCum, vertCumScale[merged[base + k]]);
        const float allowedScale = std::max(1.0f, maxCumScale / std::max(cardMaxCum, 1.0f));
        const float cardScale = std::min(scale, allowedScale);
        std::unordered_map<unsigned, unsigned> remapLocal;
        remapLocal.reserve(card.uniqueVerts);
        for (size_t base : card.triStarts)
        {
            for (size_t k = 0; k < 3; ++k)
            {
                const unsigned src = merged[base + k];
                auto [it, inserted] = remapLocal.emplace(src, 0u);
                if (inserted)
                {
                    if (cardScale > 1.0001f)
                    {
                        RawVertex nv = vertices[src];
                        for (int ax = 0; ax < 3; ++ax)
                            nv.position[ax] = std::clamp(
                                card.centroid[ax] + (nv.position[ax] - card.centroid[ax]) * cardScale,
                                envLo[ax], envHi[ax]);
                        const unsigned dst = narrow<unsigned>(vertices.size());
                        vertices.push_back(nv);
                        attributes.push_back({nv.normal[0], nv.normal[1], nv.normal[2], nv.uv[0], nv.uv[1]});
                        packed.push_back(pack(nv));
                        baseLocks.push_back(0u);
                        vertCumScale.push_back(vertCumScale[src] * cardScale);
                        it->second = dst;
                        const float dx = nv.position[0] - bounds.center[0];
                        const float dy = nv.position[1] - bounds.center[1];
                        const float dz = nv.position[2] - bounds.center[2];
                        bounds.radius = std::max(bounds.radius, std::sqrt(dx * dx + dy * dy + dz * dz));
                    }
                    else
                    {
                        it->second = src;
                    }
                }
                outIndices.push_back(it->second);
            }
        }
    }
}

void BuildFoliageDag(const clodConfig &opts, const DagBuildConfig &config, std::vector<RawVertex> &vertices,
                     std::vector<std::array<float, 5>> &attributes, std::vector<SnanGpuVertex> &packed,
                     const std::vector<unsigned> &indices, std::vector<unsigned char> &baseLocks,
                     const FoliageAlphaMask *mask, uint8_t thrByte, float bloomAtten,
                     const auto &emitGroup)
{
    using namespace clod;
    auto makeMesh = [&]() -> clodMesh {
        return clodMesh{indices.data(),
                        indices.size(),
                        vertices.size(),
                        vertices.front().position.data(),
                        sizeof(RawVertex),
                        attributes.front().data(),
                        sizeof(attributes.front()),
                        baseLocks.data(),
                        nullptr,
                        5,
                        0x1f};
    };
    float weights[]{config.normalWeight, config.normalWeight, config.normalWeight, config.uvWeight, config.uvWeight};

    std::vector<unsigned> remap(vertices.size());
    meshopt_generatePositionRemap(remap.data(), vertices.front().position.data(), vertices.size(), sizeof(RawVertex));

    std::vector<unsigned char> locks(vertices.size(), 0u);
    auto initProtect = [&]() {
        locks.assign(vertices.size(), 0u);
        for (size_t i = 0; i < vertices.size(); ++i)
        {
            const unsigned r = remap[i];
            if (r == i) continue;
            for (size_t j = 0; j < 5; ++j)
                if (attributes[i][j] != attributes[r][j])
                {
                    locks[i] |= meshopt_SimplifyVertex_Protect;
                    break;
                }
        }
    };
    initProtect();

    std::vector<float> dilateOffsets(vertices.size() * 4, 0.f);
    std::vector<unsigned long long> dilateTable;

    clodMesh mesh = makeMesh();
    mesh.attribute_weights = weights;

    std::vector<unsigned> clusterIndices;
    std::vector<Cluster> clusters;
    clusterize(clusters, clusterIndices, opts, mesh, indices.data(), indices.size());
    for (Cluster &c : clusters)
        c.bounds = boundsCompute(mesh, clusterIndices.data() + c.index_offset, c.index_count, 0.f);

    std::vector<Cluster> pending;
    std::vector<unsigned> pendingIndices;
    std::vector<unsigned> merged, simplified;
    const bool allowConsolidate = config.foliageLodMode == FoliageLodMode::PreserveAreaCards ||
                                  config.foliageLodMode == FoliageLodMode::AssemblyFallback;
    const bool allowAssembly = config.foliageLodMode == FoliageLodMode::AssemblyFallback;

    V3 envLo{FLT_MAX, FLT_MAX, FLT_MAX}, envHi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (const auto &v : vertices)
    {
        for (int ax = 0; ax < 3; ++ax)
        {
            envLo[ax] = std::min(envLo[ax], v.position[ax]);
            envHi[ax] = std::max(envHi[ax], v.position[ax]);
        }
    }
    for (int ax = 0; ax < 3; ++ax)
    {
        const float pad = 0.02f * std::max(envHi[ax] - envLo[ax], 1.0f);
        envLo[ax] -= pad;
        envHi[ax] += pad;
    }
    std::vector<float> vertCumScale(vertices.size(), 1.0f);

    int depth = 0;
    while (clusters.size() > 1)
    {
        const size_t prevVertCount = vertices.size();
        const std::vector<unsigned> groupOffsets = partition(clusters, opts, mesh, clusterIndices, remap);
        pending.clear();
        pendingIndices.clear();

        if (allowConsolidate && depth >= 1)
        {
            // Relax non-seam attribute Protect bits on coarse levels before lockBoundary writes bit-0 locks.
            std::fill(locks.begin(), locks.end(), 0u);
        }
        lockBoundary(locks, clusters.data(), groupOffsets.data(), groupOffsets.size() - 1, clusterIndices, remap,
                     baseLocks.data());
        if (allowConsolidate && depth >= 1 && mask && !mask->mips.empty())
        {
            // Apply Priority after lockBoundary because lockBoundary keeps only bits 0 and 1.
            for (size_t vi = 0; vi < vertices.size(); ++vi)
                if (SampleAlphaBilinear(mask->mips[0], vertices[vi].uv[0], vertices[vi].uv[1]) >= thrByte)
                    locks[vi] |= meshopt_SimplifyVertex_Priority;
        }

        for (size_t i = 0; i + 1 < groupOffsets.size(); ++i)
        {
            const Cluster *group = clusters.data() + groupOffsets[i];
            const size_t groupSize = groupOffsets[i + 1] - groupOffsets[i];

            merged.clear();
            for (size_t j = 0; j < groupSize; ++j)
                merged.insert(merged.end(), clusterIndices.begin() + group[j].index_offset,
                              clusterIndices.begin() + group[j].index_offset + group[j].index_count);

            const size_t targetSize = size_t((merged.size() / 3) * opts.simplify_ratio) * 3;
            clodBounds bounds = boundsMerge(&group[0].bounds, groupSize, sizeof(Cluster));

            std::vector<CardComponent> cards;
            std::vector<size_t> unlocked, locked;
            double totalEff = 0.0, totalGeom = 0.0;
            if (allowConsolidate)
            {
                cards = ExtractCards(vertices, merged, locks, remap, mask, thrByte);
                for (size_t ci = 0; ci < cards.size(); ++ci)
                {
                    if (cards[ci].locked)
                        locked.push_back(ci);
                    else
                    {
                        unlocked.push_back(ci);
                        totalEff += cards[ci].effArea;
                        totalGeom += cards[ci].geomArea;
                    }
                }
            }

            auto tryConsolidate = [&]() -> bool {
                if (unlocked.size() < 2u)
                    return false;
                const size_t mergedTris = merged.size() / 3u;
                size_t lockedTris = 0;
                for (size_t ci : locked) lockedTris += cards[ci].triStarts.size();
                const size_t unlockedTris = mergedTris > lockedTris ? mergedTris - lockedTris : 0u;
                const size_t targetTris =
                    std::max<size_t>(1u, size_t(std::round(double(unlockedTris) * double(config.simplifyRatio))));
                const auto kept = SelectNormalDiverseCards(cards, unlocked, unlocked.size(), targetTris, 0u);
                size_t keptTris = 0;
                for (size_t ci : kept) keptTris += cards[ci].triStarts.size();
                const bool reducedEnough = keptTris + lockedTris < mergedTris &&
                                           (mergedTris < 10u || (keptTris + lockedTris) * 10u <= mergedTris * 9u);
                if (kept.empty() || kept.size() >= unlocked.size() || !reducedEnough)
                    return false;

                double keptEff = 0.0;
                std::vector<bool> isKept(cards.size(), false);
                for (size_t ci : kept) { keptEff += cards[ci].effArea; isKept[ci] = true; }
                double dropWeightSum = 0.0, dropRadSum = 0.0;
                for (size_t ci : unlocked)
                {
                    if (!isKept[ci])
                    {
                        const double w = std::max(double(cards[ci].effArea), double(cards[ci].geomArea) * 0.05);
                        dropWeightSum += w;
                        dropRadSum += w * double(cards[ci].radius);
                    }
                }
                const float avgDropRadius = dropWeightSum > 1e-8 ? float(dropRadSum / dropWeightSum) : (bounds.radius * 0.1f);

                // Beer-Lambert density damping avoids over-inflating already dense overlapping card clouds.
                constexpr double kPiD = 3.14159265358979323846;
                const double crossSection = std::max(kPiD * double(bounds.radius) * double(bounds.radius), 1e-4);
                const double geomDensity = totalGeom / crossSection;
                const float densityAtten =
                    geomDensity > 2.5 ? static_cast<float>(std::clamp(std::sqrt(2.5 / geomDensity), 0.40, 1.0)) : 1.0f;
                const float rawScale = (totalEff > 1e-8 && keptEff > 1e-8)
                                           ? std::clamp(float(std::sqrt(totalEff / keptEff)), 1.0f,
                                                        config.foliageCardScaleMax)
                                           : 1.0f;
                const float scale = 1.0f + (rawScale - 1.0f) * bloomAtten * densityAtten;
                const float stepError = std::max(avgDropRadius * 0.35f, bounds.radius * 0.005f);
                bounds.error = std::max(bounds.error, stepError) + stepError * 0.25f;

                const int refined = emitGroup(clodGroup{depth, bounds}, group, groupSize, clusterIndices, mesh);
                const size_t beforeVerts = vertices.size();
                EmitScaledCardTriangles(cards, kept, locked, merged, scale, config.foliageCardScaleMax, envLo, envHi,
                                        vertCumScale, vertices, attributes, packed, baseLocks, simplified, bounds);
                if (vertices.size() > beforeVerts)
                {
                    const size_t oldRemap = remap.size();
                    remap.resize(vertices.size());
                    for (size_t k = oldRemap; k < vertices.size(); ++k)
                        remap[k] = static_cast<unsigned>(k);
                    locks.resize(vertices.size(), 0u);
                    dilateOffsets.resize(vertices.size() * 4, 0.f);
                }
                mesh.vertex_positions = vertices.front().position.data();
                mesh.vertex_attributes = attributes.front().data();
                mesh.vertex_lock = baseLocks.data();
                mesh.vertex_count = vertices.size();
                const size_t clusterOffset = pending.size();
                clusterize(pending, pendingIndices, opts, mesh, simplified.data(), simplified.size(), refined);
                for (size_t j = clusterOffset; j < pending.size(); ++j)
                    pending[j].bounds = bounds;
                return true;
            };

            // Direct UE5.7 Preserve-Area card consolidation for disconnected foliage card clouds.
            if (allowConsolidate && cards.size() >= 4u && unlocked.size() >= 4u &&
                double(merged.size() / 3u) / double(cards.size()) <= 20.0)
            {
                if (tryConsolidate())
                    continue;
            }

            float error = 0.f;
            simplify(simplified, opts, mesh, merged, locks, targetSize, &error);

            if (simplified.size() <= merged.size() * opts.simplify_threshold)
            {
                bounds.error = std::max(bounds.error * opts.simplify_error_merge_previous, error) +
                               error * opts.simplify_error_merge_additive;
                const int refined = emitGroup(clodGroup{depth, bounds}, group, groupSize, clusterIndices, mesh);
                DilateFoliageBordersAlphaAware(vertices, merged, simplified, locks, remap, bounds, envLo, envHi,
                                               mask, thrByte, bloomAtten, config.foliageDilationMaxRatio,
                                               dilateOffsets, dilateTable);
                const size_t clusterOffset = pending.size();
                clusterize(pending, pendingIndices, opts, mesh, simplified.data(), simplified.size(), refined);
                for (size_t j = clusterOffset; j < pending.size(); ++j)
                    pending[j].bounds = bounds;
                continue;
            }

            if (allowConsolidate && tryConsolidate())
                continue;

            bounds.error = FLT_MAX;
            emitGroup(clodGroup{depth, bounds}, group, groupSize, clusterIndices, mesh);
        }

        if (vertices.size() != prevVertCount)
        {
            remap.resize(vertices.size());
            meshopt_generatePositionRemap(remap.data(), vertices.front().position.data(), vertices.size(),
                                          sizeof(RawVertex));
            locks.resize(vertices.size(), 0u);
            dilateOffsets.resize(vertices.size() * 4, 0.f);
            mesh.vertex_positions = vertices.front().position.data();
            mesh.vertex_attributes = attributes.front().data();
            mesh.vertex_lock = baseLocks.data();
            mesh.vertex_count = vertices.size();
        }
        clusters.swap(pending);
        clusterIndices.swap(pendingIndices);
        ++depth;
    }

    if (clusters.size() == 1u)
    {
        clodBounds rootBounds = clusters[0].bounds;
        const size_t rootTris = clusters[0].index_count / 3;
        bool emittedAssembly = false;
        if (allowAssembly && rootTris > config.foliageRootTriTarget)
        {
            merged.assign(clusterIndices.begin() + clusters[0].index_offset,
                          clusterIndices.begin() + clusters[0].index_offset + clusters[0].index_count);
            const auto cards = ExtractCards(vertices, merged, baseLocks, remap, mask, thrByte);
            std::vector<size_t> unlockedCards, lockedCards;
            size_t lockedTris = 0;
            double totalEff = 0.0;
            for (size_t ci = 0; ci < cards.size(); ++ci)
            {
                totalEff += cards[ci].effArea;
                if (cards[ci].locked)
                {
                    lockedCards.push_back(ci);
                    lockedTris += cards[ci].triStarts.size();
                }
                else
                {
                    unlockedCards.push_back(ci);
                }
            }
            const size_t unlockedBudget =
                config.foliageRootTriTarget > lockedTris ? size_t(config.foliageRootTriTarget) - lockedTris : 0u;
            std::vector<size_t> kept;
            if (unlockedBudget > 0u && !unlockedCards.empty())
            {
                kept = SelectNormalDiverseCards(cards, unlockedCards, unlockedCards.size(), unlockedBudget,
                                                std::min<size_t>(config.maxVertices, kMaxClusterVertices));
            }
            if (!kept.empty() || !lockedCards.empty())
            {
                double keptEff = 0.0;
                for (size_t ci : lockedCards) keptEff += cards[ci].effArea;
                for (size_t ci : kept) keptEff += cards[ci].effArea;
                const float maxAsmScale = std::min(1.8f, config.foliageCardScaleMax * 1.25f);
                const float rawScale = (totalEff > 1e-8 && keptEff > 1e-8)
                                           ? std::clamp(float(std::sqrt(totalEff / keptEff)), 1.0f, maxAsmScale)
                                           : 1.0f;
                const float scale = 1.0f + (rawScale - 1.0f) * bloomAtten;
                clodBounds asmBounds = rootBounds;
                const size_t savedVerts = vertices.size();
                EmitScaledCardTriangles(cards, kept, lockedCards, merged, scale, maxAsmScale, envLo, envHi,
                                        vertCumScale, vertices, attributes, packed, baseLocks, simplified, asmBounds);
                // Refresh mesh pointers immediately so emitGroup(prevRootId) never dereferences freed storage.
                mesh.vertex_positions = vertices.front().position.data();
                mesh.vertex_attributes = attributes.front().data();
                mesh.vertex_lock = baseLocks.data();
                mesh.vertex_count = vertices.size();
                if (simplified.size() / 3u > config.foliageRootTriTarget)
                {
                    struct ScoredTri
                    {
                        size_t base;
                        float score;
                    };
                    std::vector<unsigned> selected;
                    selected.reserve(size_t(config.foliageRootTriTarget) * 3u);
                    std::array<std::vector<ScoredTri>, 6> bins;
                    for (size_t base = 0; base + 2 < simplified.size(); base += 3)
                    {
                        const unsigned i0 = simplified[base + 0];
                        const unsigned i1 = simplified[base + 1];
                        const unsigned i2 = simplified[base + 2];
                        const bool hasLock =
                            ((baseLocks[i0] | baseLocks[i1] | baseLocks[i2]) & meshopt_SimplifyVertex_Lock) != 0u;
                        if (hasLock)
                        {
                            selected.push_back(i0);
                            selected.push_back(i1);
                            selected.push_back(i2);
                            continue;
                        }
                        const auto &v0 = vertices[i0];
                        const auto &v1 = vertices[i1];
                        const auto &v2 = vertices[i2];
                        const float triA = TriangleArea3D(v0, v1, v2);
                        const float cov = TriangleEffectiveAlphaCoverage(mask, v0.uv, v1.uv, v2.uv, thrByte);
                        const V3 avgN = unit({v0.normal[0] + v1.normal[0] + v2.normal[0],
                                              v0.normal[1] + v1.normal[1] + v2.normal[1],
                                              v0.normal[2] + v1.normal[2] + v2.normal[2]},
                                             {0.f, 0.f, 1.f});
                        bins[size_t(DominantNormalBin(avgN))].push_back({base, triA * std::max(cov, 0.05f)});
                    }
                    for (auto &bin : bins)
                        std::sort(bin.begin(), bin.end(), [](const ScoredTri &a, const ScoredTri &b) {
                            if (a.score != b.score) return a.score > b.score;
                            return a.base < b.base;
                        });
                    std::array<size_t, 6> cursor{};
                    bool progressed = true;
                    while (selected.size() / 3u < config.foliageRootTriTarget && progressed)
                    {
                        progressed = false;
                        for (size_t b = 0; b < 6 && selected.size() / 3u < config.foliageRootTriTarget; ++b)
                        {
                            if (cursor[b] < bins[b].size())
                            {
                                const size_t base = bins[b][cursor[b]++].base;
                                selected.push_back(simplified[base + 0]);
                                selected.push_back(simplified[base + 1]);
                                selected.push_back(simplified[base + 2]);
                                progressed = true;
                            }
                        }
                    }
                    simplified.swap(selected);
                }
                if (simplified.size() >= 3u && simplified.size() / 3u < rootTris)
                {
                    clodBounds prevBounds = rootBounds;
                    prevBounds.error = std::max(prevBounds.error, prevBounds.radius * 0.15f);
                    const int prevRootId = emitGroup(clodGroup{depth, prevBounds}, clusters.data(), 1u, clusterIndices, mesh);
                    Cluster asmCluster{};
                    asmCluster.index_offset = 0;
                    asmCluster.index_count = simplified.size();
                    asmCluster.refined = prevRootId;
                    asmBounds.error = FLT_MAX;
                    asmCluster.bounds = asmBounds;
                    emitGroup(clodGroup{depth + 1, asmBounds}, &asmCluster, 1u, simplified, mesh);
                    emittedAssembly = true;
                }
                else if (vertices.size() > savedVerts)
                {
                    vertices.resize(savedVerts);
                    attributes.resize(savedVerts);
                    packed.resize(savedVerts);
                    baseLocks.resize(savedVerts);
                    vertCumScale.resize(savedVerts);
                    mesh.vertex_positions = vertices.front().position.data();
                    mesh.vertex_attributes = attributes.front().data();
                    mesh.vertex_lock = baseLocks.data();
                    mesh.vertex_count = vertices.size();
                }
            }
        }
        if (!emittedAssembly)
        {
            rootBounds.error = FLT_MAX;
            emitGroup(clodGroup{depth, rootBounds}, clusters.data(), 1u, clusterIndices, mesh);
        }
    }
}

void appendSubmesh(SnanAsset &asset, const RawSubmeshInput &input, const DagBuildConfig &config,
                   std::span<const unsigned char> shared, const FoliageAlphaProvider *alphaProvider)
{
    std::vector<RawVertex> vertices;
    std::vector<unsigned> indices;
    prepare(input, vertices, indices);
    std::vector<std::array<float, 5>> attributes;
    attributes.reserve(vertices.size());
    // Every level uses the same attributes. Only positions can change during dilation.
    std::vector<SnanGpuVertex> packed;
    packed.reserve(vertices.size());
    for (const auto &v : vertices)
    {
        attributes.push_back({v.normal[0], v.normal[1], v.normal[2], v.uv[0], v.uv[1]});
        packed.push_back(pack(v));
    }

    const auto flags = input.material.flags;
    std::vector<unsigned char> locks;
    // Collapsing disconnected panes can remove entire lit windows at subpixel
    // geometric error. Keep small sets intact without pinning a whole facade.
    if ((flags & kMaterialFlagExternalGlow) && indices.size() <= 3 * 2 * kMaxClusterTriangles)
        locks.assign(vertices.size(), meshopt_SimplifyVertex_Lock);
    else if (!shared.empty())
    {
        // Preparation may split a corner for generated tangents, or weld wedges
        // together. Each resulting vertex has the position of its input corner.
        locks.resize(vertices.size());
        for (size_t i = 0; i < indices.size(); ++i)
            locks[indices[i]] = shared[input.indices[i]];
    }
    float weights[]{config.normalWeight, config.normalWeight, config.normalWeight, config.uvWeight,
                    config.uvWeight};
    clodMesh mesh{indices.data(),
                  indices.size(),
                  vertices.size(),
                  vertices.front().position.data(),
                  sizeof(RawVertex),
                  attributes.front().data(),
                  sizeof(attributes.front()),
                  locks.data(),
                  weights,
                  5,
                  0x1f};
    auto opts = clodDefaultConfig(config.maxTriangles);
    // Keep stalled partitions as terminal groups to preserve edge-collapse topology.
    opts.simplify_fallback_sloppy = false;
    opts.max_vertices = config.maxVertices;
    opts.partition_size = config.partitionSize;
    opts.simplify_ratio = config.simplifyRatio;
    opts.simplify_dilate_borders = config.foliageBorderDilation || (flags & kMaterialFlagFoliage);

    uint8_t clusterFlags = 0;
    if (flags & kMaterialFlagAlphaTest)
        clusterFlags |= kClusterFlagAlphaTest;
    if (flags & kMaterialFlagDoubleSided)
        clusterFlags |= kClusterFlagDoubleSided;
    if (flags & kMaterialFlagFoliage)
    {
        clusterFlags |= kClusterFlagFoliage;
        asset.flags |= kAssetFlagFoliage;
    }
    if (input.hasVertexColors || (flags & kMaterialFlagVertexColor))
        asset.flags |= kAssetFlagHasVertexColors;
    asset.flags |= kAssetFlagHasTangents;
    SnanSubmeshRecord record;
    record.materialIndex = narrow<uint16_t>(asset.materials.size());
    record.groupOffset = narrow<unsigned>(asset.groups.size());
    record.clusterOffset = narrow<unsigned>(asset.clusters.size());
    record.bvhNodeOffset = narrow<unsigned>(asset.bvhNodes.size());
    std::vector<clodGroup> hierarchyGroups;
    Box submeshBox;
    auto recordGroup = [&](clodGroup g, const clodCluster *first, size_t count, const clodMesh &m) -> int {
        const int globalId = narrow<int>(asset.groups.size());
        SnanGpuGroup group{};
        std::copy_n(g.simplified.center, 3, group.center);
        group.radius = g.simplified.radius;
        group.error = g.simplified.error;
        group.clusterOffset = narrow<unsigned>(asset.clusters.size());
        group.clusterCount = narrow<unsigned>(count);
        group.depth = narrow<uint8_t>(g.depth);
        record.levelCount = std::max(record.levelCount, group.depth + 1);
        for (const auto &c : std::span(first, count))
        {
            SnanGpuCluster dst{};
            dst.parentGroup = globalId;
            dst.refinedGroup = c.refined; // callback returns global ids directly
            if (c.refined >= 0)
                group.error = std::max(group.error, asset.groups[c.refined].error);
            dst.vertexOffset = narrow<unsigned>(asset.vertices.size());
            dst.triangleOffset = narrow<unsigned>(asset.packedTriangles.size());
            unsigned localVerts[kMaxClusterVertices];
            unsigned char localIndices[kMaxClusterTriangles * 3];
            auto vc = clodLocalIndices(localVerts, localIndices, c.indices, c.index_count);
            dst.packedCounts = PackClusterCounts(narrow<uint16_t>(vc), narrow<uint16_t>(c.index_count / 3));
            auto metaFlags = clusterFlags;
            if (g.simplified.error == FLT_MAX)
                metaFlags |= kClusterFlagTerminalRoot;
            dst.packedMeta = PackClusterMeta(static_cast<uint16_t>(record.materialIndex),
                                             static_cast<uint8_t>(group.depth), metaFlags);
            // Dilation changes mesh positions after this callback. Snapshot this level now.
            Box box;
            for (auto index : std::span(localVerts, vc))
            {
                const auto &v = vertices[index];
                asset.vertices.push_back(packed[index]);
                if (opts.simplify_dilate_borders)
                    std::copy_n(v.position.data(), 3, asset.vertices.back().pos);
                box.include(v.position.data());
            }
            box.store(dst.aabbMin, dst.aabbMax);
            submeshBox.include(dst.aabbMin);
            submeshBox.include(dst.aabbMax);
            for (size_t i = 0; i < c.index_count; i += 3)
                asset.packedTriangles.push_back(
                    PackTriangle(localIndices[i], localIndices[i + 1], localIndices[i + 2]));
            auto bounds = meshopt_computeClusterBounds(c.indices, c.index_count, m.vertex_positions,
                                                       m.vertex_count, m.vertex_positions_stride);
            auto sphere = meshopt_computeSphereBounds(asset.vertices[dst.vertexOffset].pos, vc,
                                                      sizeof(SnanGpuVertex), nullptr, 0);
            std::copy_n(sphere.center, 3, dst.center);
            dst.radius = sphere.radius;
            std::copy_n(bounds.cone_apex, 3, dst.coneApex);
            dst.packedCone = PackConeSnorm8(
                bounds.cone_axis_s8[0], bounds.cone_axis_s8[1], bounds.cone_axis_s8[2],
                flags & (kMaterialFlagDoubleSided | kMaterialFlagFoliage) ? 127 : bounds.cone_cutoff_s8);
            asset.clusters.push_back(dst);
        }
        g.simplified.error = group.error;
        hierarchyGroups.push_back(g);
        asset.groups.push_back(group);
        return globalId;
    };

    const bool isMaskedFoliage = (flags & (kMaterialFlagFoliage | kMaterialFlagAlphaTest)) ==
                                     (kMaterialFlagFoliage | kMaterialFlagAlphaTest) &&
                                 (flags & kMaterialFlagAlphaBlend) == 0u;
    const FoliageAlphaMask *mask =
        (isMaskedFoliage && (config.foliageLodMode != FoliageLodMode::None || config.foliageTrimEmptyCards) &&
         alphaProvider && alphaProvider->lookup)
            ? alphaProvider->lookup(input.material.diffusePath, alphaProvider->userData)
            : nullptr;
    const uint8_t thrByte = static_cast<uint8_t>(std::clamp(input.material.alphaThreshold * 255.f + 0.5f, 0.f, 255.f));
    if (isMaskedFoliage && config.foliageTrimEmptyCards && mask && !mask->mips.empty())
    {
        std::vector<unsigned> trimmed;
        trimmed.reserve(indices.size());
        for (size_t i = 0; i < indices.size(); i += 3)
        {
            if (TriangleMaxAlpha(mask, vertices[indices[i]].uv, vertices[indices[i + 1]].uv,
                                 vertices[indices[i + 2]].uv, thrByte) >= thrByte)
            {
                trimmed.push_back(indices[i]);
                trimmed.push_back(indices[i + 1]);
                trimmed.push_back(indices[i + 2]);
            }
        }
        if (!trimmed.empty())
        {
            indices.swap(trimmed);
            mesh.indices = indices.data();
            mesh.index_count = indices.size();
        }
    }
    if (isMaskedFoliage && config.foliageLodMode != FoliageLodMode::None)
    {
        const float bloomRatio = ComputeBloomRatio(mask, thrByte);
        const float bloomAtten = bloomRatio > 1.15f ? std::clamp(1.0f / std::sqrt(bloomRatio), 0.35f, 1.0f) : 1.0f;
        if (locks.empty())
            locks.assign(vertices.size(), 0u);
        auto emitAdapter = [&](clodGroup g, const clod::Cluster *grp, size_t cnt,
                               const std::vector<unsigned> &cIndices, const clodMesh &m) -> int {
            clodCluster stack[32];
            std::vector<clodCluster> heap;
            clodCluster *outClusters = cnt <= 32 ? stack : (heap.resize(cnt), heap.data());
            for (size_t i = 0; i < cnt; ++i)
            {
                outClusters[i].refined = grp[i].refined;
                outClusters[i].bounds = grp[i].bounds;
                outClusters[i].indices = cIndices.data() + grp[i].index_offset;
                outClusters[i].index_count = grp[i].index_count;
                outClusters[i].vertex_count = grp[i].vertices;
            }
            return recordGroup(g, outClusters, cnt, m);
        };
        BuildFoliageDag(opts, config, vertices, attributes, packed, indices, locks, mask, thrByte, bloomAtten, emitAdapter);
    }
    else
    {
        clodBuild(opts, mesh, [&](clodGroup g, const clodCluster *first, size_t count) {
            return recordGroup(g, first, count, mesh);
        });
    }

    record.groupCount = narrow<unsigned>(hierarchyGroups.size());
    record.clusterCount = narrow<unsigned>(asset.clusters.size() - record.clusterOffset);
    if (!record.groupCount)
        throw std::runtime_error("No meshlets produced for " + input.name);
    constexpr size_t width = 4;
    std::vector<clodNode> nodes(clodBuildHierarchyBound(record.groupCount, width, record.levelCount));
    nodes.resize(
        clodBuildHierarchy(nodes.data(), hierarchyGroups.data(), record.groupCount, width, record.levelCount));
    record.bvhNodeCount = narrow<unsigned>(nodes.size());
    for (const auto &node : nodes)
    {
        SnanGpuBvhNode dst{};
        std::copy_n(node.bounds.center, 3, dst.center);
        dst.radius = node.bounds.radius;
        dst.error = node.bounds.error;
        dst.groupIndex = node.group < 0 ? -1 : narrow<int>(size_t(record.groupOffset) + node.group);
        dst.childCount = node.child_count;
        if (dst.childCount)
            dst.childOffset = narrow<unsigned>(size_t(record.bvhNodeOffset) + node.child_offset);
        asset.bvhNodes.push_back(dst);
    }
    submeshBox.store(record.aabbMin, record.aabbMax);
    asset.submeshes.push_back(record);
    asset.materials.push_back(input.material);
}
} // namespace

bool BuildSnanAsset(const std::vector<RawSubmeshInput> &submeshes, const DagBuildConfig &config,
                    SnanAsset &outAsset, std::string *outError, const FoliageAlphaProvider *alphaProvider)
{
    try
    {
        if (submeshes.empty())
            throw std::invalid_argument("Asset has no submeshes");
        if (config.maxVertices < 3 || config.maxVertices > kMaxClusterVertices || config.maxTriangles < 4 ||
            config.maxTriangles > kMaxClusterTriangles || !config.partitionSize ||
            !(config.simplifyRatio > 0 && config.simplifyRatio < 1) || !std::isfinite(config.normalWeight) ||
            !std::isfinite(config.uvWeight) || config.normalWeight < 0 || config.uvWeight < 0 ||
            !std::isfinite(config.foliageDilationMaxRatio) || config.foliageDilationMaxRatio < 0 ||
            !std::isfinite(config.foliageCardScaleMax) || config.foliageCardScaleMax < 1.f ||
            config.foliageRootTriTarget < 2u)
            throw std::invalid_argument("Invalid DAG build configuration");
        SnanAsset result;
        Box box;
        size_t vertexCount = 0, triangleCount = 0;
        for (const auto &input : submeshes)
        {
            vertexCount += input.vertices.size();
            triangleCount += input.indices.size() / 3;
        }
        // At the default simplification ratio the coarser levels add roughly one
        // more copy of the source geometry. The actual count depends on the cuts.
        result.vertices.reserve(std::min(vertexCount, triangleCount * 3) * 2);
        result.packedTriangles.reserve(triangleCount * 2);
        const auto locks = sharedPositions(submeshes, vertexCount);
        std::span shared(locks);
        for (const auto &input : submeshes)
        {
            const auto count = shared.empty() ? 0 : input.vertices.size();
            appendSubmesh(result, input, config, shared.first(count), alphaProvider);
            shared = shared.subspan(count);
            box.include(result.submeshes.back().aabbMin);
            box.include(result.submeshes.back().aabbMax);
        }
        box.store(result.aabbMin, result.aabbMax);
        auto bounds = meshopt_computeSphereBounds(result.vertices.front().pos, result.vertices.size(),
                                                  sizeof(SnanGpuVertex), nullptr, 0);
        std::copy_n(bounds.center, 3, result.boundingSphere);
        result.boundingSphere[3] = bounds.radius;
        auto validation = ValidateSnanAsset(result);
        if (!validation.ok)
            throw std::runtime_error(validation.error);
        outAsset = std::move(result);
        return true;
    }
    catch (const std::exception &e)
    {
        if (outError)
            *outError = e.what();
        return false;
    }
}
} // namespace snan
