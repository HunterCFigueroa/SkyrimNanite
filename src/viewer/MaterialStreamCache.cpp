#include "viewer/MaterialStreamCache.h"
#include "pipeline/CityDiffuse.h"
#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>
#include <format>
#include <limits>

namespace snan::viewer {
namespace {

using Microsoft::WRL::ComPtr;

static_assert(kStreamMatSlots == 8192u);
static_assert(kStreamMatBanks == 32u);
static_assert(kStreamMatDemandWords == kStreamMatSlots * kStreamMatStripes);
static_assert(25u + kStreamMatBanks <= D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT);
static_assert(kStreamMatKeySliceMask == 0x07FFu);

constexpr std::uint32_t kInvalidBank = kStreamMatBanks;
constexpr std::uint32_t kMaxOutstandingReads = 64u;
constexpr std::uint64_t kMaxReadyQueueBytes = 64ull << 20;
constexpr std::uint32_t kMaxEvictionsPerPayload = 4u;
constexpr std::uint64_t kTargetBankBytes = 4ull << 20;
constexpr std::uint64_t kMaxSlicesPerBank = 256ull;
constexpr std::uint32_t kMinDemoteDim = 256u;
constexpr std::uint32_t kMinTopFloorDim = 64u;
constexpr std::uint32_t kMaxTextureDim = 16384u;

[[nodiscard]] bool IsSupportedFormat(DXGI_FORMAT format) noexcept {
    switch (format) {
    case DXGI_FORMAT_BC1_UNORM:
    case DXGI_FORMAT_BC2_UNORM:
    case DXGI_FORMAT_BC3_UNORM:
    case DXGI_FORMAT_BC4_UNORM:
    case DXGI_FORMAT_BC5_UNORM:
    case DXGI_FORMAT_BC5_SNORM:
    case DXGI_FORMAT_BC7_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8X8_UNORM:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] bool IsBlockCompressed(DXGI_FORMAT format) noexcept {
    switch (format) {
    case DXGI_FORMAT_BC1_UNORM:
    case DXGI_FORMAT_BC2_UNORM:
    case DXGI_FORMAT_BC3_UNORM:
    case DXGI_FORMAT_BC4_UNORM:
    case DXGI_FORMAT_BC5_UNORM:
    case DXGI_FORMAT_BC5_SNORM:
    case DXGI_FORMAT_BC7_UNORM:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] std::uint64_t ComputeDdsMipPitch(DXGI_FORMAT format, UINT width) noexcept {
    if (width == 0u || !IsSupportedFormat(format)) {
        return 0ull;
    }
    if (!IsBlockCompressed(format)) {
        return static_cast<std::uint64_t>(width) * 4ull;
    }
    const std::uint64_t blockBytes =
        (format == DXGI_FORMAT_BC1_UNORM || format == DXGI_FORMAT_BC4_UNORM) ? 8ull : 16ull;
    const std::uint64_t blocksX = (static_cast<std::uint64_t>(width) + 3ull) / 4ull;
    return blocksX * blockBytes;
}

[[nodiscard]] std::uint32_t ReadU32(std::span<const std::uint8_t> bytes, std::size_t offset) noexcept {
    std::uint32_t value = 0u;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

[[nodiscard]] std::uint32_t PackStreamKey(std::uint32_t bankIdx, std::uint32_t slice, bool isSnorm) noexcept {
    return ((bankIdx + 1u) << 16u) |
           (slice & kStreamMatKeySliceMask) |
           (isSnorm ? kStreamMatKeySnormFlag : 0u);
}

[[nodiscard]] bool IsEligibleDdsPath(const std::string& path) noexcept {
    return path.starts_with("textures\\") && path.ends_with(".dds");
}

void SetError(std::string* outError, const std::string& message) {
    if (outError != nullptr) {
        *outError = message;
    }
}

} // namespace

std::uint32_t ComputeMaterialBankSliceCapacity(
    std::uint64_t sliceBytes,
    std::uint64_t remainingBudget,
    std::uint64_t totalBudget,
    bool singleSliceOnly,
    std::uint32_t maxSlicesOverride) noexcept {
    if (sliceBytes == 0ull || remainingBudget < sliceBytes) {
        return 0u;
    }
    if (singleSliceOnly) {
        return 1u;
    }
    const std::uint64_t perBankShare = (totalBudget + kStreamMatBanks - 1ull) / kStreamMatBanks;
    const std::uint64_t perBankRounded = ((perBankShare + sliceBytes - 1ull) / sliceBytes) * sliceBytes;
    const std::uint64_t capQuarter = std::max(sliceBytes, totalBudget / 4ull);
    const std::uint64_t targetBytes = std::max(sliceBytes, std::min(capQuarter, std::max(kTargetBankBytes, perBankRounded)));
    const std::uint64_t maxSlices = (maxSlicesOverride > 0u)
                                        ? std::min<std::uint64_t>(kMaxSlicesPerBank, maxSlicesOverride)
                                        : kMaxSlicesPerBank;
    const std::uint64_t desired = std::clamp<std::uint64_t>(targetBytes / sliceBytes, 1ull, maxSlices);
    const std::uint64_t affordable = remainingBudget / sliceBytes;
    const std::uint64_t maxRepresentable = static_cast<std::uint64_t>(kStreamMatKeySliceMask) + 1ull;
    return static_cast<std::uint32_t>(std::min({desired, affordable, maxRepresentable}));
}

std::uint64_t ComputeDdsMipBytes(DXGI_FORMAT format, UINT width, UINT height) noexcept {
    if (width == 0u || height == 0u || !IsSupportedFormat(format)) {
        return 0ull;
    }
    const std::uint64_t rowPitch = ComputeDdsMipPitch(format, width);
    if (rowPitch == 0ull) {
        return 0ull;
    }
    const std::uint64_t rows = IsBlockCompressed(format)
                                   ? (static_cast<std::uint64_t>(height) + 3ull) / 4ull
                                   : static_cast<std::uint64_t>(height);
    if (rows > (std::numeric_limits<std::uint64_t>::max)() / rowPitch) {
        return 0ull;
    }
    return rowPitch * rows;
}

std::uint64_t ComputeDdsMipChainBytes(DXGI_FORMAT format, UINT width, UINT height, UINT levels) noexcept {
    if (width == 0u || height == 0u || levels == 0u || !IsSupportedFormat(format)) {
        return 0ull;
    }
    const UINT maxDim = std::max(width, height);
    const UINT maxLevels = static_cast<UINT>(std::bit_width(maxDim));
    if (levels > maxLevels) {
        return 0ull;
    }
    std::uint64_t total = 0ull;
    UINT w = width;
    UINT h = height;
    for (UINT l = 0u; l < levels; ++l) {
        const std::uint64_t mipBytes = ComputeDdsMipBytes(format, w, h);
        if (mipBytes == 0ull || total > (std::numeric_limits<std::uint64_t>::max)() - mipBytes) {
            return 0ull;
        }
        total += mipBytes;
        w = std::max(1u, w / 2u);
        h = std::max(1u, h / 2u);
    }
    return total;
}

MaterialMipPlan ParseDdsMipPlan(
    std::span<const std::uint8_t> header,
    std::uint64_t fileSize,
    UINT requestedDim) noexcept {
    MaterialMipPlan plan{};
    if (requestedDim == 0u || header.size() < 128u) {
        return plan;
    }
    if (ReadU32(header, 0u) != 0x20534444u || // "DDS "
        ReadU32(header, 4u) != 124u ||
        ReadU32(header, 76u) != 32u ||
        (ReadU32(header, 112u) & 0x0020fe00u) != 0u ||
        ReadU32(header, 24u) > 1u) {
        return plan;
    }

    const UINT fullHeight = ReadU32(header, 12u);
    const UINT fullWidth = ReadU32(header, 16u);
    const UINT fullLevels = std::max(1u, ReadU32(header, 28u));
    if (fullWidth == 0u || fullHeight == 0u || std::max(fullWidth, fullHeight) > kMaxTextureDim) {
        return plan;
    }
    const UINT maxLevels = static_cast<UINT>(std::bit_width(std::max(fullWidth, fullHeight)));
    if (fullLevels > maxLevels) {
        return plan;
    }

    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    std::uint64_t fileOffset = 128ull;
    const std::uint32_t pfFlags = ReadU32(header, 80u);
    if ((pfFlags & 4u) != 0u) {
        switch (ReadU32(header, 84u)) {
        case 0x31545844u: format = DXGI_FORMAT_BC1_UNORM; break; // DXT1
        case 0x33545844u: format = DXGI_FORMAT_BC2_UNORM; break; // DXT3
        case 0x35545844u: format = DXGI_FORMAT_BC3_UNORM; break; // DXT5
        case 0x31495441u:
        case 0x55344342u: format = DXGI_FORMAT_BC4_UNORM; break; // ATI1 / BC4U
        case 0x32495441u:
        case 0x55354342u: format = DXGI_FORMAT_BC5_UNORM; break; // ATI2 / BC5U
        case 0x53354342u: format = DXGI_FORMAT_BC5_SNORM; break; // BC5S
        case 0x30315844u: {                                      // DX10
            if (header.size() < 148u ||
                ReadU32(header, 132u) != 3u ||
                (ReadU32(header, 136u) & 4u) != 0u ||
                ReadU32(header, 140u) != 1u) {
                return plan;
            }
            fileOffset = 148ull;
            const auto dxgiFormat = static_cast<DXGI_FORMAT>(ReadU32(header, 128u));
            switch (dxgiFormat) {
            case DXGI_FORMAT_BC1_UNORM_SRGB: format = DXGI_FORMAT_BC1_UNORM; break;
            case DXGI_FORMAT_BC2_UNORM_SRGB: format = DXGI_FORMAT_BC2_UNORM; break;
            case DXGI_FORMAT_BC3_UNORM_SRGB: format = DXGI_FORMAT_BC3_UNORM; break;
            case DXGI_FORMAT_BC7_UNORM_SRGB: format = DXGI_FORMAT_BC7_UNORM; break;
            case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: format = DXGI_FORMAT_R8G8B8A8_UNORM; break;
            case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: format = DXGI_FORMAT_B8G8R8A8_UNORM; break;
            case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: format = DXGI_FORMAT_B8G8R8X8_UNORM; break;
            case DXGI_FORMAT_BC1_UNORM:
            case DXGI_FORMAT_BC2_UNORM:
            case DXGI_FORMAT_BC3_UNORM:
            case DXGI_FORMAT_BC4_UNORM:
            case DXGI_FORMAT_BC5_UNORM:
            case DXGI_FORMAT_BC5_SNORM:
            case DXGI_FORMAT_BC7_UNORM:
            case DXGI_FORMAT_R8G8B8A8_UNORM:
            case DXGI_FORMAT_B8G8R8A8_UNORM:
            case DXGI_FORMAT_B8G8R8X8_UNORM:
                format = dxgiFormat;
                break;
            default:
                return plan;
            }
            break;
        }
        default:
            return plan;
        }
    } else if ((pfFlags & 0x40u) != 0u && ReadU32(header, 88u) == 32u && ReadU32(header, 96u) == 0xff00u) {
        const std::uint32_t rMask = ReadU32(header, 92u);
        const std::uint32_t bMask = ReadU32(header, 100u);
        const std::uint32_t aMask = ReadU32(header, 104u);
        if (rMask == 0xffu && bMask == 0xff0000u && aMask == 0xff000000u) {
            format = DXGI_FORMAT_R8G8B8A8_UNORM;
        } else if (rMask == 0xff0000u && bMask == 0xffu && (aMask == 0u || aMask == 0xff000000u)) {
            format = (aMask != 0u) ? DXGI_FORMAT_B8G8R8A8_UNORM : DXGI_FORMAT_B8G8R8X8_UNORM;
        } else {
            return plan;
        }
    } else {
        return plan;
    }

    const UINT block = IsBlockCompressed(format) ? 4u : 1u;
    if ((fullWidth % block) != 0u || (fullHeight % block) != 0u) {
        return plan;
    }

    const UINT targetFloor = std::max(kMinTopFloorDim, requestedDim);
    UINT topWidth = fullWidth;
    UINT topHeight = fullHeight;
    UINT topLevels = fullLevels;
    while (topLevels > 1u) {
        const UINT nextW = std::max(1u, topWidth / 2u);
        const UINT nextH = std::max(1u, topHeight / 2u);
        if (std::min(nextW, nextH) < targetFloor || (nextW % block) != 0u || (nextH % block) != 0u) {
            break;
        }
        const std::uint64_t skipBytes = ComputeDdsMipBytes(format, topWidth, topHeight);
        if (skipBytes == 0ull || fileOffset > (std::numeric_limits<std::uint64_t>::max)() - skipBytes) {
            return plan;
        }
        fileOffset += skipBytes;
        topWidth = nextW;
        topHeight = nextH;
        --topLevels;
    }

    if (topWidth == 0u || topHeight == 0u || topLevels == 0u) {
        return plan;
    }
    const std::uint64_t payloadBytes = ComputeDdsMipChainBytes(format, topWidth, topHeight, topLevels);
    if (payloadBytes == 0ull || fileOffset > fileSize || payloadBytes > fileSize - fileOffset) {
        return plan;
    }

    plan.format = format;
    plan.fullWidth = fullWidth;
    plan.fullHeight = fullHeight;
    plan.fullLevels = fullLevels;
    plan.topWidth = topWidth;
    plan.topHeight = topHeight;
    plan.topLevels = topLevels;
    plan.fileOffset = fileOffset;
    plan.payloadBytes = payloadBytes;
    plan.isSnorm = (format == DXGI_FORMAT_BC5_SNORM);
    plan.valid = true;
    return plan;
}

MaterialStreamCache::MaterialStreamCache()
    : m_resident(kStreamMatSlots),
      m_cpuKeys(kStreamMatSlots, 0u),
      m_latestDemand(kStreamMatSlots, 0u),
      m_inFlight(kStreamMatSlots, 0u),
      m_inFlightDim(kStreamMatSlots, 0u),
      m_denials(kStreamMatSlots) {}

MaterialStreamCache::~MaterialStreamCache() {
    Shutdown();
}

bool MaterialStreamCache::Initialize(
    ID3D11Device* device,
    std::uint64_t poolBudgetBytes,
    std::uint64_t uploadBudgetBytesPerFrame,
    std::string* outError) {
    Shutdown();
    if (device == nullptr) {
        SetError(outError, "MaterialStreamCache::Initialize received null ID3D11Device");
        return false;
    }

    m_device = device;
    m_poolBudgetBytes = poolBudgetBytes;
    m_uploadBudgetBytesPerFrame = uploadBudgetBytesPerFrame;
    m_shrinkingBudget = false;
    {
        std::lock_guard lock(m_workMutex);
        m_workerPoolBudgetBytes = poolBudgetBytes;
    }

    // Lookup buffer: Buffer<uint> of kStreamMatSlots elements, initialized to 0.
    {
        std::vector<std::uint32_t> zeros(kStreamMatSlots, 0u);
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = static_cast<UINT>(zeros.size() * sizeof(std::uint32_t));
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA init{};
        init.pSysMem = zeros.data();
        const HRESULT hr = device->CreateBuffer(&desc, &init, m_keysBuffer.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            SetError(outError, std::format("Create keys buffer failed (0x{:08X})", static_cast<UINT>(hr)));
            Shutdown();
            return false;
        }
        D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
        srvDesc.Format = DXGI_FORMAT_R32_UINT;
        srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        srvDesc.Buffer.FirstElement = 0u;
        srvDesc.Buffer.NumElements = kStreamMatSlots;
        const HRESULT srvHr = device->CreateShaderResourceView(
            m_keysBuffer.Get(), &srvDesc, m_keysSrv.ReleaseAndGetAddressOf());
        if (FAILED(srvHr)) {
            SetError(outError, std::format("Create keys SRV failed (0x{:08X})", static_cast<UINT>(srvHr)));
            Shutdown();
            return false;
        }
    }

    // Demand feedback buffer: RWBuffer<uint> of kStreamMatDemandWords elements, initialized to 0.
    {
        std::vector<std::uint32_t> zeros(kStreamMatDemandWords, 0u);
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = static_cast<UINT>(zeros.size() * sizeof(std::uint32_t));
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        D3D11_SUBRESOURCE_DATA init{};
        init.pSysMem = zeros.data();
        const HRESULT hr = device->CreateBuffer(&desc, &init, m_demandBuffer.ReleaseAndGetAddressOf());
        if (FAILED(hr)) {
            SetError(outError, std::format("Create demand buffer failed (0x{:08X})", static_cast<UINT>(hr)));
            Shutdown();
            return false;
        }
        D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
        uavDesc.Format = DXGI_FORMAT_R32_UINT;
        uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
        uavDesc.Buffer.FirstElement = 0u;
        uavDesc.Buffer.NumElements = kStreamMatDemandWords;
        const HRESULT uavHr = device->CreateUnorderedAccessView(
            m_demandBuffer.Get(), &uavDesc, m_demandUav.ReleaseAndGetAddressOf());
        if (FAILED(uavHr)) {
            SetError(outError, std::format("Create demand UAV failed (0x{:08X})", static_cast<UINT>(uavHr)));
            Shutdown();
            return false;
        }
    }

    // Staging ring for asynchronous non-blocking demand readback.
    {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = kStreamMatDemandWords * static_cast<UINT>(sizeof(std::uint32_t));
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0u;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (std::uint32_t i = 0u; i < kStreamMatStagingRing; ++i) {
            m_staging[i] = {};
            const HRESULT hr = device->CreateBuffer(&desc, nullptr, m_staging[i].buffer.ReleaseAndGetAddressOf());
            if (FAILED(hr)) {
                SetError(outError, std::format("Create staging buffer {} failed (0x{:08X})", i, static_cast<UINT>(hr)));
                Shutdown();
                return false;
            }
        }
    }

    m_initialized = true;
    m_keysDirty = false;
    m_readCursor = 0ull;
    m_writeCursor = 0ull;
    m_currentFrame = 0ull;
    m_lastFeedbackFrame = 0ull;
    try {
        StartWorker();
    } catch (const std::exception& e) {
        SetError(outError, std::format("Start material stream worker failed: {}", e.what()));
        Shutdown();
        return false;
    }
    return true;
}

void MaterialStreamCache::Shutdown() noexcept {
    StopWorker();
    {
        std::lock_guard lock(m_workMutex);
        ++m_epoch;
        m_pendingJobs.clear();
        m_readyQueue.clear();
        m_readyQueueBytes = 0ull;
        m_catalog.reset();
        m_loader = {};
        m_hasCatalog.store(false, std::memory_order_release);
    }

    ResetResidencyAndStateLocked();

    for (StagingSlot& slot : m_staging) {
        slot.buffer.Reset();
        slot.frameIndex = 0ull;
        slot.pending = false;
    }
    m_demandUav.Reset();
    m_demandBuffer.Reset();
    m_keysSrv.Reset();
    m_keysBuffer.Reset();
    m_device.Reset();

    m_initialized = false;
    m_keysDirty = false;
    m_shrinkingBudget = false;
    m_readCursor = 0ull;
    m_writeCursor = 0ull;
    m_currentFrame = 0ull;
    m_lastFeedbackFrame = 0ull;
    m_uploadedBytesThisFrame = 0ull;
}

void MaterialStreamCache::SetBudgets(
    std::uint64_t poolBudgetBytes,
    std::uint64_t uploadBudgetBytesPerFrame) noexcept {
    const bool expanded = (poolBudgetBytes > m_poolBudgetBytes);
    const bool shrunk = (poolBudgetBytes < m_poolBudgetBytes && m_bankAllocatedBytes > poolBudgetBytes);
    m_poolBudgetBytes = poolBudgetBytes;
    m_uploadBudgetBytesPerFrame = uploadBudgetBytesPerFrame;
    if (shrunk) {
        m_shrinkingBudget = true;
    } else if (m_bankAllocatedBytes <= m_poolBudgetBytes) {
        m_shrinkingBudget = false;
    }
    {
        std::lock_guard lock(m_workMutex);
        m_workerPoolBudgetBytes = poolBudgetBytes;
    }
    if (expanded) {
        WakeBudgetDeniedKeys();
    }
}

void MaterialStreamCache::SetFallbackDims(UINT diffuseDim, UINT normalDim) noexcept {
    m_diffuseFallbackDim.store(std::max(1u, diffuseDim), std::memory_order_release);
    m_normalFallbackDim.store(std::max(1u, normalDim), std::memory_order_release);
}

void MaterialStreamCache::SetCatalog(
    std::shared_ptr<const PhotoCatalog> catalog,
    MaterialSourceLoader loader) {
    {
        std::lock_guard lock(m_workMutex);
        ++m_epoch;
        m_pendingJobs.clear();
        m_readyQueue.clear();
        m_readyQueueBytes = 0ull;
        m_catalog = std::move(catalog);
        m_loader = std::move(loader);
        const bool validCatalog = (m_catalog != nullptr && m_loader && !m_catalog->paths.empty());
        m_hasCatalog.store(validCatalog, std::memory_order_release);
    }
    ResetResidencyAndStateLocked();
    m_keysDirty = true;
}

void MaterialStreamCache::ClearCatalog() noexcept {
    {
        std::lock_guard lock(m_workMutex);
        ++m_epoch;
        m_pendingJobs.clear();
        m_readyQueue.clear();
        m_readyQueueBytes = 0ull;
        m_catalog.reset();
        m_loader = {};
        m_hasCatalog.store(false, std::memory_order_release);
    }
    ResetResidencyAndStateLocked();
    m_keysDirty = true;
}

bool MaterialStreamCache::HasCatalog() const noexcept {
    return m_hasCatalog.load(std::memory_order_acquire);
}

bool MaterialStreamCache::IsReady() const noexcept {
    return m_initialized;
}

std::uint64_t MaterialStreamCache::BankAllocatedBytes() const noexcept {
    return m_bankAllocatedBytes;
}

MaterialStreamStats MaterialStreamCache::Stats() const noexcept {
    MaterialStreamStats stats{};
    stats.enabled = m_initialized;
    stats.hasCatalog = HasCatalog();
    stats.bankAllocatedBytes = m_bankAllocatedBytes;
    stats.residentPayloadBytes = m_residentPayloadBytes;
    stats.poolBudgetBytes = m_poolBudgetBytes;
    stats.uploadBudgetBytesPerFrame = m_uploadBudgetBytesPerFrame;
    stats.uploadedBytesTotal = m_uploadedBytesTotal;
    stats.uploadedBytesThisFrame = m_uploadedBytesThisFrame;
    stats.readBytesTotal = m_readBytesTotal;
    stats.readErrorsTotal = m_readErrorsTotal;
    stats.streamedInTotal = m_streamedInTotal;
    stats.evictedTotal = m_evictedTotal;
    stats.demotedMip0Total = m_demotedMip0Total;
    stats.banksReleasedTotal = m_banksReleasedTotal;
    stats.feedbackReadbacks = m_feedbackReadbacks;
    stats.feedbackDropped = m_feedbackDropped;

    for (std::uint32_t key = 0u; key < kStreamMatSlots; ++key) {
        if (m_resident[key].live) {
            ++stats.residentKeys;
            if (key < pipeline::kMaxAtlasSlices) {
                ++stats.residentDiffuseKeys;
            } else {
                ++stats.residentNormalKeys;
            }
        }
        if (m_denials[key].reason != DenialReason::None) {
            ++stats.deniedKeys;
        }
    }
    for (const Bank& bank : m_banks) {
        if (bank.live) {
            ++stats.activeBanks;
            stats.quarantinedSlices += static_cast<std::uint32_t>(bank.quarantine.size());
        }
    }

    {
        std::lock_guard lock(m_workMutex);
        stats.pendingReads = static_cast<std::uint32_t>(m_pendingJobs.size() + m_activeWorkerJobs);
        stats.readyPayloads = static_cast<std::uint32_t>(m_readyQueue.size());
    }
    return stats;
}

bool MaterialStreamCache::ValidateInvariants(std::string* outReason) const {
    if (m_cpuKeys.size() != kStreamMatSlots || m_resident.size() != kStreamMatSlots) {
        SetError(outReason, "Slot arrays have unexpected size");
        return false;
    }
    std::uint64_t pendingEmptyBankBytes = 0ull;
    for (const Bank& bank : m_banks) {
        if (bank.live && bank.usedCount == 0u && !bank.quarantine.empty()) {
            pendingEmptyBankBytes += bank.allocatedBytes;
        }
    }
    const std::uint64_t allowedBudget = m_shrinkingBudget
                                            ? (m_poolBudgetBytes + pendingEmptyBankBytes)
                                            : m_poolBudgetBytes;
    if (m_bankAllocatedBytes > allowedBudget) {
        SetError(outReason, std::format("bankAllocatedBytes ({}) exceeds allowed budget ({})",
                                        m_bankAllocatedBytes, allowedBudget));
        return false;
    }

    std::uint64_t sumBankAllocated = 0ull;
    std::array<std::vector<std::uint8_t>, kStreamMatBanks> seen{};
    std::array<std::uint32_t, kStreamMatBanks> liveSlicesPerBank{};

    for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
        const Bank& bank = m_banks[b];
        if (!bank.live) {
            if (bank.allocatedBytes != 0ull || bank.usedCount != 0u ||
                !bank.freeSlices.empty() || !bank.quarantine.empty() ||
                bank.texture != nullptr || bank.srv != nullptr) {
                SetError(outReason, std::format("Dead bank {} holds residual state", b));
                return false;
            }
            continue;
        }
        if (bank.texture == nullptr || bank.srv == nullptr) {
            SetError(outReason, std::format("Live bank {} is missing D3D11 resource or SRV", b));
            return false;
        }
        if (bank.sliceCapacity == 0u || bank.sliceCapacity > (kStreamMatKeySliceMask + 1u)) {
            SetError(outReason, std::format("Live bank {} has invalid sliceCapacity {}", b, bank.sliceCapacity));
            return false;
        }
        const std::uint64_t expectedSliceBytes =
            ComputeDdsMipChainBytes(bank.key.format, bank.key.width, bank.key.height, bank.key.levels);
        if (expectedSliceBytes == 0ull || bank.sliceBytes != expectedSliceBytes) {
            SetError(outReason, std::format("Live bank {} sliceBytes mismatch ({} vs {})",
                                            b, bank.sliceBytes, expectedSliceBytes));
            return false;
        }
        const std::uint64_t expectedAlloc = static_cast<std::uint64_t>(bank.sliceCapacity) * bank.sliceBytes;
        if (bank.allocatedBytes != expectedAlloc) {
            SetError(outReason, std::format("Live bank {} allocatedBytes mismatch ({} vs {})",
                                            b, bank.allocatedBytes, expectedAlloc));
            return false;
        }
        sumBankAllocated += bank.allocatedBytes;
        seen[b].assign(bank.sliceCapacity, 0u);
    }

    if (sumBankAllocated != m_bankAllocatedBytes) {
        SetError(outReason, std::format("m_bankAllocatedBytes ({}) != sum of live banks ({})",
                                        m_bankAllocatedBytes, sumBankAllocated));
        return false;
    }

    std::uint64_t sumResidentPayload = 0ull;
    for (std::uint32_t key = 0u; key < kStreamMatSlots; ++key) {
        const ResidentEntry& entry = m_resident[key];
        if (!entry.live) {
            if (m_cpuKeys[key] != 0u) {
                SetError(outReason, std::format("Dead key {} has non-zero cpuKey 0x{:08X}", key, m_cpuKeys[key]));
                return false;
            }
            continue;
        }
        if (entry.bankIdx >= kStreamMatBanks || !m_banks[entry.bankIdx].live) {
            SetError(outReason, std::format("Resident key {} references invalid bank {}", key, entry.bankIdx));
            return false;
        }
        const Bank& bank = m_banks[entry.bankIdx];
        if (entry.slice >= bank.sliceCapacity) {
            SetError(outReason, std::format("Resident key {} slice {} >= capacity {}",
                                            key, entry.slice, bank.sliceCapacity));
            return false;
        }
        const std::uint32_t expectedPacked = PackStreamKey(entry.bankIdx, entry.slice, entry.isSnorm);
        if (m_cpuKeys[key] != expectedPacked) {
            SetError(outReason, std::format("Resident key {} cpuKey mismatch (0x{:08X} vs 0x{:08X})",
                                            key, m_cpuKeys[key], expectedPacked));
            return false;
        }
        if (entry.payloadBytes != bank.sliceBytes) {
            SetError(outReason, std::format("Resident key {} payloadBytes ({}) != bank sliceBytes ({})",
                                            key, entry.payloadBytes, bank.sliceBytes));
            return false;
        }
        if (seen[entry.bankIdx][entry.slice] != 0u) {
            SetError(outReason, std::format("Duplicate owner for bank {} slice {} at key {}",
                                            entry.bankIdx, entry.slice, key));
            return false;
        }
        seen[entry.bankIdx][entry.slice] = 1u;
        ++liveSlicesPerBank[entry.bankIdx];
        sumResidentPayload += entry.payloadBytes;
    }

    if (sumResidentPayload != m_residentPayloadBytes) {
        SetError(outReason, std::format("m_residentPayloadBytes ({}) != sum of resident entries ({})",
                                        m_residentPayloadBytes, sumResidentPayload));
        return false;
    }

    for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
        const Bank& bank = m_banks[b];
        if (!bank.live) {
            continue;
        }
        if (bank.usedCount != liveSlicesPerBank[b]) {
            SetError(outReason, std::format("Live bank {} usedCount ({}) != live resident slices ({})",
                                            b, bank.usedCount, liveSlicesPerBank[b]));
            return false;
        }
        for (const std::uint32_t slice : bank.freeSlices) {
            if (slice >= bank.sliceCapacity) {
                SetError(outReason, std::format("Bank {} free slice {} out of range", b, slice));
                return false;
            }
            if (seen[b][slice] != 0u) {
                SetError(outReason, std::format("Bank {} free slice {} overlaps resident/free/quarantine", b, slice));
                return false;
            }
            seen[b][slice] = 2u;
        }
        for (const QuarantineEntry& q : bank.quarantine) {
            if (q.slice >= bank.sliceCapacity) {
                SetError(outReason, std::format("Bank {} quarantined slice {} out of range", b, q.slice));
                return false;
            }
            if (seen[b][q.slice] != 0u) {
                SetError(outReason, std::format("Bank {} quarantined slice {} overlaps resident/free/quarantine", b, q.slice));
                return false;
            }
            seen[b][q.slice] = 3u;
        }
        const std::size_t partitionCount =
            static_cast<std::size_t>(liveSlicesPerBank[b]) + bank.freeSlices.size() + bank.quarantine.size();
        if (partitionCount != static_cast<std::size_t>(bank.sliceCapacity)) {
            SetError(outReason, std::format("Bank {} slice partition count ({}) != capacity ({})",
                                            b, partitionCount, bank.sliceCapacity));
            return false;
        }
    }

    return true;
}

ID3D11ShaderResourceView* MaterialStreamCache::KeysSrv() const noexcept {
    return m_keysSrv.Get();
}

ID3D11UnorderedAccessView* MaterialStreamCache::DemandUav() const noexcept {
    return m_demandUav.Get();
}

void MaterialStreamCache::FillBankSrvs(std::array<ID3D11ShaderResourceView*, kStreamMatBanks>& out) const noexcept {
    for (std::uint32_t i = 0u; i < kStreamMatBanks; ++i) {
        out[i] = m_banks[i].srv.Get();
    }
}

void MaterialStreamCache::BindPixelResources(ID3D11DeviceContext* ctx) const noexcept {
    if (ctx == nullptr || !m_initialized) {
        return;
    }
    std::array<ID3D11ShaderResourceView*, 1u + kStreamMatBanks> views{};
    views[0] = m_keysSrv.Get();
    for (std::uint32_t i = 0u; i < kStreamMatBanks; ++i) {
        views[1u + i] = m_banks[i].srv.Get();
    }
    ctx->PSSetShaderResources(24u, static_cast<UINT>(views.size()), views.data());

    ID3D11UnorderedAccessView* uav = m_demandUav.Get();
    ctx->OMSetRenderTargetsAndUnorderedAccessViews(
        D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL, nullptr, nullptr, 7u, 1u, &uav, nullptr);
}

void MaterialStreamCache::UnbindPixelResources(ID3D11DeviceContext* ctx) const noexcept {
    if (ctx == nullptr) {
        return;
    }
    std::array<ID3D11ShaderResourceView*, 1u + kStreamMatBanks> nullViews{};
    ctx->PSSetShaderResources(24u, static_cast<UINT>(nullViews.size()), nullViews.data());

    ID3D11UnorderedAccessView* nullUav = nullptr;
    ctx->OMSetRenderTargetsAndUnorderedAccessViews(
        D3D11_KEEP_RENDER_TARGETS_AND_DEPTH_STENCIL, nullptr, nullptr, 7u, 1u, &nullUav, nullptr);
}

void MaterialStreamCache::BeginFrame(ID3D11DeviceContext* ctx, std::uint64_t frameIndex, bool nonblocking) {
    if (!m_initialized || ctx == nullptr) {
        return;
    }

    m_currentFrame = std::max(m_currentFrame + 1ull, frameIndex);
    m_uploadedBytesThisFrame = 0ull;

    ReclaimQuarantineAndEmptyBanks();
    if (m_bankAllocatedBytes <= m_poolBudgetBytes) {
        m_shrinkingBudget = false;
    }

    PollFeedback(ctx, nonblocking);

    std::uint32_t denialsThisPass = 0u;

    // Handle dynamic budget reduction gracefully without evicting the whole cache while quarantined.
    if (m_bankAllocatedBytes > m_poolBudgetBytes) {
        m_shrinkingBudget = true;
    }
    while (m_bankAllocatedBytes > m_poolBudgetBytes) {
        std::uint64_t pendingRelease = 0ull;
        for (const Bank& bObj : m_banks) {
            if (bObj.live && bObj.usedCount == 0u && !bObj.quarantine.empty()) {
                pendingRelease += bObj.allocatedBytes;
            }
        }
        if (m_bankAllocatedBytes <= m_poolBudgetBytes + pendingRelease) {
            break;
        }
        if (!TryDemoteOrEvictOne(ctx, kStreamMatSlots, false, false, denialsThisPass, nullptr, nullptr, true)) {
            break;
        }
    }

    // Drain ready payloads from worker thread.
    std::vector<ReadyPayload> drained;
    std::uint64_t epoch = 0ull;
    std::uint64_t readyBytesSnapshot = 0ull;
    std::shared_ptr<const PhotoCatalog> catalogSnapshot;
    {
        std::lock_guard lock(m_workMutex);
        epoch = m_epoch;
        catalogSnapshot = m_catalog;
        while (!m_readyQueue.empty()) {
            ReadyPayload item = std::move(m_readyQueue.front());
            m_readyQueue.pop_front();
            m_readyQueueBytes = (m_readyQueueBytes > item.bytes.size())
                                    ? (m_readyQueueBytes - item.bytes.size())
                                    : 0ull;
            if (item.epoch == epoch) {
                drained.push_back(std::move(item));
            }
        }
        readyBytesSnapshot = m_readyQueueBytes;
    }

    std::vector<ReadyPayload> deferredByUploadBudget;
    for (ReadyPayload& item : drained) {
        if (!item.accountedRead) {
            m_readBytesTotal += item.transferredBytes;
            item.accountedRead = true;
        }

        if (!item.ok) {
            m_inFlight[item.key] = 0u;
            m_inFlightDim[item.key] = 0u;
            if (item.budgetRejected) {
                (void)RecordDenial(item.key, DenialReason::Budget, denialsThisPass, true, nullptr, 0ull, item.requestedDim);
            } else if (item.permanentError) {
                (void)RecordDenial(item.key, DenialReason::Permanent, denialsThisPass, true);
            } else {
                ++m_readErrorsTotal;
                (void)RecordDenial(item.key, DenialReason::TransientIo, denialsThisPass, true);
            }
            continue;
        }

        const std::uint64_t payloadBytes = item.plan.payloadBytes;
        if (!item.plan.valid || payloadBytes == 0ull || item.bytes.size() != payloadBytes) {
            m_inFlight[item.key] = 0u;
            m_inFlightDim[item.key] = 0u;
            ++m_readErrorsTotal;
            (void)RecordDenial(item.key, DenialReason::Permanent, denialsThisPass, true);
            continue;
        }

        ResidentEntry& res = m_resident[item.key];
        if (m_shrinkingBudget) {
            deferredByUploadBudget.push_back(std::move(item));
            continue;
        }
        if (res.live) {
            const UINT curMin = std::min(res.key.width, res.key.height);
            const UINT newMin = std::min(item.plan.topWidth, item.plan.topHeight);
            if (res.atFullRes || newMin <= curMin) {
                m_inFlight[item.key] = 0u;
                m_inFlightDim[item.key] = 0u;
                continue;
            }
        }

        // Throttle uploads by per-frame budget while guaranteeing at least one upload
        // when nothing has been uploaded this frame so large textures cannot starve.
        if (m_uploadedBytesThisFrame > 0ull) {
            const std::uint64_t uploadRemaining = (m_uploadBudgetBytesPerFrame > m_uploadedBytesThisFrame)
                                                      ? (m_uploadBudgetBytesPerFrame - m_uploadedBytesThisFrame)
                                                      : 0ull;
            if (payloadBytes > uploadRemaining) {
                deferredByUploadBudget.push_back(std::move(item));
                continue;
            }
        }

        m_inFlight[item.key] = 0u;
        m_inFlightDim[item.key] = 0u;

        const BankKey bankKey{item.plan.format, item.plan.topWidth, item.plan.topHeight, item.plan.topLevels};
        if (payloadBytes > m_poolBudgetBytes) {
            (void)RecordDenial(item.key, DenialReason::Budget, denialsThisPass, true, &bankKey, payloadBytes, item.requestedDim);
            continue;
        }

        std::uint32_t bankIdx = FindBankWithFreeSlice(bankKey);
        if (bankIdx == kInvalidBank) {
            bankIdx = AllocateBank(bankKey, payloadBytes, false);
        }
        if (bankIdx == kInvalidBank) {
            // Credit slices/banks already quarantined so queued payloads do not over-evict.
            std::uint64_t scheduledReclaim = 0ull;
            for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
                const Bank& bObj = m_banks[b];
                if (!bObj.live || bObj.quarantine.empty()) {
                    continue;
                }
                if (bObj.key == bankKey) {
                    scheduledReclaim += static_cast<std::uint64_t>(bObj.quarantine.size()) * payloadBytes;
                } else if (bObj.usedCount == 0u) {
                    scheduledReclaim += bObj.allocatedBytes;
                }
            }
            if (scheduledReclaim < payloadBytes) {
                for (std::uint32_t attempt = 0u; attempt < kMaxEvictionsPerPayload; ++attempt) {
                    std::uint64_t freedThisStep = 0ull;
                    if (!TryDemoteOrEvictOne(ctx, item.key, true, true, denialsThisPass, &bankKey, &freedThisStep)) {
                        break;
                    }
                    scheduledReclaim += freedThisStep;
                    bankIdx = FindBankWithFreeSlice(bankKey);
                    if (bankIdx != kInvalidBank) {
                        break;
                    }
                    bankIdx = AllocateBank(bankKey, payloadBytes, false);
                    if (bankIdx != kInvalidBank) {
                        break;
                    }
                    if (scheduledReclaim >= payloadBytes) {
                        break;
                    }
                }
            }
        }
        if (bankIdx == kInvalidBank) {
            (void)RecordDenial(item.key, DenialReason::Budget, denialsThisPass, true, &bankKey, payloadBytes, item.requestedDim);
            continue;
        }

        Bank& bank = m_banks[bankIdx];
        assert(!bank.freeSlices.empty());
        const std::uint32_t slice = bank.freeSlices.back();
        bank.freeSlices.pop_back();
        ++bank.usedCount;

        UploadSliceMips(ctx, bank, slice, item.bytes);

        if (res.live) {
            Bank& oldBank = m_banks[res.bankIdx];
            assert(oldBank.live && oldBank.usedCount > 0u);
            --oldBank.usedCount;
            oldBank.quarantine.push_back({res.slice, m_currentFrame + kStreamMatQuarantineFrames});
            m_residentPayloadBytes -= res.payloadBytes;
        }

        res.live = true;
        res.bankIdx = bankIdx;
        res.slice = slice;
        res.key = bankKey;
        res.payloadBytes = payloadBytes;
        res.lastUsedFrame = m_currentFrame;
        res.lastDemotedFrame = (std::numeric_limits<std::uint64_t>::max)();
        res.isSnorm = item.plan.isSnorm;
        res.atFullRes = (item.plan.topWidth == item.plan.fullWidth && item.plan.topHeight == item.plan.fullHeight);

        m_residentPayloadBytes += payloadBytes;
        m_cpuKeys[item.key] = PackStreamKey(bankIdx, slice, res.isSnorm);
        m_keysDirty = true;
        ClearDenial(item.key);

        m_uploadedBytesThisFrame += payloadBytes;
        m_uploadedBytesTotal += payloadBytes;
        ++m_streamedInTotal;
    }

    if (!deferredByUploadBudget.empty()) {
        std::lock_guard lock(m_workMutex);
        if (epoch == m_epoch) {
            for (auto it = deferredByUploadBudget.rbegin(); it != deferredByUploadBudget.rend(); ++it) {
                m_readyQueueBytes += it->bytes.size();
                m_readyQueue.push_front(std::move(*it));
            }
            readyBytesSnapshot = m_readyQueueBytes;
        } else {
            for (const ReadyPayload& item : deferredByUploadBudget) {
                m_inFlight[item.key] = 0u;
                m_inFlightDim[item.key] = 0u;
            }
        }
    }

    if (m_wakeDenied) {
        WakeBudgetDeniedKeys();
    }

    // Schedule new background reads for demanded keys not yet satisfied.
    if (!m_shrinkingBudget && catalogSnapshot != nullptr && HasCatalog()) {
        std::uint32_t outstanding = 0u;
        {
            std::lock_guard lock(m_workMutex);
            outstanding = static_cast<std::uint32_t>(
                m_pendingJobs.size() + m_activeWorkerJobs + m_readyQueue.size());
            readyBytesSnapshot = m_readyQueueBytes;
        }

        if (outstanding < kMaxOutstandingReads && readyBytesSnapshot < kMaxReadyQueueBytes) {
            // MEDIUM-2: compute evictable victim summary once per frame (O(slots) total, not per denied key).
            std::uint32_t evictableCount = 0u;
            std::uint32_t firstEvictableKey = kStreamMatSlots;
            for (std::uint32_t k = 0u; k < kStreamMatSlots; ++k) {
                const ResidentEntry& e = m_resident[k];
                if (e.live && e.lastUsedFrame < m_currentFrame &&
                    (m_lastFeedbackFrame == 0ull || e.lastUsedFrame < m_lastFeedbackFrame) &&
                    e.lastDemotedFrame != m_currentFrame) {
                    if (evictableCount == 0u) {
                        firstEvictableKey = k;
                    }
                    ++evictableCount;
                    if (evictableCount >= 2u) {
                        break;
                    }
                }
            }

            std::vector<std::uint32_t> candidates;
            const std::uint32_t slotLimit = std::min<std::uint32_t>(
                kStreamMatSlots, static_cast<std::uint32_t>(catalogSnapshot->paths.size()));
            const UINT diffuseFloor = m_diffuseFallbackDim.load(std::memory_order_acquire);
            const UINT normalFloor = m_normalFallbackDim.load(std::memory_order_acquire);
            for (std::uint32_t key = 0u; key < slotLimit; ++key) {
                const std::uint32_t dim = m_latestDemand[key];
                const UINT floorDim = (key >= pipeline::kMaxAtlasSlices) ? normalFloor : diffuseFloor;
                if (dim <= floorDim || m_inFlight[key] != 0u) {
                    continue;
                }
                const ResidentEntry& res = m_resident[key];
                if (res.live) {
                    const UINT curMin = std::min(res.key.width, res.key.height);
                    if (res.atFullRes || curMin >= dim) {
                        continue;
                    }
                }
                DenialState& d = m_denials[key];
                if (d.reason == DenialReason::Permanent) {
                    continue;
                }
                if (d.reason == DenialReason::Budget) {
                    // MEDIUM-1 + NEW-1 + R3-1: only clear stale budget denial & backoff when demand dropped enough
                    // to actually select a smaller mip matching ParseDdsMipPlan (incl. BC 4-alignment).
                    const UINT deniedTop = std::min(d.deniedBankKey.width, d.deniedBankKey.height);
                    const UINT nextW = std::max(1u, d.deniedBankKey.width / 2u);
                    const UINT nextH = std::max(1u, d.deniedBankKey.height / 2u);
                    const UINT block = IsBlockCompressed(d.deniedBankKey.format) ? 4u : 1u;
                    const bool smallerMipPossible = (deniedTop > 0u)
                        ? (d.deniedBankKey.levels > 1u &&
                           (nextW % block) == 0u && (nextH % block) == 0u &&
                           std::max(kMinTopFloorDim, dim) <= std::min(nextW, nextH))
                        : (d.deniedRequestedDim > 0u && dim <= (d.deniedRequestedDim / 2u));
                    if (smallerMipPossible) {
                        d.deniedBankKey = {};
                        d.deniedBytes = 0ull;
                        d.deniedRequestedDim = 0u;
                        d.nextAllowedFrame = m_currentFrame;
                    }
                }
                if (d.reason != DenialReason::None && m_currentFrame < d.nextAllowedFrame) {
                    continue;
                }
                if (d.reason == DenialReason::Budget && !CanPotentiallyAdmit(key, evictableCount, firstEvictableKey)) {
                    const std::uint32_t shift = std::max(1u, std::min(d.count, kStreamMatMaxBackoffShift));
                    d.nextAllowedFrame = m_currentFrame + (1ull << shift);
                    continue;
                }
                candidates.push_back(key);
            }

            std::sort(candidates.begin(), candidates.end(), [&](std::uint32_t a, std::uint32_t b) {
                if (m_latestDemand[a] != m_latestDemand[b]) {
                    return m_latestDemand[a] > m_latestDemand[b];
                }
                const bool aDiff = (a < pipeline::kMaxAtlasSlices);
                const bool bDiff = (b < pipeline::kMaxAtlasSlices);
                if (aDiff != bDiff) {
                    return aDiff;
                }
                return a < b;
            });

            std::vector<ReadJob> newJobs;
            for (const std::uint32_t key : candidates) {
                if (outstanding >= kMaxOutstandingReads) {
                    break;
                }
                const std::string& path = catalogSnapshot->paths[key];
                const bool normal = (key >= pipeline::kMaxAtlasSlices);
                if (path.empty() || !IsEligibleDdsPath(path) ||
                    (!normal && pipeline::city::findSheet(path, 512u) != nullptr)) {
                    (void)RecordDenial(key, DenialReason::Permanent, denialsThisPass);
                    continue;
                }
                newJobs.push_back({epoch, key, m_latestDemand[key], normal});
                m_inFlight[key] = 1u;
                m_inFlightDim[key] = m_latestDemand[key];
                ++outstanding;
            }

            if (!newJobs.empty()) {
                std::lock_guard lock(m_workMutex);
                if (epoch == m_epoch && !m_stop) {
                    for (const ReadJob& job : newJobs) {
                        m_pendingJobs.push_back(job);
                    }
                    m_workCv.notify_one();
                } else {
                    for (const ReadJob& job : newJobs) {
                        m_inFlight[job.key] = 0u;
                        m_inFlightDim[job.key] = 0u;
                    }
                }
            }
        }
    }

    if (m_keysDirty) {
        ctx->UpdateSubresource(m_keysBuffer.Get(), 0u, nullptr, m_cpuKeys.data(), 0u, 0u);
        m_keysDirty = false;
    }

    constexpr UINT kZeros[4]{0u, 0u, 0u, 0u};
    ctx->ClearUnorderedAccessViewUint(m_demandUav.Get(), kZeros);
}

void MaterialStreamCache::EndFrame(ID3D11DeviceContext* ctx, std::uint64_t frameIndex) {
    if (!m_initialized || ctx == nullptr) {
        return;
    }
    const std::size_t idx = static_cast<std::size_t>(m_writeCursor % kStreamMatStagingRing);
    StagingSlot& slot = m_staging[idx];
    if (slot.pending) {
        ++m_feedbackDropped;
        return;
    }
    ctx->CopyResource(slot.buffer.Get(), m_demandBuffer.Get());
    slot.frameIndex = frameIndex;
    slot.pending = true;
    ++m_writeCursor;
}

void MaterialStreamCache::FlushSync(ID3D11DeviceContext* ctx, std::uint32_t maxIterations) {
    if (!m_initialized || ctx == nullptr) {
        return;
    }
    for (std::uint32_t iter = 0u; iter < maxIterations; ++iter) {
        WaitForWorkerIdle();
        BeginFrame(ctx, m_currentFrame + 1u, false);
        WaitForWorkerIdle();
        if (!HasPendingWork()) {
            break;
        }
    }
}

void MaterialStreamCache::ResetResidencyAndStateLocked() noexcept {
    for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
        Bank& bank = m_banks[b];
        bank.live = false;
        bank.key = {};
        bank.sliceCapacity = 0u;
        bank.sliceBytes = 0ull;
        bank.allocatedBytes = 0ull;
        bank.usedCount = 0u;
        bank.freeSlices.clear();
        bank.quarantine.clear();
        bank.texture.Reset();
        bank.srv.Reset();
    }
    m_bankAllocatedBytes = 0ull;
    m_residentPayloadBytes = 0ull;
    std::fill(m_resident.begin(), m_resident.end(), ResidentEntry{});
    std::fill(m_cpuKeys.begin(), m_cpuKeys.end(), 0u);
    std::fill(m_latestDemand.begin(), m_latestDemand.end(), 0u);
    std::fill(m_inFlight.begin(), m_inFlight.end(), 0u);
    std::fill(m_inFlightDim.begin(), m_inFlightDim.end(), 0u);
    std::fill(m_denials.begin(), m_denials.end(), DenialState{});
    m_wakeDenied = false;
    m_shrinkingBudget = false;
    m_lastFeedbackFrame = 0ull;

    for (StagingSlot& slot : m_staging) {
        slot.pending = false;
        slot.frameIndex = 0ull;
    }
    m_readCursor = 0ull;
    m_writeCursor = 0ull;
}

void MaterialStreamCache::StartWorker() {
    {
        std::lock_guard lock(m_workMutex);
        m_stop = false;
    }
    m_worker = std::jthread([this] { WorkerLoop(); });
}

void MaterialStreamCache::StopWorker() noexcept {
    {
        std::lock_guard lock(m_workMutex);
        m_stop = true;
        m_pendingJobs.clear();
        m_workCv.notify_all();
    }
    if (m_worker.joinable()) {
        m_worker.join();
    }
}

void MaterialStreamCache::WorkerLoop() {
    std::array<std::uint8_t, 148> header{};
    for (;;) {
        ReadJob job{};
        MaterialSourceLoader loader;
        std::shared_ptr<const PhotoCatalog> catalog;
        std::uint64_t currentEpoch = 0ull;
        std::uint64_t poolBudget = 0ull;
        {
            std::unique_lock lock(m_workMutex);
            m_workCv.wait(lock, [this] { return m_stop || !m_pendingJobs.empty(); });
            if (m_stop) {
                m_pendingJobs.clear();
                m_idleCv.notify_all();
                return;
            }
            job = m_pendingJobs.front();
            m_pendingJobs.pop_front();
            currentEpoch = m_epoch;
            poolBudget = m_workerPoolBudgetBytes;
            if (job.epoch != currentEpoch || !m_loader || m_catalog == nullptr ||
                job.key >= m_catalog->paths.size()) {
                if (m_pendingJobs.empty() && m_activeWorkerJobs == 0ull) {
                    m_idleCv.notify_all();
                }
                continue;
            }
            loader = m_loader;
            catalog = m_catalog;
            ++m_activeWorkerJobs;
        }

        ReadyPayload result{};
        result.epoch = job.epoch;
        result.key = job.key;
        result.requestedDim = job.requestedDim;
        result.normal = job.normal;

        const std::string& path = catalog->paths[job.key];
        const UINT fallbackDim = job.normal
                                     ? m_normalFallbackDim.load(std::memory_order_acquire)
                                     : m_diffuseFallbackDim.load(std::memory_order_acquire);
        MaterialMipPlan plan{};
        bool chooseRejected = false;
        bool budgetRejected = false;
        std::uint64_t transferred = 0ull;

        const auto choose = [&](std::span<const std::uint8_t> head,
                                std::uint64_t fileSize) -> std::pair<std::uint64_t, std::uint64_t> {
            plan = ParseDdsMipPlan(head, fileSize, job.requestedDim);
            const UINT shift = (plan.topLevels > 0u) ? std::min(plan.topLevels - 1u, 31u) : 0u;
            const UINT smallestMip = std::max(plan.topWidth, plan.topHeight) >> shift;
            if (!plan.valid || (!job.normal && plan.isSnorm) ||
                std::min(plan.topWidth, plan.topHeight) <= fallbackDim ||
                smallestMip > 16u) {
                chooseRejected = true;
                return {0ull, 0ull};
            }
            if (plan.payloadBytes > poolBudget) {
                budgetRejected = true;
                return {0ull, 0ull};
            }
            return {plan.fileOffset, plan.payloadBytes};
        };

        std::vector<std::uint8_t> bytes;
        bool ok = false;
        try {
            ok = loader(path, header, choose, bytes, transferred);
        } catch (...) {
            ok = false;
        }
        result.transferredBytes = transferred;

        if (ok && !chooseRejected && !budgetRejected && plan.valid && bytes.size() == plan.payloadBytes) {
            result.ok = true;
            result.plan = plan;
            result.bytes = std::move(bytes);
        } else if (budgetRejected) {
            result.ok = false;
            result.budgetRejected = true;
        } else if (chooseRejected) {
            result.ok = false;
            result.permanentError = true;
        } else {
            result.ok = false;
            result.permanentError = false;
        }

        {
            std::lock_guard lock(m_workMutex);
            --m_activeWorkerJobs;
            if (!m_stop && result.epoch == m_epoch) {
                m_readyQueueBytes += result.bytes.size();
                m_readyQueue.push_back(std::move(result));
            }
            if (m_pendingJobs.empty() && m_activeWorkerJobs == 0ull) {
                m_idleCv.notify_all();
            }
        }
    }
}

void MaterialStreamCache::WaitForWorkerIdle() const noexcept {
    std::unique_lock lock(m_workMutex);
    m_idleCv.wait(lock, [this] {
        return m_stop || (m_pendingJobs.empty() && m_activeWorkerJobs == 0ull);
    });
}

bool MaterialStreamCache::HasPendingWork() const noexcept {
    if (AnyStagingPending()) {
        return true;
    }
    std::lock_guard lock(m_workMutex);
    return !m_pendingJobs.empty() || m_activeWorkerJobs > 0ull || !m_readyQueue.empty();
}

bool MaterialStreamCache::AnyStagingPending() const noexcept {
    for (const StagingSlot& slot : m_staging) {
        if (slot.pending) {
            return true;
        }
    }
    return false;
}

void MaterialStreamCache::ReclaimQuarantineAndEmptyBanks() noexcept {
    bool freedAny = false;
    for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
        Bank& bank = m_banks[b];
        if (!bank.live) {
            continue;
        }
        if (!bank.quarantine.empty()) {
            std::size_t write = 0u;
            for (std::size_t i = 0u; i < bank.quarantine.size(); ++i) {
                if (m_currentFrame >= bank.quarantine[i].readyFrame) {
                    bank.freeSlices.push_back(bank.quarantine[i].slice);
                    freedAny = true;
                } else {
                    bank.quarantine[write++] = bank.quarantine[i];
                }
            }
            bank.quarantine.resize(write);
        }
        if (bank.usedCount == 0u && bank.quarantine.empty()) {
            ReleaseBank(b);
            freedAny = true;
        }
    }
    if (freedAny || m_wakeDenied) {
        WakeBudgetDeniedKeys();
    }
}

void MaterialStreamCache::WakeBudgetDeniedKeys() noexcept {
    for (DenialState& d : m_denials) {
        if (d.reason == DenialReason::Budget) {
            // Preserve d.count so repeatedly un-admittable keys retain exponential backoff (M-3).
            d.nextAllowedFrame = m_currentFrame;
        }
    }
    m_wakeDenied = false;
}

void MaterialStreamCache::PollFeedback(ID3D11DeviceContext* ctx, bool nonblocking) noexcept {
    bool gotAny = false;
    while (m_readCursor < m_writeCursor) {
        const std::size_t idx = static_cast<std::size_t>(m_readCursor % kStreamMatStagingRing);
        StagingSlot& slot = m_staging[idx];
        if (!slot.pending) {
            ++m_readCursor;
            continue;
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const UINT mapFlags = nonblocking ? D3D11_MAP_FLAG_DO_NOT_WAIT : 0u;
        const HRESULT hr = ctx->Map(slot.buffer.Get(), 0u, D3D11_MAP_READ, mapFlags, &mapped);
        if (hr == DXGI_ERROR_WAS_STILL_DRAWING) {
            break;
        }
        if (FAILED(hr) || mapped.pData == nullptr) {
            slot.pending = false;
            ++m_readCursor;
            ++m_feedbackDropped;
            continue;
        }
        if (!gotAny) {
            std::fill(m_latestDemand.begin(), m_latestDemand.end(), 0u);
            gotAny = true;
        }
        const auto* words = static_cast<const std::uint32_t*>(mapped.pData);
        for (std::uint32_t i = 0u; i < kStreamMatDemandWords; ++i) {
            const std::uint32_t key = i % kStreamMatSlots;
            const std::uint32_t val = words[i];
            if (val > m_latestDemand[key]) {
                m_latestDemand[key] = val;
            }
        }
        ctx->Unmap(slot.buffer.Get(), 0u);
        slot.pending = false;
        ++m_readCursor;
        ++m_feedbackReadbacks;
    }

    if (gotAny) {
        m_lastFeedbackFrame = m_currentFrame;
        for (std::uint32_t key = 0u; key < kStreamMatSlots; ++key) {
            if (m_latestDemand[key] > 0u && m_resident[key].live) {
                m_resident[key].lastUsedFrame = m_currentFrame;
            }
        }
    }
}

bool MaterialStreamCache::RecordDenial(
    std::uint32_t key,
    DenialReason reason,
    std::uint32_t& denialsThisPass,
    bool ignorePassCap,
    const BankKey* deniedBankKey,
    std::uint64_t deniedBytes,
    UINT deniedRequestedDim) noexcept {
    DenialState& d = m_denials[key];
    const bool isNew = (d.reason == DenialReason::None);
    if (isNew && !ignorePassCap && denialsThisPass >= kStreamMatMaxDenialsPerPass) {
        return false;
    }
    if (isNew) {
        ++denialsThisPass;
    }
    d.reason = reason;
    if (reason == DenialReason::Budget) {
        d.deniedBankKey = (deniedBankKey != nullptr) ? *deniedBankKey : BankKey{};
        d.deniedBytes = deniedBytes;
        d.deniedRequestedDim = deniedRequestedDim;
    }
    if (reason == DenialReason::Permanent) {
        d.count = 0u;
        d.nextAllowedFrame = (std::numeric_limits<std::uint64_t>::max)();
    } else {
        d.count = std::min(d.count + 1u, kStreamMatMaxBackoffShift);
        d.nextAllowedFrame = m_currentFrame + (1ull << d.count);
    }
    return true;
}

void MaterialStreamCache::ClearDenial(std::uint32_t key) noexcept {
    m_denials[key] = {};
}

std::uint32_t MaterialStreamCache::FindBankWithFreeSlice(const BankKey& key) const noexcept {
    for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
        const Bank& bank = m_banks[b];
        if (bank.live && bank.key == key && !bank.freeSlices.empty()) {
            return b;
        }
    }
    return kInvalidBank;
}

bool MaterialStreamCache::CanPotentiallyAdmit(
    std::uint32_t key,
    std::uint32_t evictableCount,
    std::uint32_t firstEvictableKey) const noexcept {
    const DenialState& d = m_denials[key];
    const bool hasDeniedSize = (d.deniedBytes > 0ull && d.deniedBankKey.width > 0u);
    std::uint32_t liveBanks = 0u;
    for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
        const Bank& bank = m_banks[b];
        if (!bank.live) {
            continue;
        }
        ++liveBanks;
        if (!bank.freeSlices.empty() && (!hasDeniedSize || bank.key == d.deniedBankKey)) {
            return true;
        }
    }
    if (liveBanks < kStreamMatBanks) {
        if (hasDeniedSize) {
            if (d.deniedBytes <= m_poolBudgetBytes && m_bankAllocatedBytes <= m_poolBudgetBytes - d.deniedBytes) {
                return true;
            }
        } else if (m_bankAllocatedBytes < m_poolBudgetBytes) {
            return true;
        }
    }
    return (evictableCount >= 2u) || (evictableCount == 1u && firstEvictableKey != key);
}

std::uint32_t MaterialStreamCache::AllocateBank(
    const BankKey& key,
    std::uint64_t sliceBytes,
    bool singleSliceOnly,
    std::uint32_t maxSlicesOverride) {
    if (m_device == nullptr || sliceBytes == 0ull || m_bankAllocatedBytes >= m_poolBudgetBytes) {
        return kInvalidBank;
    }
    std::uint32_t slotIdx = kInvalidBank;
    for (std::uint32_t b = 0u; b < kStreamMatBanks; ++b) {
        if (!m_banks[b].live) {
            slotIdx = b;
            break;
        }
    }
    if (slotIdx == kInvalidBank) {
        return kInvalidBank;
    }

    const std::uint64_t remaining = m_poolBudgetBytes - m_bankAllocatedBytes;
    const std::uint32_t sliceCapacity =
        ComputeMaterialBankSliceCapacity(sliceBytes, remaining, m_poolBudgetBytes, singleSliceOnly, maxSlicesOverride);
    if (sliceCapacity == 0u) {
        return kInvalidBank;
    }

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = key.width;
    desc.Height = key.height;
    desc.MipLevels = key.levels;
    desc.ArraySize = sliceCapacity;
    desc.Format = key.format;
    desc.SampleDesc.Count = 1u;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;

    ComPtr<ID3D11Texture2D> texture;
    if (FAILED(m_device->CreateTexture2D(&desc, nullptr, texture.ReleaseAndGetAddressOf()))) {
        return kInvalidBank;
    }

    D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.Format = key.format;
    srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
    srvDesc.Texture2DArray.MostDetailedMip = 0u;
    srvDesc.Texture2DArray.MipLevels = key.levels;
    srvDesc.Texture2DArray.FirstArraySlice = 0u;
    srvDesc.Texture2DArray.ArraySize = sliceCapacity;

    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(m_device->CreateShaderResourceView(texture.Get(), &srvDesc, srv.ReleaseAndGetAddressOf()))) {
        return kInvalidBank;
    }

    Bank& bank = m_banks[slotIdx];
    bank.live = true;
    bank.key = key;
    bank.sliceCapacity = sliceCapacity;
    bank.sliceBytes = sliceBytes;
    bank.allocatedBytes = static_cast<std::uint64_t>(sliceCapacity) * sliceBytes;
    bank.usedCount = 0u;
    bank.freeSlices.clear();
    bank.freeSlices.reserve(sliceCapacity);
    for (std::uint32_t s = sliceCapacity; s > 0u; --s) {
        bank.freeSlices.push_back(s - 1u);
    }
    bank.quarantine.clear();
    bank.texture = std::move(texture);
    bank.srv = std::move(srv);

    m_bankAllocatedBytes += bank.allocatedBytes;
    return slotIdx;
}

void MaterialStreamCache::ReleaseBank(std::uint32_t bankIdx) noexcept {
    Bank& bank = m_banks[bankIdx];
    if (!bank.live) {
        return;
    }
    assert(bank.usedCount == 0u && bank.quarantine.empty());
    m_bankAllocatedBytes -= bank.allocatedBytes;
    bank.texture.Reset();
    bank.srv.Reset();
    bank.freeSlices.clear();
    bank.quarantine.clear();
    bank.live = false;
    bank.key = {};
    bank.sliceCapacity = 0u;
    bank.sliceBytes = 0ull;
    bank.allocatedBytes = 0ull;
    bank.usedCount = 0u;
    ++m_banksReleasedTotal;
    m_wakeDenied = true;
}

bool MaterialStreamCache::TryDemoteOrEvictOne(
    ID3D11DeviceContext* ctx,
    std::uint32_t excludeKey,
    bool allowNewHalfBank,
    bool recordDenial,
    std::uint32_t& denialsThisPass,
    const BankKey* neededKey,
    std::uint64_t* scheduledReclaimBytes,
    bool ignoreVisibility) {
    if (scheduledReclaimBytes != nullptr) {
        *scheduledReclaimBytes = 0ull;
    }
    const UINT diffuseFloor = m_diffuseFallbackDim.load(std::memory_order_acquire);
    const UINT normalFloor = m_normalFallbackDim.load(std::memory_order_acquire);
    std::uint32_t bestKey = kStreamMatSlots;
    bool bestDemandedAtCur = true;
    std::uint64_t bestLastUsed = (std::numeric_limits<std::uint64_t>::max)();
    std::uint64_t bestBytes = 0ull;
    bool bestDemotable = false;

    for (std::uint32_t key = 0u; key < kStreamMatSlots; ++key) {
        if (key == excludeKey) {
            continue;
        }
        const ResidentEntry& res = m_resident[key];
        if (!res.live || (!ignoreVisibility && (res.lastUsedFrame >= m_currentFrame ||
            (m_lastFeedbackFrame > 0ull && res.lastUsedFrame >= m_lastFeedbackFrame))) ||
            res.lastDemotedFrame == m_currentFrame) {
            continue;
        }
        const UINT curMin = std::min(res.key.width, res.key.height);
        const UINT fallbackDim = (key >= pipeline::kMaxAtlasSlices) ? normalFloor : diffuseFloor;
        const bool demandedAtCur = (m_latestDemand[key] >= curMin && m_latestDemand[key] > 0u);
        const bool demotable = (curMin >= kMinDemoteDim && (curMin / 2u) > fallbackDim && res.key.levels > 1u);

        bool better = false;
        if (bestKey == kStreamMatSlots) {
            better = true;
        } else if (demandedAtCur != bestDemandedAtCur) {
            better = !demandedAtCur;
        } else if (res.lastUsedFrame != bestLastUsed) {
            better = (res.lastUsedFrame < bestLastUsed);
        } else if (demotable != bestDemotable) {
            better = demotable;
        } else if (res.payloadBytes != bestBytes) {
            better = (res.payloadBytes > bestBytes);
        } else {
            better = (key < bestKey);
        }

        if (better) {
            bestKey = key;
            bestDemandedAtCur = demandedAtCur;
            bestLastUsed = res.lastUsedFrame;
            bestBytes = res.payloadBytes;
            bestDemotable = demotable;
        }
    }

    if (bestKey == kStreamMatSlots) {
        return false;
    }

    ResidentEntry& victim = m_resident[bestKey];
    const std::uint32_t srcBankIdx = victim.bankIdx;
    const std::uint32_t srcSlice = victim.slice;
    const BankKey srcKey = victim.key;
    const std::uint64_t srcBytes = victim.payloadBytes;
    const bool isSnorm = victim.isSnorm;
    Bank& srcBank = m_banks[srcBankIdx];

    // Prefer mip-0 demotion for large mipmapped slices.
    if (bestDemotable) {
        const BankKey halfKey{
            srcKey.format,
            std::max(1u, srcKey.width / 2u),
            std::max(1u, srcKey.height / 2u),
            srcKey.levels - 1u,
        };
        const UINT block = IsBlockCompressed(halfKey.format) ? 4u : 1u;
        const bool halfAligned = ((halfKey.width % block) == 0u && (halfKey.height % block) == 0u);
        if (halfAligned) {
            const std::uint64_t halfSliceBytes =
                ComputeDdsMipChainBytes(halfKey.format, halfKey.width, halfKey.height, halfKey.levels);
            std::uint32_t dstBankIdx = FindBankWithFreeSlice(halfKey);
            if (dstBankIdx == kInvalidBank && allowNewHalfBank && halfSliceBytes > 0ull) {
                dstBankIdx = AllocateBank(halfKey, halfSliceBytes, false, 4u);
            }
            if (dstBankIdx != kInvalidBank && halfSliceBytes > 0ull) {
                Bank& dstBank = m_banks[dstBankIdx];
                const std::uint32_t dstSlice = dstBank.freeSlices.back();
                dstBank.freeSlices.pop_back();
                ++dstBank.usedCount;

                for (UINT m = 0u; m < halfKey.levels; ++m) {
                    const UINT dstSub = D3D11CalcSubresource(m, dstSlice, halfKey.levels);
                    const UINT srcSub = D3D11CalcSubresource(m + 1u, srcSlice, srcKey.levels);
                    ctx->CopySubresourceRegion(
                        dstBank.texture.Get(), dstSub, 0u, 0u, 0u,
                        srcBank.texture.Get(), srcSub, nullptr);
                }

                --srcBank.usedCount;
                srcBank.quarantine.push_back({srcSlice, m_currentFrame + kStreamMatQuarantineFrames});
                m_residentPayloadBytes -= srcBytes;
                m_residentPayloadBytes += halfSliceBytes;

                victim.bankIdx = dstBankIdx;
                victim.slice = dstSlice;
                victim.key = halfKey;
                victim.payloadBytes = halfSliceBytes;
                victim.lastDemotedFrame = m_currentFrame;
                victim.atFullRes = false;

                m_cpuKeys[bestKey] = PackStreamKey(dstBankIdx, dstSlice, isSnorm);
                m_keysDirty = true;
                ++m_demotedMip0Total;
                if (scheduledReclaimBytes != nullptr) {
                    if (neededKey != nullptr && srcBank.key == *neededKey) {
                        *scheduledReclaimBytes = srcBytes;
                    } else if (srcBank.usedCount == 0u) {
                        *scheduledReclaimBytes = srcBank.allocatedBytes;
                    } else {
                        *scheduledReclaimBytes = 0ull;
                    }
                }
                return true;
            }
        }
    }

    // Fall back to zero-pop-in .satl (key = 0) and quarantine the old slice.
    --srcBank.usedCount;
    srcBank.quarantine.push_back({srcSlice, m_currentFrame + kStreamMatQuarantineFrames});
    m_residentPayloadBytes -= srcBytes;
    victim = {};
    m_cpuKeys[bestKey] = 0u;
    m_keysDirty = true;
    ++m_evictedTotal;
    if (recordDenial) {
        (void)RecordDenial(bestKey, DenialReason::Budget, denialsThisPass);
    }
    if (scheduledReclaimBytes != nullptr) {
        if (neededKey != nullptr && srcBank.key == *neededKey) {
            *scheduledReclaimBytes = srcBytes;
        } else if (srcBank.usedCount == 0u) {
            *scheduledReclaimBytes = srcBank.allocatedBytes;
        } else {
            *scheduledReclaimBytes = 0ull;
        }
    }
    return true;
}

void MaterialStreamCache::UploadSliceMips(
    ID3D11DeviceContext* ctx,
    Bank& bank,
    std::uint32_t slice,
    std::span<const std::uint8_t> payload) const noexcept {
    const std::uint8_t* mipPtr = payload.data();
    UINT mw = bank.key.width;
    UINT mh = bank.key.height;
    for (UINT m = 0u; m < bank.key.levels; ++m) {
        const std::uint64_t rowPitch = ComputeDdsMipPitch(bank.key.format, mw);
        const std::uint64_t mipBytes = ComputeDdsMipBytes(bank.key.format, mw, mh);
        const UINT sub = D3D11CalcSubresource(m, slice, bank.key.levels);
        ctx->UpdateSubresource(
            bank.texture.Get(),
            sub,
            nullptr,
            mipPtr,
            static_cast<UINT>(rowPitch),
            static_cast<UINT>(mipBytes));
        mipPtr += mipBytes;
        mw = std::max(1u, mw / 2u);
        mh = std::max(1u, mh / 2u);
    }
}

} // namespace snan::viewer
