#pragma once

#include "viewer/PhotoTextures.h"
#include <array>
#include <atomic>
#include <compare>
#include <condition_variable>
#include <cstdint>
#include <d3d11.h>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <wrl/client.h>

namespace snan::viewer {

inline constexpr std::uint32_t kStreamMatSlots = 2u * pipeline::kMaxAtlasSlices;
inline constexpr std::uint32_t kStreamMatBanks = 32u;
inline constexpr std::uint32_t kStreamMatStripes = 16u;
inline constexpr std::uint32_t kStreamMatDemandWords = kStreamMatSlots * kStreamMatStripes;
inline constexpr std::uint32_t kStreamMatQuarantineFrames = 4u;
inline constexpr std::uint32_t kStreamMatKeySnormFlag = 0x8000u;
inline constexpr std::uint32_t kStreamMatKeySliceMask = 0x07FFu;
inline constexpr std::uint32_t kStreamMatMaxDenialsPerPass = 32u;
inline constexpr std::uint32_t kStreamMatMaxBackoffShift = 6u;
inline constexpr std::uint32_t kStreamMatStagingRing = 4u;

using MaterialSourceLoader = std::function<bool(
    const std::string& path,
    std::span<std::uint8_t> headBuf,
    const std::function<std::pair<std::uint64_t, std::uint64_t>(
        std::span<const std::uint8_t> head, std::uint64_t fileSize)>& choose,
    std::vector<std::uint8_t>& outBytes,
    std::uint64_t& outTransferred)>;

struct MaterialMipPlan {
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    UINT fullWidth = 0;
    UINT fullHeight = 0;
    UINT fullLevels = 0;
    UINT topWidth = 0;
    UINT topHeight = 0;
    UINT topLevels = 0;
    std::uint64_t fileOffset = 0;
    std::uint64_t payloadBytes = 0;
    bool isSnorm = false;
    bool valid = false;
};

[[nodiscard]] std::uint64_t ComputeDdsMipBytes(DXGI_FORMAT format, UINT width, UINT height) noexcept;
[[nodiscard]] std::uint64_t ComputeDdsMipChainBytes(DXGI_FORMAT format, UINT width, UINT height, UINT levels) noexcept;
[[nodiscard]] std::uint32_t ComputeMaterialBankSliceCapacity(std::uint64_t sliceBytes,
                                                             std::uint64_t remainingBudget,
                                                             std::uint64_t totalBudget,
                                                             bool singleSliceOnly = false,
                                                             std::uint32_t maxSlicesOverride = 0u) noexcept;
[[nodiscard]] MaterialMipPlan ParseDdsMipPlan(std::span<const std::uint8_t> header, std::uint64_t fileSize, UINT requestedDim) noexcept;

struct MaterialStreamStats {
    bool enabled = false;
    bool hasCatalog = false;
    std::uint32_t residentKeys = 0;
    std::uint32_t residentDiffuseKeys = 0;
    std::uint32_t residentNormalKeys = 0;
    std::uint32_t activeBanks = 0;
    std::uint32_t pendingReads = 0;
    std::uint32_t readyPayloads = 0;
    std::uint32_t deniedKeys = 0;
    std::uint32_t quarantinedSlices = 0;
    std::uint64_t bankAllocatedBytes = 0;
    std::uint64_t residentPayloadBytes = 0;
    std::uint64_t poolBudgetBytes = 0;
    std::uint64_t uploadBudgetBytesPerFrame = 0;
    std::uint64_t uploadedBytesTotal = 0;
    std::uint64_t uploadedBytesThisFrame = 0;
    std::uint64_t readBytesTotal = 0;
    std::uint64_t readErrorsTotal = 0;
    std::uint64_t streamedInTotal = 0;
    std::uint64_t evictedTotal = 0;
    std::uint64_t demotedMip0Total = 0;
    std::uint64_t banksReleasedTotal = 0;
    std::uint64_t feedbackReadbacks = 0;
    std::uint64_t feedbackDropped = 0;
};

class MaterialStreamCache {
public:
    MaterialStreamCache();
    ~MaterialStreamCache();

    MaterialStreamCache(const MaterialStreamCache&) = delete;
    MaterialStreamCache& operator=(const MaterialStreamCache&) = delete;

    bool Initialize(ID3D11Device* device,
                    std::uint64_t poolBudgetBytes,
                    std::uint64_t uploadBudgetBytesPerFrame,
                    std::string* outError = nullptr);
    void Shutdown() noexcept;

    void SetBudgets(std::uint64_t poolBudgetBytes, std::uint64_t uploadBudgetBytesPerFrame) noexcept;
    void SetFallbackDims(UINT diffuseDim, UINT normalDim) noexcept;
    void SetCatalog(std::shared_ptr<const PhotoCatalog> catalog, MaterialSourceLoader loader);
    void ClearCatalog() noexcept;

    [[nodiscard]] bool HasCatalog() const noexcept;
    [[nodiscard]] bool IsReady() const noexcept;
    [[nodiscard]] std::uint64_t BankAllocatedBytes() const noexcept;
    [[nodiscard]] MaterialStreamStats Stats() const noexcept;
    [[nodiscard]] bool ValidateInvariants(std::string* outReason = nullptr) const;

    [[nodiscard]] ID3D11ShaderResourceView* KeysSrv() const noexcept;
    [[nodiscard]] ID3D11UnorderedAccessView* DemandUav() const noexcept;
    void FillBankSrvs(std::array<ID3D11ShaderResourceView*, kStreamMatBanks>& out) const noexcept;
    void BindPixelResources(ID3D11DeviceContext* ctx) const noexcept;
    void UnbindPixelResources(ID3D11DeviceContext* ctx) const noexcept;

    void BeginFrame(ID3D11DeviceContext* ctx, std::uint64_t frameIndex, bool nonblocking);
    void EndFrame(ID3D11DeviceContext* ctx, std::uint64_t frameIndex);
    void FlushSync(ID3D11DeviceContext* ctx, std::uint32_t maxIterations = 8u);

private:
    struct BankKey {
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
        UINT width = 0;
        UINT height = 0;
        UINT levels = 0;
        auto operator<=>(const BankKey&) const noexcept = default;
    };

    struct QuarantineEntry {
        std::uint32_t slice = 0;
        std::uint64_t readyFrame = 0;
    };

    struct Bank {
        bool live = false;
        BankKey key{};
        std::uint32_t sliceCapacity = 0;
        std::uint64_t sliceBytes = 0;
        std::uint64_t allocatedBytes = 0;
        std::uint32_t usedCount = 0;
        std::vector<std::uint32_t> freeSlices;
        std::vector<QuarantineEntry> quarantine;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> texture;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> srv;
    };

    struct ResidentEntry {
        bool live = false;
        std::uint32_t bankIdx = 0;
        std::uint32_t slice = 0;
        BankKey key{};
        std::uint64_t payloadBytes = 0;
        std::uint64_t lastUsedFrame = 0;
        std::uint64_t lastDemotedFrame = (std::numeric_limits<std::uint64_t>::max)();
        bool isSnorm = false;
        bool atFullRes = false;
    };

    enum class DenialReason : std::uint8_t {
        None = 0,
        Budget,
        Permanent,
        TransientIo,
    };

    struct DenialState {
        DenialReason reason = DenialReason::None;
        std::uint32_t count = 0;
        std::uint64_t nextAllowedFrame = 0;
        BankKey deniedBankKey{};
        std::uint64_t deniedBytes = 0;
        UINT deniedRequestedDim = 0;
    };

    struct StagingSlot {
        Microsoft::WRL::ComPtr<ID3D11Buffer> buffer;
        std::uint64_t frameIndex = 0;
        bool pending = false;
    };

    struct ReadJob {
        std::uint64_t epoch = 0;
        std::uint32_t key = 0;
        UINT requestedDim = 0;
        bool normal = false;
    };

    struct ReadyPayload {
        std::uint64_t epoch = 0;
        std::uint32_t key = 0;
        UINT requestedDim = 0;
        bool normal = false;
        bool ok = false;
        bool permanentError = false;
        bool budgetRejected = false;
        bool accountedRead = false;
        MaterialMipPlan plan{};
        std::vector<std::uint8_t> bytes;
        std::uint64_t transferredBytes = 0;
    };

    void ResetResidencyAndStateLocked() noexcept;
    void StartWorker();
    void StopWorker() noexcept;
    void WorkerLoop();
    void WaitForWorkerIdle() const noexcept;
    [[nodiscard]] bool HasPendingWork() const noexcept;
    [[nodiscard]] bool AnyStagingPending() const noexcept;

    void ReclaimQuarantineAndEmptyBanks() noexcept;
    void WakeBudgetDeniedKeys() noexcept;
    void PollFeedback(ID3D11DeviceContext* ctx, bool nonblocking) noexcept;
    [[nodiscard]] bool RecordDenial(std::uint32_t key,
                                    DenialReason reason,
                                    std::uint32_t& denialsThisPass,
                                    bool ignorePassCap = false,
                                    const BankKey* deniedBankKey = nullptr,
                                    std::uint64_t deniedBytes = 0ull,
                                    UINT deniedRequestedDim = 0u) noexcept;
    void ClearDenial(std::uint32_t key) noexcept;

    [[nodiscard]] std::uint32_t FindBankWithFreeSlice(const BankKey& key) const noexcept;
    [[nodiscard]] bool CanPotentiallyAdmit(std::uint32_t key,
                                           std::uint32_t evictableCount,
                                           std::uint32_t firstEvictableKey) const noexcept;
    [[nodiscard]] std::uint32_t AllocateBank(const BankKey& key,
                                             std::uint64_t sliceBytes,
                                             bool singleSliceOnly = false,
                                             std::uint32_t maxSlicesOverride = 0u);
    void ReleaseBank(std::uint32_t bankIdx) noexcept;
    [[nodiscard]] bool TryDemoteOrEvictOne(ID3D11DeviceContext* ctx,
                                           std::uint32_t excludeKey,
                                           bool allowNewHalfBank,
                                           bool recordDenial,
                                           std::uint32_t& denialsThisPass,
                                           const BankKey* neededKey = nullptr,
                                           std::uint64_t* scheduledReclaimBytes = nullptr,
                                           bool ignoreVisibility = false);
    void UploadSliceMips(ID3D11DeviceContext* ctx,
                         Bank& bank,
                         std::uint32_t slice,
                         std::span<const std::uint8_t> payload) const noexcept;

    Microsoft::WRL::ComPtr<ID3D11Device> m_device;
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_keysBuffer;
    Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> m_keysSrv;
    Microsoft::WRL::ComPtr<ID3D11Buffer> m_demandBuffer;
    Microsoft::WRL::ComPtr<ID3D11UnorderedAccessView> m_demandUav;
    std::array<StagingSlot, kStreamMatStagingRing> m_staging{};

    std::array<Bank, kStreamMatBanks> m_banks{};
    std::vector<ResidentEntry> m_resident;
    std::vector<std::uint32_t> m_cpuKeys;
    std::vector<std::uint32_t> m_latestDemand;
    std::vector<std::uint8_t> m_inFlight;
    std::vector<std::uint32_t> m_inFlightDim;
    std::vector<DenialState> m_denials;

    bool m_initialized = false;
    bool m_keysDirty = false;
    bool m_wakeDenied = false;
    bool m_shrinkingBudget = false;
    std::atomic<bool> m_hasCatalog{false};
    std::atomic<UINT> m_diffuseFallbackDim{128u};
    std::atomic<UINT> m_normalFallbackDim{128u};

    std::uint64_t m_poolBudgetBytes = 0;
    std::uint64_t m_uploadBudgetBytesPerFrame = 0;
    std::uint64_t m_bankAllocatedBytes = 0;
    std::uint64_t m_residentPayloadBytes = 0;
    std::uint64_t m_currentFrame = 0;
    std::uint64_t m_lastFeedbackFrame = 0;
    std::uint64_t m_readCursor = 0;
    std::uint64_t m_writeCursor = 0;

    std::uint64_t m_uploadedBytesTotal = 0;
    std::uint64_t m_uploadedBytesThisFrame = 0;
    std::uint64_t m_readBytesTotal = 0;
    std::uint64_t m_readErrorsTotal = 0;
    std::uint64_t m_streamedInTotal = 0;
    std::uint64_t m_evictedTotal = 0;
    std::uint64_t m_demotedMip0Total = 0;
    std::uint64_t m_banksReleasedTotal = 0;
    std::uint64_t m_feedbackReadbacks = 0;
    std::uint64_t m_feedbackDropped = 0;

    mutable std::mutex m_workMutex;
    mutable std::condition_variable m_idleCv;
    std::condition_variable m_workCv;
    std::deque<ReadJob> m_pendingJobs;
    std::deque<ReadyPayload> m_readyQueue;
    std::uint64_t m_readyQueueBytes = 0;
    std::uint64_t m_workerPoolBudgetBytes = 0;
    std::shared_ptr<const PhotoCatalog> m_catalog;
    MaterialSourceLoader m_loader;
    std::uint64_t m_activeWorkerJobs = 0;
    std::uint64_t m_epoch = 1;
    bool m_stop = false;
    std::jthread m_worker;
};

} // namespace snan::viewer
