#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <span>
#include <stop_token>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace snan::world {
// A zero value disables shortcuts. Only the cooker persists these local file identities.
struct SourceIdentity {
    uint64_t volume{};
    std::array<uint64_t, 2> fileId{};
    uint64_t size{}, created{}, changed{}, written{};
    uint64_t archiveRange{}, archiveFlags{};
    bool operator==(const SourceIdentity&) const = default;
};
enum class SourceRead { Failed, Read, Identical };

struct SourceOmit { uint64_t keep{}, skip{}; };
using SourceOmitRange = std::function<SourceOmit(std::span<uint8_t> head, uint64_t fileSize)>;

// Optional scratch for a sequence of compressed reads on one worker. Each buffer
// retains at most limit bytes. Larger entries use the usual temporary storage.
class ArchiveScratch {
public:
    explicit ArchiveScratch(size_t maxBytes) : limit(maxBytes) {}
private:
    friend class BsaReader;
    friend class VirtualFileSystem;
    size_t limit;
    std::vector<uint8_t> stored, decoded;
};

struct PathHash {
    using is_transparent = void;
    size_t operator()(std::string_view path) const noexcept;
};

// Returns an empty string for absolute paths, traversal or invalid path components.
std::string NormalizeVirtualPath(std::string_view path);

class BsaReader {
public:
    explicit BsaReader(const std::filesystem::path& archive);
    bool Exists(std::string_view path) const;
    bool ReadFile(std::string_view path, std::vector<uint8_t>& outBytes) const;
    // Normalized leaf names in this directory, in deterministic order. Never recursive.
    std::vector<std::string> FilesIn(std::string_view directory) const;

private:
    friend class VirtualFileSystem;
    struct Selection;
    struct Entry {
        uint32_t offset, size;
        bool compressed;
    };
    // The bulk reader emits the archive directory directly into the parts
    // of the VFS index. Standalone and selective readers keep a private map.
    static constexpr size_t indexParts = 32;
    static size_t partOf(std::string_view key) { return PathHash{}(key) >> 32 & (indexParts - 1); }
    using Directory = std::array<std::vector<std::pair<std::string_view, Entry>>, indexParts>;
    BsaReader(const std::filesystem::path& archive, const Selection* selection, Directory* bulk = nullptr);
    bool ReadEntry(const Entry& entry, std::vector<uint8_t>& out) const;
    // Adds the entry to the identity of its opened archive. False if the archive has none.
    bool Stamp(const Entry& entry, SourceIdentity& archive) const;
    bool DecodeEntry(const Entry& entry, std::span<const uint8_t> stored, std::vector<uint8_t>& out,
                     const SourceOmitRange* omit = nullptr, ArchiveScratch* scratch = nullptr) const;
    std::filesystem::path archive_;
    SourceIdentity mounted_{};
    uint32_t version_{};
    bool embedNames_{};
    // A big profile has over a million entries. One block holds the names of an archive. It stands behind
    // the table, since an assignment replaces the members in their order and can still look at the old keys.
    std::unordered_map<std::string_view, Entry, PathHash> entries_;
    std::shared_ptr<const std::string> names_;
};

class VirtualFileSystem {
public:
    struct FileRange { uint64_t offset{}, size{}; };
    using SelectRange = std::function<FileRange(std::span<const uint8_t> header, uint64_t fileSize)>;
    // Loose roots are highest-priority first. Archives mount in load order (last wins).
    void MountLooseRoot(const std::filesystem::path& root);
    void MountIndexedLooseRoots(std::span<const std::filesystem::path> rootsHighestFirst,
                                std::span<const std::string_view> subdirsToIndex);
    // Calls profileReady after the root files and seasons have been indexed,
    // before traversing the remaining asset folders.
    void MountIndexedLooseRoots(std::span<const std::filesystem::path> rootsHighestFirst,
                                std::span<const std::string_view> subdirsToIndex,
                                const std::function<void()>& profileReady);
    const auto& IndexedLoose() const { return indexedLoose_; }
    // True only if the winning loose file already had this future write time
    // and size when indexed, before the cooker read the assets.
    bool MatchesFutureStamp(const std::string& key, uint64_t size, uint64_t written) const;
    void MountArchive(const std::filesystem::path& archive);
    // The same for several, reading their indices in parallel. Returns one error per archive, empty if it
    // mounted. Strict throws the first error instead.
    std::vector<std::string> MountArchives(std::span<const std::filesystem::path> archives, bool strict);
    // For a small, optional, read-only set (e.g. exterior glow maps). Use the
    // same loose-first / last-archive-wins priority without indexing all BSAs.
    // Ignores invalid archives. On cancellation discard this VFS.
    void MountOptionalFiles(std::span<const std::filesystem::path> archives,
                            std::span<const std::string> files, std::stop_token stop = {});
    // Optional: leave out part of a file that the caller never looks at. Sees (and may patch) the first
    // bytes, and names how many of them to keep and how many bytes after those to leave out.
    using Omit = SourceOmit;
    using OmitRange = SourceOmitRange;
    // Identical leaves outBytes untouched. Unsupported identities always fall back to reading the bytes.
    SourceRead ReadOrMatch(std::string_view path, std::vector<uint8_t>& outBytes,
                           SourceIdentity& current, const SourceIdentity* previous,
                           const OmitRange* omit = nullptr, ArchiveScratch* scratch = nullptr) const;
    // Brings what ReadOrMatch would read into the memory cache of Windows. Quietly does nothing if it can't.
    void Warm(std::string_view path, const OmitRange* omit = nullptr) const;
    // Identity of the winning file without reading it. False if there is none, or if it cannot be told
    // from a changed one, such as on a network drive.
    bool Identify(std::string_view path, SourceIdentity& current) const;
    bool Exists(std::string_view path) const;
    // The winning file, or the archive that holds it. Empty if there is none.
    std::filesystem::path Origin(std::string_view path) const;
    bool ReadFile(std::string_view path, std::vector<uint8_t>& outBytes) const;
    // Select a nonempty byte range from the winning file after seeing its prefix.
    // Compressed archive entries still need full decoding. readBytes counts the
    // bytes requested from the underlying stream, not physical disk traffic.
    bool ReadSelected(std::string_view path, std::span<uint8_t> prefix, const SelectRange& select,
                      std::vector<uint8_t>& out, uint64_t& readBytes) const;

    static void ApplyOmit(const OmitRange& omit, std::vector<uint8_t>& bytes);

private:
    struct Resolved {
        std::filesystem::path physical;
        const BsaReader* archive{};
        const BsaReader::Entry* entry{};
    };
    Resolved Resolve(const std::string& key) const;
    std::vector<std::filesystem::path> roots_;
    std::unordered_map<std::string, std::filesystem::path> indexedLoose_;
    struct FileStamp { uint64_t size, written; };
    std::unordered_map<std::filesystem::path, FileStamp> futureStamps_;
    // Which archive has the winning entry. In parts, so that several threads can fill it.
    struct Location {
        uint32_t archive;
        BsaReader::Entry entry;
    };
    const Location* findArchive(std::string_view key) const;
    void index(size_t archive);
    // Its keys are the names in the archives, which stand behind it for the same reason as in there.
    std::array<std::unordered_map<std::string_view, Location, PathHash>, BsaReader::indexParts> archiveIndex_;
    std::deque<BsaReader> archives_; // Never moved, their tables are large.
};
}

