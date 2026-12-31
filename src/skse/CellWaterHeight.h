#pragma once
// The height of the game's own distant water in every exterior cell of one worldspace.
//
// Terrain LOD draws water as flat quads, one or more per cell, exactly at the cell's height: CELL XCLW, or the
// worldspace's default (WRLD DNAM) where the cell has none. WRLD NAM4 is only the height of the sea.
//
// TESWorldSpace::cellMap cannot supply this. The game creates most exterior cells on demand, and how many exist
// after loading depends on the load order (1 or 12 of KatariahWorld's 12 cells in two LoreRim profiles). The
// plugins always have every cell, and nothing here has to be stored in the distant cache.
#include "core/MappedFile.h"
#include "core/Parallel.h"
#include "viewer/D3D11NaniteRenderer.h"
#include "world/BsaReader.h"
#include "world/Mo2Profile.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// From miniz, which the pipeline library already links. Its headers (world/Inflate.h) are private to that library.
extern "C" std::size_t tinfl_decompress_mem_to_mem(void* out, std::size_t outSize, const void* in, std::size_t inSize,
                                                   int flags);

namespace snan::skse {
struct CellWaterHeights {
    static constexpr float kNone = std::numeric_limits<float>::lowest(); // below every surface
    std::vector<float> heights; // by viewer::CellGridIndex, or empty when the plugins have no cell of this world
    float standard{kNone};      // of cells without their own height
    unsigned cells{}, own{};    // inside the window, and those with their own height
    unsigned skipped{};         // plugins that could not be read
    std::vector<std::string> problems; // "<plugin>: <record>: <reason>" of those, in load order
};

// The records of one plugin that matter here. FormIDs are the engine's.
class CellWaterPlugin {
  public:
    using Bytes = std::span<const std::uint8_t>;
    using Slots = std::unordered_map<std::string, std::uint32_t>; // normalized file name to FormID prefix
    struct World {
        std::uint32_t id{}, landParent{};
        std::optional<float> water;
    };
    struct Cell {
        std::int32_t x{}, y{};
        std::optional<float> water; // none uses the worldspace's default
    };
    std::vector<World> worlds; // every worldspace, because the default can come from a parent
    std::vector<Cell> cells;   // of the target only

    CellWaterPlugin() = default;
    CellWaterPlugin(Bytes file, const std::string& name, std::uint32_t target, const Slots& slots,
                    const world::PluginNames& names)
        : target_(target) {
        const auto head = Next(file);
        if (head.type != Tag("TES4")) throw std::runtime_error("Missing TES4");
        bool complete = true;
        Subrecords(head, [&](std::uint32_t id, Bytes v) {
            if (id != Tag("MAST")) return;
            const auto end = std::ranges::find(v, std::uint8_t{});
            const auto it = slots.find(names.Match({reinterpret_cast<const char*>(v.data()), std::size_t(end - v.begin())}));
            if (it == slots.end()) complete = false;
            else masters_.push_back(it->second);
        });
        // The game ignores a plugin without its master. So does the scan behind the cache.
        if (!complete) return;
        masters_.push_back(slots.at(name));
        while (!file.empty()) {
            const auto group = Next(file);
            if (group.type == Tag("GRUP") && group.form == 0 && group.flags == Tag("WRLD")) Walk(group.data);
        }
    }

  private:
    struct Record {
        std::uint32_t type{}, flags{}, form{}; // a group's label and kind
        Bytes data;
    };
    std::uint32_t target_{};
    std::vector<std::uint32_t> masters_; // in MAST order, then this file
    std::vector<std::uint8_t> scratch_;

    static constexpr std::uint32_t Tag(const char (&s)[5]) {
        return std::uint32_t(s[0]) | std::uint32_t(s[1]) << 8 | std::uint32_t(s[2]) << 16 | std::uint32_t(s[3]) << 24;
    }
    template <class T> static T Field(Bytes bytes, std::size_t offset = 0) {
        if (offset > bytes.size() || sizeof(T) > bytes.size() - offset) throw std::runtime_error("Truncated field");
        T value;
        std::memcpy(&value, bytes.data() + offset, sizeof(T));
        return value;
    }
    static Record Next(Bytes& bytes) {
        Record r{Field<std::uint32_t>(bytes), Field<std::uint32_t>(bytes, 8), Field<std::uint32_t>(bytes, 12), {}};
        std::size_t size = Field<std::uint32_t>(bytes, 4);
        const bool group = r.type == Tag("GRUP"); // its size includes the header
        if (bytes.size() < 24 || (group && size < 24)) throw std::runtime_error("Truncated record");
        if (group) size -= 24;
        bytes = bytes.subspan(24);
        if (size > bytes.size()) throw std::runtime_error("Record exceeds its group");
        r.data = bytes.first(size);
        bytes = bytes.subspan(size);
        return r;
    }
    template <class F> void Subrecords(const Record& record, F&& visit) {
        auto bytes = record.data;
        if (record.flags & 0x40000u) {
            scratch_.resize(Field<std::uint32_t>(bytes));
            bytes = bytes.subspan(4);
            constexpr int kZlibWithChecksum = 1 | 8; // TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_COMPUTE_ADLER32
            if (tinfl_decompress_mem_to_mem(scratch_.data(), scratch_.size(), bytes.data(), bytes.size(),
                                            kZlibWithChecksum) != scratch_.size()) {
                // Name the record, as the scan behind the cache does, so a player can find it in xEdit.
                char sig[5]{};
                std::memcpy(sig, &record.type, 4);
                for (char* c = sig; c != sig + 4; ++c)
                    if (*c < 32 || *c > 126) *c = '?';
                throw std::runtime_error(std::format("{} {:08X}: Damaged compressed record", sig, record.form));
            }
            bytes = scratch_;
        }
        std::optional<std::uint32_t> extended;
        while (!bytes.empty()) {
            const auto id = Field<std::uint32_t>(bytes);
            const std::size_t size = extended ? *extended : Field<std::uint16_t>(bytes, 4);
            extended.reset();
            bytes = bytes.subspan(6);
            if (size > bytes.size()) throw std::runtime_error("Truncated subrecord");
            if (id == Tag("XXXX")) extended = Field<std::uint32_t>(bytes.first(size));
            else visit(id, bytes.first(size));
            bytes = bytes.subspan(size);
        }
    }
    // The same rule as the scanner. An index past the masters means this file, also in merged plugins.
    std::uint32_t Resolve(std::uint32_t id) const {
        if (!id) return 0;
        const auto index = id >> 24;
        const auto prefix = index < masters_.size() ? masters_[index] : masters_.back();
        return prefix | (id & (prefix >= 0xfe000000u ? 0xfffu : 0xffffffu));
    }
    // The game reads FLT_MAX and 4294953216, both in Skyrim.esm, as "the worldspace's height".
    static std::optional<float> Height(float z) {
        return z < 2147483600.f ? std::optional(z) : std::nullopt;
    }
    void Walk(Bytes bytes) {
        while (!bytes.empty()) {
            const auto r = Next(bytes);
            if (r.type == Tag("GRUP")) {
                // World children, then blocks and sub-blocks. The groups below a cell hold only references and land.
                if (r.form == 1 ? Resolve(r.flags) == target_ : r.form == 4 || r.form == 5) Walk(r.data);
            } else if (r.type == Tag("WRLD") && !(r.flags & 0x20u)) {
                World w{Resolve(r.form)};
                std::uint32_t parent = 0, inherit = 0;
                Subrecords(r, [&](std::uint32_t id, Bytes v) {
                    if (id == Tag("WNAM")) parent = Resolve(Field<std::uint32_t>(v));
                    else if (id == Tag("PNAM")) inherit = Field<std::uint16_t>(v);
                    else if (id == Tag("DNAM")) w.water = Height(Field<float>(v, 4));
                });
                if (inherit & 1u) w.landParent = parent; // TESWorldSpace::GetDefaultWaterHeight follows land data
                worlds.push_back(w);
            } else if (r.type == Tag("CELL") && !(r.flags & 0x420u)) { // not deleted, not the persistent cell
                Cell c;
                bool grid = false;
                Subrecords(r, [&](std::uint32_t id, Bytes v) {
                    if (id == Tag("XCLC")) {
                        c.x = Field<std::int32_t>(v);
                        c.y = Field<std::int32_t>(v, 4);
                        grid = true;
                    } else if (id == Tag("XCLW")) {
                        c.water = Height(Field<float>(v));
                    }
                });
                if (grid) cells.push_back(c);
            }
        }
    }
};

// Files in load order. `full` and `light` hold their normalized names by engine slot. A damaged plugin is left
// out. Then its cells keep the height of the plugin before it. An empty result also means the scan was stopped.
inline CellWaterHeights ReadCellWaterHeights(std::span<const std::filesystem::path> files,
                                             std::span<const std::string> full, std::span<const std::string> light,
                                             std::uint32_t target, std::stop_token stop = {}) {
    CellWaterPlugin::Slots slots;
    world::PluginNames names;
    const auto add = [&](std::span<const std::string> list, std::uint32_t base, unsigned shift) {
        for (std::size_t i = 0; i < list.size(); ++i) {
            slots.emplace(list[i], base | std::uint32_t(i) << shift);
            names.Add(list[i]);
        }
    };
    add(full, 0u, 24u);
    add(light, 0xfe000000u, 12u);

    CellWaterHeights result;
    std::vector<CellWaterPlugin> plugins(files.size());
    std::vector<std::string> problems(files.size());
    std::atomic_uint skipped{};
    ParallelFor(files.size(), 8, [&](std::size_t i) {
        if (stop.stop_requested()) return;
        try {
            const auto text = files[i].filename().u8string();
            const auto name = world::NormalizeVirtualPath({reinterpret_cast<const char*>(text.data()), text.size()});
            std::optional<MappedFile> mapping;
            try { mapping.emplace(files[i]); }
            catch (const std::system_error&) {} // some virtual files, or one that another program has open for writing
            std::vector<std::uint8_t> copy;
            if (!mapping) {
                std::ifstream in(files[i], std::ios::binary | std::ios::ate);
                if (!in) throw std::runtime_error("Missing file");
                copy.resize(static_cast<std::size_t>(in.tellg()));
                if (!in.seekg(0).read(reinterpret_cast<char*>(copy.data()), std::streamsize(copy.size())))
                    throw std::runtime_error("Read failed");
            }
            plugins[i] = CellWaterPlugin(mapping ? mapping->bytes() : CellWaterPlugin::Bytes(copy), name, target, slots, names);
        } catch (const std::exception& e) {
            ++skipped;
            try {
                const auto text = files[i].filename().u8string();
                problems[i] = std::string(reinterpret_cast<const char*>(text.data()), text.size()) + ": " + e.what();
            } catch (...) {}
        }
    });
    if (stop.stop_requested()) return {};
    result.skipped = skipped;
    for (auto& problem : problems)
        if (!problem.empty()) result.problems.push_back(std::move(problem));

    // The last plugin wins, for the whole record.
    std::unordered_map<std::uint32_t, CellWaterPlugin::World> worlds;
    std::vector<std::optional<CellWaterPlugin::Cell>> grid(std::size_t(viewer::kCellGridSide) * viewer::kCellGridSide);
    for (const auto& plugin : plugins) {
        for (const auto& w : plugin.worlds) {
            auto& known = worlds[w.id];
            const auto water = w.water ? w.water : known.water;
            known = w;
            known.water = water;
        }
        for (const auto& c : plugin.cells)
            if (const auto i = viewer::CellGridIndex(c.x, c.y); i != viewer::kInvalidCell) grid[i] = c;
    }
    auto owner = worlds.find(target);
    for (int depth = 0; owner != worlds.end() && owner->second.landParent && depth < 16; ++depth)
        owner = worlds.find(owner->second.landParent);
    if (owner != worlds.end()) result.standard = owner->second.water.value_or(CellWaterHeights::kNone);
    for (std::size_t i = 0; i < grid.size(); ++i) {
        if (!grid[i]) continue;
        if (result.heights.empty()) result.heights.assign(grid.size(), CellWaterHeights::kNone);
        result.heights[i] = grid[i]->water.value_or(result.standard);
        ++result.cells;
        result.own += grid[i]->water.has_value();
    }
    return result;
}
} // namespace snan::skse
