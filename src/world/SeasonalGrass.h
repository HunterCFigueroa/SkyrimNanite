#pragma once
#include "LandSurface.h"
#include <memory>
#include <unordered_map>

namespace snan::world {
// VTXT coverage before the renderer's diffuse validation and layer normalization.
struct GrassQuadrant {
    std::array<uint32_t, 8> layers{};
    std::array<std::vector<uint8_t>, 8> paint; // 0..255, empty for base and unpainted layers.
};
using GrassTile = std::array<GrassQuadrant, 4>;
struct GrassLandscape {
    struct Model {
        std::string path;
        uint8_t density{};
    };
    std::map<LandCoord, std::shared_ptr<const GrassTile>> tiles;
    std::unordered_map<uint32_t, Model> models;
    std::unordered_map<uint32_t, std::vector<uint32_t>> grasses; // LTEX -> GNAM, including empty lists.
};
struct SeasonalGrass {
    std::shared_ptr<const GrassLandscape> land;
    std::unordered_map<uint32_t, uint32_t> swaps;
    uint64_t inputs{}; // Plugin contents, season, settings and swap files.
    bool Active() const { return land && !land->tiles.empty() && !swaps.empty(); }
};
}
