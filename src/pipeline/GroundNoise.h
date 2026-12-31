#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace snan::pipeline {
// The game multiplies its coarse distant ground by a noise texture, but not the real ground that replaces
// it. With a dark noise the ground turns pale as you come close. Return the same pattern as a DDS whose
// average leaves the colour alone. Takes square RGBA8 texels and uses red, like the game.
// A texture that came out of here comes back the same, so a mod can be rebuilt on top of itself.
inline constexpr float kGroundNoiseRipple = .08f; // standard deviation of the brightness that stays
std::vector<uint8_t> NormalizeGroundNoise(std::span<const uint8_t> rgba, uint32_t side);
// What the game multiplies ordinary ground by at one noise value. Bright ground, such as snow, gets less of it.
constexpr float GroundNoiseMultiplier(float noise) { return .8333333f * noise + .37f; }
// The average brightness that a noise leaves on ordinary ground. Below kGroundNoiseDark the change is
// plain to see where the real ground begins.
inline constexpr float kGroundNoiseDark = .92f;
// Only ground that a tool like xLODGen painted has the true colours to begin with. The game's own tiles were
// made together with its dark noise. origin is the file or archive that a tile comes from.
bool PaintedByGame(const std::filesystem::path& origin);
float GroundNoiseBrightness(std::span<const uint8_t> rgba, uint32_t side);
struct GroundBlockLuminance {
    float tileLuma{};
    float nearLuma{};
};
// Median distant-tile / near-landscape brightness ratio across non-snow, non-black blocks.
std::optional<float> MedianGroundTileRatio(std::span<const GroundBlockLuminance> blocks,
                                           size_t* usedBlocks = nullptr);
enum class GroundNoiseDecision {
    Normalize,
    KeepGameGround,
    KeepTunedGround,
    AlreadyBright,
};
// Under --dark-ground-noise, normalize dark noise only when evening improves distant-to-near
// brightness parity. Preserves vanilla ground and xLODGen tiles already brightened to offset dark noise
// (e.g., LoreRim + HD Terrain Noise), while fixing untuned xLODGen + dark noise (e.g., Nolvus + Vivid).
GroundNoiseDecision DecideGroundNoise(bool onlyDarkNoise, bool gameGround, float brightness,
                                      std::optional<float> tileToNearRatio = std::nullopt);
} // namespace snan::pipeline
