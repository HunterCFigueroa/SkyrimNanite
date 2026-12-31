#include "GroundNoise.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace snan::pipeline {
bool PaintedByGame(const std::filesystem::path& origin) {
    auto name = origin.filename().wstring();
    for (auto& c : name)
        if (c >= L'A' && c <= L'Z') c = wchar_t(c + 32);
    return name.starts_with(L"skyrim - ") && name.ends_with(L".bsa");
}
float GroundNoiseBrightness(std::span<const uint8_t> rgba, uint32_t side) {
    const size_t n = size_t(side) * side;
    if (!n || rgba.size() < n * 4) throw std::invalid_argument("Invalid ground noise");
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += rgba[i * 4];
    return GroundNoiseMultiplier(float(sum / (255. * n)));
}
std::optional<float> MedianGroundTileRatio(std::span<const GroundBlockLuminance> blocks, size_t* usedBlocks) {
    std::vector<float> ratios;
    ratios.reserve(blocks.size());
    for (const auto& b : blocks) {
        // Skip void/black blocks and snowy/partly-snowy blocks (Skyrim reduces noise darkening on snow).
        if (!std::isfinite(b.tileLuma) || !std::isfinite(b.nearLuma)) continue;
        if (b.nearLuma <= 0.03f || b.nearLuma >= 0.30f || b.tileLuma <= 0.03f || b.tileLuma >= 0.50f) continue;
        ratios.push_back(b.tileLuma / b.nearLuma);
    }
    if (usedBlocks) *usedBlocks = ratios.size();
    if (ratios.empty()) return std::nullopt;
    std::sort(ratios.begin(), ratios.end());
    const size_t mid = ratios.size() / 2;
    return (ratios.size() & 1u) ? ratios[mid] : 0.5f * (ratios[mid - 1] + ratios[mid]);
}
GroundNoiseDecision DecideGroundNoise(bool onlyDarkNoise, bool gameGround, float brightness,
                                      std::optional<float> tileToNearRatio) {
    if (!onlyDarkNoise) return GroundNoiseDecision::Normalize;
    if (gameGround) return GroundNoiseDecision::KeepGameGround;
    if (!(std::isfinite(brightness) && brightness > 0.f && brightness < kGroundNoiseDark))
        return GroundNoiseDecision::AlreadyBright;
    if (tileToNearRatio && std::isfinite(*tileToNearRatio) && *tileToNearRatio > 0.f) {
        const float rawErr = std::abs(std::log(*tileToNearRatio * brightness));
        const float evenErr = std::abs(std::log(*tileToNearRatio));
        // Only replace the game's noise when evening meaningfully improves distant-to-near parity.
        if (evenErr + 0.05f >= rawErr) return GroundNoiseDecision::KeepTunedGround;
    }
    return GroundNoiseDecision::Normalize;
}
std::vector<uint8_t> NormalizeGroundNoise(std::span<const uint8_t> rgba, uint32_t side) {
    const size_t n = size_t(side) * side;
    if (!std::has_single_bit(side) || side > 4096 || rgba.size() < n * 4) throw std::invalid_argument("Invalid ground noise");
    double sum = 0, squares = 0;
    for (size_t i = 0; i < n; ++i) {
        const double v = rgba[i * 4] / 255.;
        sum += v;
        squares += v * v;
    }
    const double mean = sum / n, deviation = std::sqrt(std::max(0., squares / n - mean * mean));
    const double want = (1. - .37) / .8333333, allowed = kGroundNoiseRipple / .8333333;
    // One step of rounding must not shrink the pattern again on a second pass.
    const double scale = deviation > allowed * 1.02 ? allowed / deviation : 1.;
    auto value = [&](size_t i, double centre) { return std::clamp((rgba[i * 4] / 255. - mean) * scale + centre, 0., 1.); };
    // The brightest spots clip, so look for the centre that still gives the right average.
    double low = 0., high = 2.;
    for (int step = 0; step < 24; ++step) {
        const double centre = (low + high) / 2;
        double total = 0;
        for (size_t i = 0; i < n; ++i) total += value(i, centre);
        (total / n < want ? low : high) = centre;
    }
    std::vector<float> level(n);
    for (size_t i = 0; i < n; ++i) level[i] = float(value(i, (low + high) / 2));

    const uint32_t mips = uint32_t(std::bit_width(side));
    uint32_t header[32]{0x20534444u, 124, 0x2100f, side, side, side * 4, 0, mips};
    header[19] = 32, header[20] = 0x41, header[22] = 32;
    header[23] = 0xff, header[24] = 0xff00, header[25] = 0xff0000, header[26] = 0xff000000;
    header[27] = 0x401008;
    std::vector<uint8_t> dds(sizeof(header));
    std::memcpy(dds.data(), header, sizeof(header));
    for (uint32_t size = side; ; size /= 2) {
        for (const float v : level) {
            const auto q = uint8_t(v * 255.f + .5f);
            dds.insert(dds.end(), {q, q, q, uint8_t(255)});
        }
        if (size == 1) return dds;
        const uint32_t half = size / 2;
        std::vector<float> next(size_t(half) * half);
        for (uint32_t y = 0; y < half; ++y)
            for (uint32_t x = 0; x < half; ++x) {
                const float* a = &level[size_t(2 * y) * size + 2 * x];
                next[size_t(y) * half + x] = (a[0] + a[1] + a[size] + a[size + 1]) * .25f;
            }
        level = std::move(next);
    }
}
} // namespace snan::pipeline
