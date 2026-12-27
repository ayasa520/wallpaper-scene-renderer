#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>

namespace wallpaper
{

// The draw owns the history. Reflection and main draws of a sprite may
// see different depth attachments even though they share the same node.
struct SpriteProbe {
    double left, top, right, bottom;
    float  depth;
    bool   distant;
};

struct SpriteProbeFrame {
    std::optional<uint64_t>    visiblePixels;
    std::optional<SpriteProbe> next;
};

// A sprite's visibility probe covers a smaller rectangle than the card.
// Count covered pixel centers after clipping to the viewport. Snapping both
// edges independently preserves the half-open rasterization rule on ties.
inline uint32_t SpriteProbeSpan(double center, double span, uint32_t extent) {
    const auto boundary = [extent](double edge) {
        const double snapped = std::nearbyint(edge * 256.0) / 256.0;
        return static_cast<uint32_t>(std::clamp(std::ceil(snapped - 0.5), 0.0, double(extent)));
    };
    return boundary(center + span * 0.5) - boundary(center - span * 0.5);
}

inline float SpriteCoverage(double x, double y, double depth, double focalLength,
                            double width, double height, double probeScale,
                            uint32_t viewportWidth, uint32_t viewportHeight,
                            SpriteProbeFrame* frame = nullptr, double depthBufferValue = 0,
                            bool distant = false, double imageHeightRatio = 1.0) {
    if (!(depth > 0) || !(probeScale > 0) || !viewportWidth || !viewportHeight ||
        !(imageHeightRatio > 0) || !std::isfinite(imageHeightRatio) ||
        !std::isfinite(depth) || !std::isfinite(probeScale) ||
        !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(focalLength) ||
        !std::isfinite(width) || !std::isfinite(height)) return 0;
    const double unit = focalLength * probeScale / (10.0 * depth);
    const auto spanX = unit * width * width;
    // Authored scale affects both the card and the probe. The image aspect
    // belongs to the card only, and cancels out when normalizing its area.
    const auto spanY = unit * height * height * imageHeightRatio;
    if (frame && std::isfinite(depthBufferValue)) {
        const auto u = [viewportWidth](double edge) {
            return std::clamp(edge / viewportWidth, 0.0, 1.0);
        };
        const auto v = [viewportHeight](double edge) {
            return std::clamp(edge / viewportHeight, 0.0, 1.0);
        };
        frame->next = SpriteProbe { u(x - spanX * 0.5), v(y - spanY * 0.5),
                                    u(x + spanX * 0.5), v(y + spanY * 0.5),
                                    static_cast<float>(std::clamp(depthBufferValue, 0.0, 1.0)),
                                    distant };
    }
    // The first frame and devices without a precise query use the visible
    // portion of the rectangle. Later frames can use the depth-tested count.
    const uint64_t pixels = frame && frame->visiblePixels
        ? *frame->visiblePixels
        : uint64_t(SpriteProbeSpan(x, spanX, viewportWidth)) *
              SpriteProbeSpan(y, spanY, viewportHeight);
    // Visibility accumulates in pairs of samples. Use the projected depth,
    // not the distance to the eye, so lateral movement keeps a constant gain.
    const auto pairs = pixels / 2;
    if (!pairs) return 0;
    const double gain = 16.0 * depth / (viewportHeight * probeScale);
    const double area = 2.0 * static_cast<double>(pairs) / imageHeightRatio;
    return static_cast<float>(std::min(1.0, area * gain * gain / probeScale));
}

} // namespace wallpaper
