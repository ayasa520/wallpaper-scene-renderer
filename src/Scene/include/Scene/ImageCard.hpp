#pragma once

#include <array>
#include <cstdint>

namespace wallpaper
{

// A vertex shader can address the corners by ID. Keep both attributes in
// row-major order even when resizing a retained card. The index order gives
// both triangles the same front face and the bottom-left/top-right diagonal.
inline constexpr std::array<uint16_t, 6> ImageCardIndices { 3, 1, 2, 2, 1, 0 };

inline constexpr std::array<float, 12> ImageCardPositions(float width, float height) {
    const float x = width * 0.5f;
    const float y = height * 0.5f;
    return { -x, y, 0.0f, x, y, 0.0f, -x, -y, 0.0f, x, -y, 0.0f };
}

// The inset is measured in texture pixels, independent of the layer transform.
inline std::array<float, 8> ImageCardTexCoords(float width = 1, float height = 1,
                                              float contentWidth = 1, float contentHeight = 1,
                                              bool insetEdges = false) {
    if (width <= 0 || height <= 0 || contentWidth <= 0 || contentHeight <= 0)
        return { 0, 0, 1, 0, 0, 1, 1, 1 };
    const float inset = insetEdges ? 0.15f : 0.0f;
    const float left = inset / width;
    const float top = inset / height;
    // Normalize first. Subtracting in texture pixels can round the far
    // edge differently and shift filtered samples near a color boundary.
    const float right = contentWidth / width - left;
    const float bottom = contentHeight / height - top;
    return { left, top, right, top, left, bottom, right, bottom };
}

struct ImageCardMapping {
    std::array<float, 8> direct = ImageCardTexCoords();
    std::array<float, 8> source = ImageCardTexCoords();
    std::array<float, 8> output = ImageCardTexCoords();
};

// A private source removes allocation padding at texel centers. Applying the
// display inset there would filter the source twice and soften magnified
// images even for an identity effect. The final pass covers the whole private
// target, but measures its edge inset in the original texture's pixels.
inline ImageCardMapping ResolveImageCardMapping(float width, float height,
                                                float contentWidth, float contentHeight,
                                                bool noPadding) {
    return {
        .direct = ImageCardTexCoords(width, height, contentWidth, contentHeight, !noPadding),
        .source = ImageCardTexCoords(width, height, contentWidth, contentHeight),
        .output = ImageCardTexCoords(width, height, width, height, true),
    };
}

} // namespace wallpaper
