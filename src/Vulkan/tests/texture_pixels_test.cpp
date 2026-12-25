#include "TexturePixels.hpp"

#include <array>
#include <cassert>

using wallpaper::TextureFormat;
using wallpaper::vulkan::ExpandTextureRgba8;

int main() {
    // All four selector values in the first row. Reversed endpoints give
    // BC1 an opaque midpoint and a transparent fourth entry.
    const std::array<uint8_t, 8> bc1 { 0x1f, 0, 0, 0xf8, 0xe4 };
    std::array<uint8_t, 16> out {};
    assert(ExpandTextureRgba8(TextureFormat::BC1, 4, 1, bc1, out));
    const std::array<uint8_t, 16> expected {
        0, 0, 255, 255, 255, 0, 0, 255, 127, 0, 127, 255, 0, 0, 0, 0,
    };
    assert(out == expected);

    // The same color selectors now use the four-color palette. Alpha is
    // independent and expands each four-bit value to a full byte.
    const std::array<uint8_t, 16> bc2 { 0x10, 0xf8, 0, 0, 0, 0, 0, 0,
                                        0x1f, 0, 0, 0xf8, 0xe4 };
    assert(ExpandTextureRgba8(TextureFormat::BC2, 4, 1, bc2, out));
    assert(out[3] == 0 && out[7] == 17 && out[11] == 136 && out[15] == 255);
    assert(out[8] == 85 && out[10] == 170 && out[12] == 170 && out[14] == 85);

    // Select alpha entries 6 and 7 in both BC3 interpolation modes.
    std::array<uint8_t, 16> bc3 { 10, 80, 0x3e };
    assert(ExpandTextureRgba8(TextureFormat::BC3, 2, 1, bc3, out));
    assert(out[3] == 0 && out[7] == 255);
    bc3[0] = 150;
    assert(ExpandTextureRgba8(TextureFormat::BC3, 2, 1, bc3, out));
    assert(out[3] == 100 && out[7] == 90);

    const std::array<uint8_t, 16> tail { 0, 0xf8, 0, 0, 0, 0, 0, 0, 0x1f, 0 };
    std::array<uint8_t, 20> row {};
    assert(ExpandTextureRgba8(TextureFormat::BC1, 5, 1, tail, row));
    assert(row[12] == 255 && row[16] == 0 && row[18] == 255);
    assert(!ExpandTextureRgba8(TextureFormat::BC1, 5, 1, bc1, row));
    assert(!ExpandTextureRgba8(TextureFormat::BC1, 5, 1, tail, out));

    const std::array<uint8_t, 3> rgb { 3, 4, 5 };
    assert(ExpandTextureRgba8(TextureFormat::RGB8, 1, 1, rgb, out));
    assert(out[0] == 3 && out[1] == 4 && out[2] == 5 && out[3] == 255);
}
