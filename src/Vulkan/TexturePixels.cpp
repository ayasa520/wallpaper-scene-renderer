#include "TexturePixels.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace wallpaper::vulkan
{
namespace
{
using Pixel = std::array<uint8_t, 4>;

uint64_t ReadBlock(const uint8_t* bytes) {
    uint64_t bits = 0;
    for (unsigned i = 0; i < 8; ++i) bits |= uint64_t(bytes[i]) << (8 * i);
    return bits;
}

Pixel Rgb565(uint16_t value) {
    const unsigned r = value >> 11;
    const unsigned g = (value >> 5) & 63u;
    const unsigned b = value & 31u;
    return { static_cast<uint8_t>((r << 3) | (r >> 2)),
             static_cast<uint8_t>((g << 2) | (g >> 4)),
             static_cast<uint8_t>((b << 3) | (b >> 2)), 255 };
}

std::array<Pixel, 4> ColorTable(uint64_t bits, bool bc1) {
    const auto a = static_cast<uint16_t>(bits);
    const auto b = static_cast<uint16_t>(bits >> 16);
    std::array<Pixel, 4> colors { Rgb565(a), Rgb565(b) };
    // Only BC1 uses endpoint order to select a transparent fourth color.
    // BC2 and BC3 always have four colors and store alpha separately.
    if (bc1 && a <= b) {
        for (size_t i = 0; i < 4; ++i) {
            colors[2][i] = static_cast<uint8_t>((colors[0][i] + colors[1][i]) / 2);
        }
    } else {
        for (size_t i = 0; i < 4; ++i) {
            colors[2][i] = static_cast<uint8_t>((2 * colors[0][i] + colors[1][i]) / 3);
            colors[3][i] = static_cast<uint8_t>((colors[0][i] + 2 * colors[1][i]) / 3);
        }
    }
    return colors;
}

std::array<uint8_t, 8> Bc3Alphas(uint64_t bits) {
    const auto a = static_cast<uint8_t>(bits);
    const auto b = static_cast<uint8_t>(bits >> 8);
    std::array<uint8_t, 8> alpha { a, b, 0, 0, 0, 0, 0, 255 };
    const unsigned steps = a > b ? 7 : 5;
    for (unsigned i = 1; i < steps; ++i) {
        alpha[i + 1] = static_cast<uint8_t>(((steps - i) * a + i * b) / steps);
    }
    return alpha;
}
} // namespace

bool ExpandTextureRgba8(TextureFormat format, uint32_t width, uint32_t height,
                        std::span<const uint8_t> source, std::span<uint8_t> destination) {
    const size_t pixels = size_t(width) * height;
    if (destination.size() / 4 < pixels) return false;
    if (format == TextureFormat::RGB8) {
        if (source.size() / 3 < pixels) return false;
        for (size_t i = 0; i < pixels; ++i) {
            std::memcpy(destination.data() + 4 * i, source.data() + 3 * i, 3);
            destination[4 * i + 3] = 255;
        }
        return true;
    }

    const bool bc1 = format == TextureFormat::BC1;
    if (!bc1 && format != TextureFormat::BC2 && format != TextureFormat::BC3) return false;
    const size_t block_bytes = bc1 ? 8 : 16;
    const size_t columns = (size_t(width) + 3) / 4;
    const size_t rows = (size_t(height) + 3) / 4;
    if (source.size() / block_bytes < columns * rows) return false;

    // Even a final 1x1 mip occupies a complete block. Clip only the output,
    // keeping the row stride of four indices inside each compressed block.
    for (size_t by = 0; by < rows; ++by) {
        for (size_t bx = 0; bx < columns; ++bx) {
            const auto* block = source.data() + (by * columns + bx) * block_bytes;
            const auto color_bits = ReadBlock(block + block_bytes - 8);
            const auto colors = ColorTable(color_bits, bc1);
            const auto alpha_bits = bc1 ? 0 : ReadBlock(block);
            const auto alphas = format == TextureFormat::BC3 ? Bc3Alphas(alpha_bits)
                                                             : std::array<uint8_t, 8> {};
            for (size_t y = 0; y < std::min<size_t>(4, height - by * 4); ++y) {
                auto* dst = destination.data() + 4 * ((by * 4 + y) * width + bx * 4);
                for (size_t x = 0; x < std::min<size_t>(4, width - bx * 4); ++x) {
                    const size_t i = 4 * y + x;
                    auto pixel = colors[(color_bits >> (32 + 2 * i)) & 3];
                    if (format == TextureFormat::BC2)
                        pixel[3] = static_cast<uint8_t>(((alpha_bits >> (4 * i)) & 15) * 17);
                    if (format == TextureFormat::BC3)
                        pixel[3] = alphas[(alpha_bits >> (16 + 3 * i)) & 7];
                    std::memcpy(dst + 4 * x, pixel.data(), 4);
                }
            }
        }
    }
    return true;
}
} // namespace wallpaper::vulkan
