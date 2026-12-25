#pragma once

#include "Type.hpp"

#include <cstdint>
#include <span>

namespace wallpaper::vulkan
{

// Expand unsupported sampled formats directly into the mapped upload region.
bool ExpandTextureRgba8(TextureFormat format, uint32_t width, uint32_t height,
                        std::span<const uint8_t> source, std::span<uint8_t> destination);

} // namespace wallpaper::vulkan
