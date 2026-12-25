#pragma once

#include <vulkan/vulkan.h>

namespace wallpaper::video {

// Decoder surfaces arrive with live pixels. Acquire their external layout
// for the copy and return it before the pool can reuse the surface. A media
// queue may use a different driver even on the same DRM render node.
struct DmaBufTransfer {
    VkImage image;
    uint32_t graphics;
    uint32_t external;

    VkImageMemoryBarrier acquire() const {
        return {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = external,
            .dstQueueFamilyIndex = graphics,
            .image = image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
    }

    VkImageMemoryBarrier release() const {
        return {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = graphics,
            .dstQueueFamilyIndex = external,
            .image = image,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
    }
};

} // namespace wallpaper::video
