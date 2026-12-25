#include "Swapchain.hpp"

#include "Device.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>

using namespace wallpaper::vulkan;

namespace
{

VkSurfaceFormatKHR ChooseFormat(std::span<const VkSurfaceFormatKHR> formats) {
    for (const auto& format : formats) {
        if (format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
            (format.format == VK_FORMAT_B8G8R8A8_UNORM || format.format == VK_FORMAT_R8G8B8A8_UNORM))
            return format;
    }
    return formats.front();
}

VkExtent2D ChooseExtent(const VkSurfaceCapabilitiesKHR& caps, VkExtent2D requested) {
    if (caps.currentExtent.width != std::numeric_limits<uint32_t>::max()) return caps.currentExtent;
    return {
        std::clamp(requested.width, caps.minImageExtent.width, caps.maxImageExtent.width),
        std::clamp(requested.height, caps.minImageExtent.height, caps.maxImageExtent.height),
    };
}

} // namespace

bool Swapchain::Create(Device& device, VkSurfaceKHR surface, VkExtent2D extent, Swapchain& swap) {
    VkSurfaceCapabilitiesKHR caps;
    std::vector<VkSurfaceFormatKHR> formats;
    VVK_CHECK_BOOL_RE(device.gpu().GetSurfaceCapabilitiesKHR(surface, caps));
    VVK_CHECK_BOOL_RE(device.gpu().GetSurfaceFormatsKHR(surface, formats));
    if (formats.empty() || !(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        LOG_ERROR("Vulkan surface cannot accept the final image transfer");
        return false;
    }

    swap.m_format = ChooseFormat(formats);
    swap.m_extent = ChooseExtent(caps, extent);
    if (!swap.m_extent.width || !swap.m_extent.height) return false;

    uint32_t image_count = caps.minImageCount + 1;
    if (caps.maxImageCount) image_count = std::min(image_count, caps.maxImageCount);

    // The final pass transfers into the acquired image on the graphics queue.
    // Sharing is only necessary when presentation uses a different family.
    const std::array families { device.graphics_queue().family_index, device.present_queue().family_index };
    const bool split = families[0] != families[1];
    const auto alpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
        ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
        : static_cast<VkCompositeAlphaFlagBitsKHR>(std::bit_floor(caps.supportedCompositeAlpha));
    const VkSwapchainCreateInfoKHR info {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = image_count,
        .imageFormat = swap.m_format.format,
        .imageColorSpace = swap.m_format.colorSpace,
        .imageExtent = swap.m_extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = split ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = split ? 2u : 0u,
        .pQueueFamilyIndices = split ? families.data() : nullptr,
        .preTransform = caps.currentTransform,
        .compositeAlpha = alpha,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    VVK_CHECK_BOOL_RE(device.device().CreateSwapchainKHR(info, swap.m_handle));

    // The frame fence covers graphics submission, not presentation. Reacquiring
    // an image lets the next submission safely reuse its present semaphore.
    std::vector<VkImage> images;
    VVK_CHECK_BOOL_RE(swap.m_handle.GetImages(images));
    swap.m_slots.resize(images.size());
    const VkSemaphoreCreateInfo ci { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    for (size_t i = 0; i < images.size(); ++i) {
        auto& slot = swap.m_slots[i];
        slot.image.handle = images[i];
        slot.image.extent = { swap.m_extent.width, swap.m_extent.height, 1 };
        VVK_CHECK_BOOL_RE(device.device().CreateSemaphore(ci, slot.ready));
    }
    return true;
}
