#include "VulkanExSwapchain.hpp"

#include <drm/drm_fourcc.h>
#include <algorithm>
#include <limits>

namespace wallpaper::vulkan {
namespace {

bool SupportsComposition(const vvk::PhysicalDevice& gpu, VkFormat format, VkExtent3D extent,
                         VkFormatFeatureFlags features, std::optional<uint64_t> modifier) {
    // A transfer destination can be exportable even when the same modifier
    // cannot be blended into or sampled. Check the entire external image
    // contract, including the combined usage and the actual output extent.
    constexpr VkFormatFeatureFlags required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((features & required) != required) return false;

    const VkPhysicalDeviceImageDrmFormatModifierInfoEXT layout {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        .drmFormatModifier = modifier.value_or(0),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    const VkPhysicalDeviceExternalImageFormatInfo external {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        .pNext = modifier ? &layout : nullptr,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    const VkPhysicalDeviceImageFormatInfo2 info {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .pNext = &external,
        .format = format,
        .type = VK_IMAGE_TYPE_2D,
        .tiling = modifier ? VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT : VK_IMAGE_TILING_LINEAR,
        .usage = CompositionImageUsage,
    };
    VkExternalImageFormatProperties export_caps {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    };
    VkImageFormatProperties2 properties {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &export_caps,
    };
    return gpu.GetImageFormatProperties2(info, properties) == VK_SUCCESS &&
           (export_caps.externalMemoryProperties.externalMemoryFeatures &
            VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) &&
           properties.imageFormatProperties.maxExtent.width >= extent.width &&
           properties.imageFormatProperties.maxExtent.height >= extent.height;
}

struct ExportLayouts {
    std::vector<uint64_t> transfer;
    std::vector<uint64_t> composition;
};

ExportLayouts FilterSupportedDrmModifiers(const vvk::PhysicalDevice& gpu, VkFormat format,
                                          VkExtent3D extent, std::span<const uint64_t> preferred,
                                          bool try_composition) {
    ExportLayouts result;
    if (preferred.empty()) return result;

    VkFormatFeatureFlags required = VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (format == VK_FORMAT_B8G8R8A8_UNORM) required |= VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const auto supported = gpu.GetDrmFormatModifierProperties(format);
    for (const auto modifier : preferred) {
        const auto it = std::ranges::find(supported, modifier,
                                          &VkDrmFormatModifierPropertiesEXT::drmFormatModifier);
        if (it == supported.end() || it->drmFormatModifierPlaneCount != 1) continue;
        const auto features = it->drmFormatModifierTilingFeatures;
        if ((features & required) != required) continue;

        result.transfer.push_back(modifier);
        if (try_composition && SupportsComposition(gpu, format, extent, features, modifier))
            result.composition.push_back(modifier);
    }
    return result;
}

bool SetDmabufLayout(ExImageParameters& image, uint32_t fourcc, bool tiled) {
    // DRM modifier tiling exposes memory planes. Linear images use the color
    // aspect instead. Querying the wrong aspect can produce a zero row pitch.
    const VkImageSubresource subresource {
        .aspectMask = tiled ? VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT : VK_IMAGE_ASPECT_COLOR_BIT,
    };
    const auto layout = image.handle.GetSubresourceLayout(subresource);
    if (!layout.rowPitch || layout.rowPitch > std::numeric_limits<uint32_t>::max() ||
        layout.offset > std::numeric_limits<uint32_t>::max()) {
        LOG_ERROR("invalid DMA-BUF plane stride=%llu offset=%llu",
                  static_cast<unsigned long long>(layout.rowPitch),
                  static_cast<unsigned long long>(layout.offset));
        return false;
    }

    image.drm_fourcc = fourcc;
    image.drm_modifier = DRM_FORMAT_MOD_LINEAR;
    if (tiled) {
        VkImageDrmFormatModifierPropertiesEXT properties {
            .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
        };
        VVK_CHECK_BOOL_RE(image.handle.GetDrmFormatModifierProperties(properties));
        image.drm_modifier = properties.drmFormatModifier;
    }
    image.n_planes = 1;
    image.planes[0].fd = image.fd;
    image.planes[0].offset = static_cast<uint32_t>(layout.offset);
    image.planes[0].stride = static_cast<uint32_t>(layout.rowPitch);
    return true;
}

} // namespace

std::optional<std::array<VulkanExHandle, 3>> CreateExHandles(
    const Device& device, uint32_t w, uint32_t h, VkImageTiling tiling, ExternalFrameExportMode export_mode,
    uint32_t export_drm_fourcc, std::span<const uint64_t> export_drm_modifiers,
    ExternalFrameMemoryPreference memory_preference) {
    const auto& gpu = device.gpu();
    const auto& vk = device.handle();
    if (!device.supportsMemoryFdExport()) {
        LOG_ERROR("Vulkan device cannot export memory file descriptors");
        return std::nullopt;
    }
    const bool dmabuf = export_mode == ExternalFrameExportMode::DMA_BUF;
    const auto fourcc = dmabuf && export_drm_fourcc ? export_drm_fourcc : DRM_FORMAT_ABGR8888;
    if (fourcc != DRM_FORMAT_ABGR8888 && fourcc != DRM_FORMAT_ARGB8888) {
        LOG_ERROR("unsupported DMA-BUF fourcc=0x%08x", fourcc);
        return std::nullopt;
    }
    const auto format = fourcc == DRM_FORMAT_ARGB8888 ? VK_FORMAT_B8G8R8A8_UNORM
                                                      : VK_FORMAT_R8G8B8A8_UNORM;
    if (dmabuf && !device.supportExt(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME)) {
        LOG_ERROR("Vulkan device cannot export DMA-BUF images");
        return std::nullopt;
    }

    // Every image in the ring has the same export contract. Resolve the
    // modifier list and memory properties once per generation.
    const bool host = dmabuf && memory_preference != ExternalFrameMemoryPreference::DeviceLocal;
    const bool try_composition = dmabuf && !host && format == VK_FORMAT_R8G8B8A8_UNORM &&
        device.supportExt(VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME);
    const VkExtent3D extent { w, h, 1 };
    ExportLayouts layouts;
    if (dmabuf && device.supportExt(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME))
        layouts = FilterSupportedDrmModifiers(gpu, format, extent, export_drm_modifiers,
                                              try_composition);
    const bool tiled = !layouts.transfer.empty();
    if (dmabuf && !tiled && tiling != VK_IMAGE_TILING_LINEAR) {
        LOG_ERROR("no compatible DRM modifier for DMA-BUF export");
        return std::nullopt;
    }

    const auto handle_type = dmabuf ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                                    : VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkImageDrmFormatModifierListCreateInfoEXT modifier_list {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
    };
    VkExternalMemoryImageCreateInfo external {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .pNext = tiled ? &modifier_list : nullptr,
        .handleTypes = handle_type,
    };
    // Transfer remains valid for graphs that require a private result image.
    VkImageCreateInfo info {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &external,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = extent,
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = tiled ? VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT : tiling,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };

    // Cross-device imports need host memory. A tiled modifier alone does not
    // imply that the consumer can access this GPU's local memory.
    const VkMemoryPropertyFlags required = host
        ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags forbidden =
        host && device.properties().deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
            ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0;
    const auto memory = gpu.GetMemoryProperties().memoryProperties;

    const auto allocate = [&](VkImageUsageFlags usage, std::span<const uint64_t> modifiers)
        -> std::optional<std::array<VulkanExHandle, 3>> {
        modifier_list.drmFormatModifierCount = static_cast<uint32_t>(modifiers.size());
        modifier_list.pDrmFormatModifiers = modifiers.data();
        info.usage = usage;
        std::array<VulkanExHandle, 3> handles;
        for (auto& slot : handles) {
            auto& image = slot.image;
            image.extent = info.extent;
            image.format = format;
            image.usage = info.usage;
            image.handle_type = dmabuf ? ExternalFrameHandleType::DMA_BUF
                                        : ExternalFrameHandleType::OPAQUE_FD;
            VVK_CHECK_ACT(return std::nullopt, vk.CreateImage(info, image.handle));
            image.mem_reqs = vk.GetImageMemoryRequirements(*image.handle);
            uint32_t index = 0;
            for (; index < memory.memoryTypeCount; ++index) {
                const auto flags = memory.memoryTypes[index].propertyFlags;
                if ((image.mem_reqs.memoryTypeBits & (1u << index)) &&
                    (flags & required) == required && !(flags & forbidden)) break;
            }
            if (index == memory.memoryTypeCount) {
                LOG_ERROR("no export memory type matches required=0x%x forbidden=0x%x",
                          required, forbidden);
                return std::nullopt;
            }

            VkMemoryDedicatedAllocateInfo dedicated {
                .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                .image = *image.handle,
            };
            VkExportMemoryAllocateInfo export_info {
                .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                .pNext = dmabuf ? &dedicated : nullptr,
                .handleTypes = handle_type,
            };
            VkMemoryAllocateInfo allocation {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .pNext = &export_info,
                .allocationSize = image.mem_reqs.size,
                .memoryTypeIndex = index,
            };
            VVK_CHECK_ACT(return std::nullopt, vk.AllocateMemory(allocation, image.mem));
            VVK_CHECK_ACT(return std::nullopt, image.handle.BindMemory(*image.mem, 0));
            VVK_CHECK_ACT(return std::nullopt, image.mem.GetMemoryFdKHR(handle_type, &image.fd));
            if (dmabuf && !SetDmabufLayout(image, fourcc, tiled)) return std::nullopt;
        }
        return handles;
    };

    // Retry the original export contract as a complete generation. Memory
    // type availability is only known after vkCreateImage, and all slots
    // must agree on the usages supported by their shared layout.
    const bool linear_composition = try_composition && !tiled &&
        SupportsComposition(gpu, format, extent, gpu.GetFormatProperties(format).linearTilingFeatures,
                            std::nullopt);
    if (!layouts.composition.empty() || linear_composition) {
        if (auto composed = allocate(CompositionImageUsage, layouts.composition)) return composed;
        LOG_INFO("Vulkan DMA-BUF attachment allocation unavailable, retrying transfer export");
    }
    return allocate(VK_IMAGE_USAGE_TRANSFER_DST_BIT, layouts.transfer);
}

} // namespace wallpaper::vulkan
