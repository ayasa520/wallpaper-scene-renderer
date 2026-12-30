#include "CompositionTarget.hpp"

#include "Scene/Scene.h"
#include "SpecTexs.hpp"
#include "Utils/Logging.h"
#include "Vulkan/VulkanExSwapchain.hpp"
#include "VulkanPass.hpp"

#include <algorithm>
#include <array>

namespace wallpaper::vulkan {
namespace {
bool discardsPreviousFrame(const Scene& scene) {
    // A script can write scene properties dynamically, even when it is
    // attached to a different layer. A later LOAD needs the previous image,
    // which may still belong to a display. Keep those scenes on private
    // storage for their entire graph lifetime.
    const auto changesClear = [](const auto& registration) {
        return registration.target_kind == WPSceneScriptTargetKind::Scene &&
               registration.property_name == "clearenabled";
    };
    return scene.clearEnabled && scene.scriptRegistrations.empty() &&
           std::ranges::none_of(scene.bindingRegistrations, changesClear) &&
           std::ranges::none_of(scene.propertyAnimationRegistrations, changesClear);
}
} // namespace

void CompositionTarget::select(const Device& device, const Scene& scene,
                               const ImageParameters& result, std::span<VulkanPass* const> passes,
                               std::span<const VulkanExHandle> slots, uint32_t index) {
    if (!m_checked) {
        if (!prepare(device, scene, result, passes, slots)) {
            reset();
            LOG_INFO("Vulkan composition uses a private result: %s",
                     discardsPreviousFrame(scene)
                         ? "export layout or render graph requires a transfer"
                         : "the scene can preserve previous frame contents");
        } else {
            LOG_INFO("Vulkan direct composition enabled: %ux%u slots=%zu",
                     result.extent.width, result.extent.height, slots.size());
        }
        m_checked = true;
    }
    m_slot = index < m_slots.size() && scene.clearEnabled ? &m_slots[index] : nullptr;
}

bool CompositionTarget::compatible(const Scene& scene, const ImageParameters& result,
                                   std::span<const VulkanExHandle> slots) {
    const auto it = scene.renderTargets.find(SpecTex_Default);
    if (slots.empty() || it == scene.renderTargets.end() ||
        it->second.allowReuse || it->second.format != TextureFormat::RGBA8 ||
        result.mipmap_level != 1 || result.samples != 1 ||
        !discardsPreviousFrame(scene)) return false;

    // Validate the complete ring before creating any per-slot objects.
    // The graph can alternate between reading and drawing to its result.
    return std::ranges::all_of(slots, [&](const auto& slot) {
        const auto& dst = slot.image;
        return (dst.usage & CompositionImageUsage) == CompositionImageUsage &&
               dst.format == VK_FORMAT_R8G8B8A8_UNORM &&
               dst.extent.width == result.extent.width && dst.extent.height == result.extent.height;
    });
}

bool CompositionTarget::prepare(const Device& device, const Scene& scene,
                               const ImageParameters& result, std::span<VulkanPass* const> passes,
                               std::span<const VulkanExHandle> slots) {
    if (!result.handle || !compatible(scene, result, slots)) return false;
    m_result = result.handle;
    m_slots = std::vector<Slot>(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& dst = slots[i].image;
        auto& slot = m_slots[i];
        const VkImageViewCreateInfo info {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = *dst.handle,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = dst.format,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        if (device.handle().CreateImageView(info, slot.view) != VK_SUCCESS) return false;
        slot.image = ImageParameters(dst);
        slot.image.view = *slot.view;
        slot.image.sampler = result.sampler;
    }
    for (auto* pass : passes) {
        if (pass->prepared() && pass->referencesRenderTarget(SpecTex_Default) &&
            !pass->prepareComposition(device, *this)) return false;
    }
    return m_started;
}

bool CompositionTarget::start(const ImageParameters& result, const ImageParameters* multisampled) {
    if (m_started || result.handle != m_result) return false;
    if (multisampled) {
        if (!multisampled->handle || multisampled->samples <= 1 ||
            multisampled->extent.width != result.extent.width ||
            multisampled->extent.height != result.extent.height) return false;
        m_multisampled = multisampled->handle;
    }
    m_started = true;
    return true;
}

bool CompositionTarget::bind(const Device& device, VkFramebuffer local, VkRenderPass pass,
                             const ImageParameters& color, VkImageView depth) {
    if (!m_started || !local || !pass) return false;
    // Multisample draws keep their own color and depth attachments. Only
    // the resolve destination and later single-sample draws rotate.
    if (m_multisampled && color.handle == m_multisampled) return true;
    if (color.handle != m_result) return false;
    for (auto& slot : m_slots) {
        const std::array attachments { slot.image.view, depth };
        const VkFramebufferCreateInfo info {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .renderPass = pass,
            .attachmentCount = depth ? 2u : 1u,
            .pAttachments = attachments.data(),
            .width = color.extent.width,
            .height = color.extent.height,
            .layers = 1,
        };
        if (device.handle().CreateFramebuffer(info, slot.frames[local]) != VK_SUCCESS)
            return false;
    }
    return true;
}

const std::vector<VkImageMemoryBarrier>&
CompositionTarget::barriers(const std::vector<VkImageMemoryBarrier>& original) {
    if (!m_slot || std::ranges::none_of(original, [this](const auto& barrier) {
            return barrier.image == m_result;
        })) return original;

    m_barriers = original;
    for (auto& barrier : m_barriers) {
        if (barrier.image == m_result) barrier.image = m_slot->image.handle;
    }
    return m_barriers;
}

void CompositionTarget::release(const Device& device, vvk::CommandBuffer& cmd) const {
    // The last use may be a draw, a sampled read, or just the initial clear.
    // All finish with the graph's normal shader-readable layout. Publish the
    // writes and transfer ownership directly to the DMA-BUF consumer.
    const VkImageMemoryBarrier barrier {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = device.graphics_queue().family_index,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT,
        .image = m_slot->image.handle,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        0, barrier);
}

void CompositionTarget::reset() {
    m_slot = nullptr;
    m_slots.clear();
    m_result = VK_NULL_HANDLE;
    m_multisampled = VK_NULL_HANDLE;
    m_started = false;
    m_checked = false;
}

void CompositionTarget::abandon() {
    for (auto& slot : m_slots) {
        for (auto& [_, frame] : slot.frames) frame.abandon();
        slot.view.abandon();
    }
    reset();
}
} // namespace wallpaper::vulkan
