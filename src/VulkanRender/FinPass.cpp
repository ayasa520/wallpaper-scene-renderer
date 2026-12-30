#include "FinPass.hpp"
#include "Vulkan/Device.hpp"
#include "Vulkan/TextureCache.hpp"
#include "Scene/Scene.h"
#include "SpecTexs.hpp"
#include "Resource.hpp"
#include "RenderCommandTrace.hpp"
#include "PassCommon.hpp"
#include "Msaa.hpp"

#include <utility>

using namespace wallpaper::vulkan;

bool FinPass::referencesRenderTarget(std::string_view render_target) const {
    return render_target == SpecTex_Default;
}

void FinPass::setPresent(ImageParameters image, VkFormat format) {
    m_present = std::move(image);
    m_present_format = format;
}

void FinPass::prepare(Scene& scene, const Device& device, RenderingResources&) {
    // Both presentation paths need the current logical result binding.
    m_result = {};
    const auto it = scene.renderTargets.find(SpecTex_Default);
    if (it != scene.renderTargets.end()) {
        const auto& rt = it->second;
        if (auto image = device.tex_cache().Query(it->first, ToTexKey(rt), !rt.allowReuse))
            m_result = std::move(*image);
    }
    setPrepared(m_result.handle != VK_NULL_HANDLE);
}

void FinPass::refreshResources(Scene& scene, const Device& device, RenderingResources& rr) {
    prepare(scene, device, rr);
}

bool FinPass::prepareComposition(const Device&, CompositionTarget& target) const {
    return target.ready();
}

void FinPass::execute(const Device& device, RenderingResources& rr) {
    if (rr.scene != nullptr)
        ResolveComposeMsaaIfNeeded(*rr.scene, device, rr);

    if (rr.composition.active()) {
        rr.composition.release(device, rr.command);
        TraceRenderCommand(rr, "present-direct", "recorded", "present", m_present);
        return;
    }

    executeImage(device, rr, m_result);
}

void FinPass::executeImage(const Device& device, RenderingResources& rr,
                           const ImageParameters& src) {
    // A diagnostic frame can present a private draw output immediately after that draw. Borrow
    // its physical image only while recording this transfer; never replace the resident graph's
    // result binding or extend a temporary texture's lifetime through a later name lookup.

    auto& cmd = rr.command;
    auto& dst = m_present;
    if (!(src.handle && dst.handle) || src.extent.width == 0 || src.extent.height == 0 ||
        dst.extent.width == 0 || dst.extent.height == 0) {
        TraceRenderCommand(rr, "present", "missing-image", "present", dst);
        return;
    }

    const uint32_t gfx_family = device.graphics_queue().family_index;
    const bool     qf_release = m_present_queue_index != VK_QUEUE_FAMILY_IGNORED;
    const uint32_t src_w      = src.extent.width;
    const uint32_t src_h      = src.extent.height;
    const uint32_t dst_w      = dst.extent.width;
    const uint32_t dst_h      = dst.extent.height;

    VkImageSubresourceRange srang {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0,
        .levelCount     = 1,
        .baseArrayLayer = 0,
        .layerCount     = 1,
    };
    VkImageMemoryBarrier in_bar {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext               = nullptr,
        .srcAccessMask       = VK_ACCESS_MEMORY_READ_BIT,
        .dstAccessMask       = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .newLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = src.handle,
        .subresourceRange    = srang,
    };
    VkImageMemoryBarrier out_bar {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext               = nullptr,
        .srcAccessMask       = 0,
        .dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = qf_release ? m_present_queue_index : VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = qf_release ? gfx_family : VK_QUEUE_FAMILY_IGNORED,
        .image               = dst.handle,
        .subresourceRange    = srang,
    };
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_DEPENDENCY_BY_REGION_BIT,
                        {},
                        {},
                        std::array { in_bar, out_bar });

    // A copy preserves the raw RGBA bytes. A blit also converts channel order
    // for a BGRA consumer, including at native resolution.
    const bool same_size = src_w == dst_w && src_h == dst_h;
    const bool copy_pixels = same_size && m_present_format == VK_FORMAT_R8G8B8A8_UNORM;
    if (copy_pixels) {
        VkImageCopy copy {
            .srcSubresource =
                VkImageSubresourceLayers {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel       = 0,
                    .baseArrayLayer = 0,
                    .layerCount     = 1,
                },
            .dstSubresource =
                VkImageSubresourceLayers {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel       = 0,
                    .baseArrayLayer = 0,
                    .layerCount     = 1,
                },
            .extent = { src_w, src_h, 1 },
        };
        cmd.CopyImage(src.handle,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      dst.handle,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      copy);
    } else {
        VkImageBlit blit {
            .srcSubresource =
                VkImageSubresourceLayers {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel       = 0,
                    .baseArrayLayer = 0,
                    .layerCount     = 1,
                },
            .srcOffsets     = { VkOffset3D { 0, 0, 0 },
                                VkOffset3D { static_cast<int32_t>(src_w),
                                             static_cast<int32_t>(src_h),
                                             1 } },
            .dstSubresource =
                VkImageSubresourceLayers {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel       = 0,
                    .baseArrayLayer = 0,
                    .layerCount     = 1,
                },
            .dstOffsets     = { VkOffset3D { 0, 0, 0 },
                                VkOffset3D { static_cast<int32_t>(dst_w),
                                             static_cast<int32_t>(dst_h),
                                             1 } },
        };
        cmd.BlitImage(src.handle,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      dst.handle,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      blit,
                      same_size ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    }

    in_bar.srcAccessMask       = VK_ACCESS_TRANSFER_READ_BIT;
    in_bar.dstAccessMask       = VK_ACCESS_SHADER_READ_BIT;
    in_bar.oldLayout           = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    in_bar.newLayout           = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    out_bar.srcAccessMask      = VK_ACCESS_TRANSFER_WRITE_BIT;
    out_bar.dstAccessMask      = VK_ACCESS_MEMORY_READ_BIT;
    out_bar.oldLayout          = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    out_bar.newLayout          = m_present_layout;
    out_bar.srcQueueFamilyIndex = qf_release ? gfx_family : VK_QUEUE_FAMILY_IGNORED;
    out_bar.dstQueueFamilyIndex = qf_release ? m_present_queue_index : VK_QUEUE_FAMILY_IGNORED;
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        VK_DEPENDENCY_BY_REGION_BIT,
                        {},
                        {},
                        std::array { in_bar, out_bar });
    const auto command = TraceRenderCommand(rr, copy_pixels ? "present-copy" : "present-blit",
                                            "recorded", "present", dst);
    // executeImage can present a selected intermediate output. Its physical source is
    // authoritative; the graph's usual result name would mislabel that diagnostic read.
    TraceRenderCommandInput(rr, command, "present-source", "present-source", src, true);
}

void FinPass::destory(const Device&, RenderingResources&) {
    setPrepared(false);
    clearReleaseTexs();
    m_result = {};
    m_present = {};
    m_present_format = VK_FORMAT_UNDEFINED;
}
