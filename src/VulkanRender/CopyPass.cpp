#include "CopyPass.hpp"
#include "SpecTexs.hpp"
#include "Utils/Logging.h"
#include "Utils/AutoDeletor.hpp"
#include "Resource.hpp"
#include "RenderCommandTrace.hpp"
#include "PassCommon.hpp"
#include "Msaa.hpp"

using namespace wallpaper::vulkan;

CopyPass::CopyPass(const Desc& desc): m_desc(desc) {}

CopyPass::~CopyPass() {};

std::string CopyPass::residencyKey() const {
    return "CopyPass|src=" + m_desc.src + "|dst=" + m_desc.dst;
}

void CopyPass::absorbResidencyGraphState(const VulkanPass& next_pass) {
    const auto* next = dynamic_cast<const CopyPass*>(&next_pass);
    if (next == nullptr) return;
    // Copy passes have no PSO or private buffers, but they do carry runtime visibility gates for
    // effect bypass paths. Reusing them keeps graph-diff accounting honest while allowing the newly
    // built topology to replace only the frame-local gate.
    m_desc.should_execute = next->m_desc.should_execute;
}

bool CopyPass::referencesRenderTarget(std::string_view render_target) const {
    // Copy passes only need a resource refresh when their source or destination render target was
    // resized/recreated. Skipping unrelated copies keeps text bridge updates from walking the
    // entire graph just to refresh handles that still point at valid images.
    return m_desc.src == render_target || m_desc.dst == render_target;
}

void CopyPass::prepare(Scene& scene, const Device& device, RenderingResources& rr) {
    const auto source = scene.renderTargets.find(m_desc.src);
    if (source == scene.renderTargets.end()) {
        LOG_ERROR("CopyPass: missing source '%s'", m_desc.src.c_str());
        setPrepared(false);
        return;
    }
    auto [destination, created] = scene.renderTargets.try_emplace(m_desc.dst, source->second);
    if (created) destination->second.allowReuse = true;
    refreshResources(scene, device, rr);
}

void CopyPass::refreshResources(Scene& scene, const Device& device, RenderingResources&) {
    // Effect targets may have ordinary asset names. Resolve both through the
    // target table and only record copies once the two allocations are live.
    const auto bind = [&](const std::string& name, ImageParameters& slot) {
        if (slot.allocation_owner && !scene.NeedsRenderTargetRefresh(name)) return true;
        const auto target = scene.renderTargets.find(name);
        if (target == scene.renderTargets.end()) {
            LOG_ERROR("CopyPass: missing render target '%s'", name.c_str());
            return false;
        }
        const auto& rt = target->second;
        auto image = device.tex_cache().Query(name, ToTexKey(rt), !rt.allowReuse);
        if (!image) {
            LOG_ERROR("CopyPass: cannot bind render target '%s'", name.c_str());
            return false;
        }
        slot = std::move(*image);
        return true;
    };
    setPrepared(bind(m_desc.src, m_desc.vk_src) && bind(m_desc.dst, m_desc.vk_dst));
}

bool CopyPass::prepareComposition(const Device&, CompositionTarget& target) const {
    return target.ready();
}

void CopyPass::execute(const Device& device, RenderingResources& rr) {
    const auto& src = rr.composition.image(m_desc.vk_src);
    const auto& dst = rr.composition.image(m_desc.vk_dst);
    const auto trace_copy = [&](const char* result, bool recorded) {
        const auto command = TraceRenderCommand(rr, "copy", result, m_desc.dst, dst);
        TraceRenderCommandInput(rr, command, "copy-source", m_desc.src, src, recorded);
    };
    if (m_desc.should_execute && !m_desc.should_execute()) {
        // The render graph still declares this copy as an ordering edge, but runtime visibility can
        // make the actual transfer unnecessary for the current frame. Returning here is what keeps
        // visible toggles cheap and avoids rebuilding the graph just to skip one effect branch.
        trace_copy("execution-gate", false);
        releaseFinalReadTexs(device);
        return;
    }

    if (rr.scene != nullptr && m_desc.src == SpecTex_Default) {
        ResolveComposeMsaaIfNeeded(*rr.scene, device, rr);
    }

    auto& cmd = rr.command;

    if (! (src.handle && dst.handle)) {
        // A prepared copy with missing image handles cannot record a GPU read, but the frame has
        // still reached this pass's final-reader boundary. Release the graph-owned keys before the
        // diagnostic assert so non-assert builds do not pin reusable render targets indefinitely.
        trace_copy("missing-image", false);
        releaseFinalReadTexs(device);
        assert(src.handle && dst.handle);
        return;
    }

    // This pass transfers one complete target. Unequal extents do not describe a crop or
    // a resize: a larger source would overrun the destination, while a smaller source
    // would discard pixels outside its copied rectangle when the destination changes
    // layout. Reject the operation before any destination barrier, keeping its existing
    // contents available to later readers. The skipped pass still reaches its final-read
    // lifetime boundary, but must not be reported as an actual resource read or write.
    if (src.extent.width != dst.extent.width || src.extent.height != dst.extent.height) {
        LOG_ERROR("SceneCopyExtentMismatch: src=%s size=%ux%u dst=%s size=%ux%u; "
                  "whole-target copy requires equal extents",
                  m_desc.src.c_str(), src.extent.width, src.extent.height,
                  m_desc.dst.c_str(), dst.extent.width, dst.extent.height);
        trace_copy("extent-mismatch", false);
        releaseFinalReadTexs(device);
        return;
    }

    VkImageSubresourceRange srang {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0,
        .levelCount     = 1,
        .baseArrayLayer = 0,
        .layerCount     = 1,

    };
    VkImageCopy copy {
        .srcSubresource =
            VkImageSubresourceLayers {
                .aspectMask     = srang.aspectMask,
                .mipLevel       = 0,
                .baseArrayLayer = 0,
                .layerCount     = 1,
            },
        .dstSubresource =
            VkImageSubresourceLayers {
                .aspectMask     = srang.aspectMask,
                .mipLevel       = 0,
                .baseArrayLayer = 0,
                .layerCount     = 1,
            },
        .extent = { src.extent.width, src.extent.height, 1 },
    };
    {
        VkImageMemoryBarrier in_bar {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = VK_ACCESS_MEMORY_READ_BIT,
            .dstAccessMask    = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .newLayout        = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .image            = src.handle,
            .subresourceRange = srang,
        };
        VkImageMemoryBarrier out_bar {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = VK_ACCESS_MEMORY_READ_BIT,
            .dstAccessMask    = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout        = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image            = dst.handle,
            .subresourceRange = srang,
        };

        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            {},
                            {},
                            std::array { in_bar, out_bar });
    }
    cmd.CopyImage(src.handle,
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  dst.handle,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  copy);
    {
        VkImageMemoryBarrier in_bar {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask    = VK_ACCESS_MEMORY_READ_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .newLayout        = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image            = src.handle,
            .subresourceRange = srang,
        };
        VkImageMemoryBarrier out_bar {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask    = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout        = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image            = dst.handle,
            .subresourceRange = srang,
        };

        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            {},
                            {},
                            std::array { in_bar, out_bar });
    }

    if (dst.mipmap_level > 1) {
        device.tex_cache().RecGenerateMipmaps(cmd, dst);
    }

    // Record physical bindings after the transfer and before returning the source key
    // to the shared pool. Preparation and a skipped transfer are not resource reads.
    trace_copy("recorded", true);

    // CopyPass participates in the same temporary-resource lifetime contract as shader passes:
    // a key becomes reusable only after the command buffer has recorded the transfer that reads it.
    // Preparing copy handles is just binding metadata and must not free cache ownership.
    releaseFinalReadTexs(device);
};
void CopyPass::destory(const Device&, RenderingResources&) {
    // Copy passes also keep their pass objects across resource-only refreshes. Resetting the
    // prepared state guarantees that recreated render targets are rebound from the texture cache
    // instead of reusing stale source/destination image handles captured by the previous prepare.
    setPrepared(false);
    m_desc.vk_src = {};
    m_desc.vk_dst = {};
}
