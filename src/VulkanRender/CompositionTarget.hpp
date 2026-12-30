#pragma once

#include "Vulkan/Parameters.hpp"

#include <span>
#include <unordered_map>
#include <vector>

namespace wallpaper {
class Scene;

namespace vulkan {
class Device;
struct VulkanExHandle;
class VulkanPass;

// A prepared graph owns a stable logical color attachment. When every use can
// follow the rotating export slot, replace only its physical bindings during
// recording. The normal texture and all prepared pass state stay unchanged.
class CompositionTarget {
public:
    static bool compatible(const Scene&, const ImageParameters&,
                           std::span<const VulkanExHandle>);
    void select(const Device&, const Scene&, const ImageParameters& result,
                std::span<VulkanPass* const>, std::span<const VulkanExHandle>, uint32_t index);
    void reset();
    void abandon();

    // Preparation is transactional. The main clear must precede every other
    // reference, and each writer must be able to attach every exported view.
    bool start(const ImageParameters& result, const ImageParameters* multisampled);
    bool ready() const { return m_started; }
    bool bind(const Device&, VkFramebuffer, VkRenderPass, const ImageParameters& color,
              VkImageView depth);

    bool active() const { return m_slot != nullptr; }
    const ImageParameters& image(const ImageParameters& logical) const {
        return m_slot && logical.handle == m_result ? m_slot->image : logical;
    }
    VkFramebuffer framebuffer(VkFramebuffer local, const ImageParameters& color) const {
        return m_slot && color.handle == m_result ? *m_slot->frames.at(local) : local;
    }
    const std::vector<VkImageMemoryBarrier>& barriers(const std::vector<VkImageMemoryBarrier>&);
    void release(const Device&, vvk::CommandBuffer&) const;

private:
    struct Slot {
        ImageParameters image;
        vvk::ImageView view;
        std::unordered_map<VkFramebuffer, vvk::Framebuffer> frames;
    };
    bool prepare(const Device&, const Scene&, const ImageParameters& result,
                 std::span<VulkanPass* const>, std::span<const VulkanExHandle>);

    bool m_checked { false };
    bool m_started { false };
    VkImage m_result {};
    VkImage m_multisampled {};
    const Slot* m_slot {};
    std::vector<Slot> m_slots;
    std::vector<VkImageMemoryBarrier> m_barriers;
};
} // namespace vulkan
} // namespace wallpaper
