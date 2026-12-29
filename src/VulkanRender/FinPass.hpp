#pragma once
#include "VulkanPass.hpp"
#include "Vulkan/Parameters.hpp"

namespace wallpaper::vulkan {

class FinPass final : public VulkanPass {
public:
    FinPass(VkImageLayout layout, uint32_t queue_index)
        : m_present_layout(layout), m_present_queue_index(queue_index) {}

    const ImageParameters& result() const { return m_result; }
    std::string profileName() const override { return "FinPass"; }
    void setPresent(ImageParameters, VkFormat);

    void prepare(Scene&, const Device&, RenderingResources&) override;
    void refreshResources(Scene&, const Device&, RenderingResources&) override;
    void execute(const Device&, RenderingResources&) override;
    void executeImage(const Device&, RenderingResources&, const ImageParameters&);
    void destory(const Device&, RenderingResources&) override;
    bool prepareComposition(const Device&, CompositionTarget&) const override;
    bool referencesRenderTarget(std::string_view) const override;

private:
    VkImageLayout m_present_layout;
    uint32_t m_present_queue_index;
    ImageParameters m_result {};
    ImageParameters m_present {};
    VkFormat m_present_format { VK_FORMAT_UNDEFINED };
};

} // namespace wallpaper::vulkan
