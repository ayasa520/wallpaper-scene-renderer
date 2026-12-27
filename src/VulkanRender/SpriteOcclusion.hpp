#pragma once

#include "Scene/SpriteCoverage.hpp"
#include "Vulkan/GraphicsPipeline.hpp"
#include "vvk/vulkan_wrapper.hpp"

namespace wallpaper::vulkan
{
struct RenderingResources;
struct ShaderDrawData;

// A probe belongs to one prepared draw. The next uniform update consumes
// the completed frame's count before this frame reuses its single query.
class SpriteOcclusion {
public:
    std::optional<uint64_t> collect(const Device&);
    void update(const std::optional<SpriteProbe>& probe) { m_probe = probe; }
    bool reset(const Device&, RenderingResources&, const ShaderDrawData&, VkFormat);
    void record(vvk::CommandBuffer&);

private:
    bool prepare(const Device&, RenderingResources&, const ShaderDrawData&, VkFormat);

    std::optional<SpriteProbe> m_probe;
    vvk::QueryPool             m_pool;
    PipelineParameters         m_pipeline;
    VkViewport                 m_viewport {};
    VkRect2D                   m_scissor {};
    uint32_t                   m_samples { 1 };
    bool                       m_pending { false };
    bool                       m_failed { false };
    std::optional<uint64_t>    m_visible;
};

} // namespace wallpaper::vulkan
