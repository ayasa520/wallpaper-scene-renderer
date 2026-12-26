#pragma once

#include "VulkanPass.hpp"

#include "Scene/Scene.h"
#include "Vulkan/Device.hpp"
#include "Vulkan/GraphicsPipeline.hpp"
#include "Vulkan/StagingBuffer.hpp"

#include <string>
#include <string_view>

namespace wallpaper
{
namespace vulkan
{

// Snapshot scene depth for shader reads. Volumetrics use a scaled target and particles
// read the full-resolution target. Both paths sample the resolved depth with NEAREST.
class VolumetricsSingleFillPass : public VulkanPass {
public:
    struct Desc {
        std::string     dst;
        std::string     scene_output;
        ImageParameters vk_dst;
        TextureFormat   format { TextureFormat::RGBA8 };
    };

    explicit VolumetricsSingleFillPass(const Desc&);
    ~VolumetricsSingleFillPass() override;

    void prepare(Scene&, const Device&, RenderingResources&) override;
    void refreshResources(Scene&, const Device&, RenderingResources&) override;
    void execute(const Device&, RenderingResources&) override;
    void destory(const Device&, RenderingResources&) override;
    std::string residencyKey() const override;
    bool referencesRenderTarget(std::string_view) const override;

private:
    bool ensurePipeline(const Device&, RenderingResources&);
    bool ensureFramebuffer(const Device&);
    void clearFar(RenderingResources&) const;

    Desc               m_desc;
    StagingBufferRef   m_vertex_buf;
    vvk::Sampler       m_point_sampler;
    vvk::Framebuffer   m_fb;
    PipelineParameters m_pipeline;
    VkExtent2D         m_fb_extent {};
};

} // namespace vulkan
} // namespace wallpaper
