#include "SpriteOcclusion.hpp"
#include "ShaderDrawCore.hpp"
#include "Vulkan/Shader.hpp"
#include "Utils/Logging.h"

#include <array>

using namespace wallpaper::vulkan;

namespace
{
// The dynamic viewport describes the probe, including subpixel edges and
// constant depth. A strip covers it exactly without mesh or uniform uploads.
const auto& ProbeShaders() {
    static const auto shaders = [] {
        std::array<ShaderCompUnit, 2> units {
            ShaderCompUnit {
                .stage = wallpaper::ShaderType::VERTEX,
                .debug_name = "SpriteProbe.vert",
                .src = R"(
float4 main(uint index : SV_VertexID) : SV_Position {
    float2 corner = float2(index & 1, index >> 1);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}
)",
            },
            ShaderCompUnit {
                .stage = wallpaper::ShaderType::FRAGMENT,
                .debug_name = "SpriteProbe.frag",
                .src = "float4 main() : SV_Target { return 0.0; }",
            },
        };
        ShaderCompOpt options;
        options.target_env = ShaderTargetEnv::VULKAN_1_1;
        std::vector<Uni_ShaderSpv> result;
        if (!CompileAndLinkShaderUnits(units, options, result)) result.clear();
        return result;
    }();
    return shaders;
}
} // namespace

std::optional<uint64_t> SpriteOcclusion::collect(const Device& device) {
    if (!m_pending) return m_visible;
    m_pending = false;
    // Frame submission has already retired the preceding fence. Never wait
    // here, including during a graph refresh that runs outside the draw loop.
    uint64_t samples {};
    if (device.handle().GetQueryPoolResults(*m_pool, 0, 1, sizeof(samples), &samples,
                                            sizeof(samples), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
        m_visible = samples / m_samples;
    return m_visible;
}

bool SpriteOcclusion::prepare(const Device& device, RenderingResources& rr,
                              const ShaderDrawData& desc, VkFormat format) {
    const auto& shaders = ProbeShaders();
    if (shaders.size() != 2) return false;
    auto pass = CreateShaderDrawRenderPass(device.handle(), format, VK_ATTACHMENT_LOAD_OP_LOAD,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                           SceneDepthAttachmentDescription(false),
                                           desc.sample_count, desc.resolve_msaa);
    if (!pass) return false;
    GraphicsPipeline pipeline;
    pipeline.setTopology(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
    pipeline.raster.cullMode = VK_CULL_MODE_NONE;
    pipeline.multisample.rasterizationSamples = desc.sample_count;
    pipeline.depth.depthTestEnable = VK_TRUE;
    pipeline.depth.depthWriteEnable = VK_FALSE;
    // The scene uses reversed depth. A distant light sees only untouched
    // samples, even if a model lies behind the card used to draw its texture.
    pipeline.depth.depthCompareOp = m_probe->distant ? VK_COMPARE_OP_EQUAL : VK_COMPARE_OP_GREATER;
    const std::array<VkPipelineColorBlendAttachmentState, 1> no_color {};
    pipeline.setColorBlendStates(no_color);
    for (const auto& stage : shaders)
        pipeline.addStage(std::make_unique<ShaderSpv>(*stage));
    m_pipeline.debug_name = "SpriteProbe";
    m_pipeline.cache_key = "SpriteProbe|" + desc.pipeline.cache_key;
    if (!pipeline.create(device, *pass, m_pipeline, {}, rr.pipeline_cache.get())) return false;
    const VkQueryPoolCreateInfo info {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_OCCLUSION,
        .queryCount = 1,
    };
    m_samples = static_cast<uint32_t>(desc.sample_count);
    return device.handle().CreateQueryPool(info, m_pool) == VK_SUCCESS;
}

bool SpriteOcclusion::reset(const Device& device, RenderingResources& rr,
                            const ShaderDrawData& desc, VkFormat format) {
    if (!m_probe || m_failed) return false;
    const auto& p = *m_probe;
    if (p.right <= p.left || p.bottom <= p.top) {
        m_visible = 0;
        return false;
    }
    if (!m_pool && !prepare(device, rr, desc, format)) {
        LOG_ERROR("SpriteProbe: could not prepare depth query");
        m_failed = true;
        return false;
    }
    const auto extent = desc.vk_output.extent;
    const float depth = p.distant ? 0.0f : p.depth;
    m_viewport = { float(p.left * extent.width), float(p.top * extent.height),
                   float((p.right - p.left) * extent.width),
                   float((p.bottom - p.top) * extent.height), depth, depth };
    m_scissor = { { 0, 0 }, { extent.width, extent.height } };
    rr.command.ResetQueryPool(*m_pool, 0, 1);
    m_pending = true;
    return true;
}

void SpriteOcclusion::record(vvk::CommandBuffer& command) {
    command.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, *m_pipeline.handle);
    command.SetScissor(0, m_scissor);
    command.SetViewport(0, m_viewport);
    command.BeginQuery(*m_pool, 0, VK_QUERY_CONTROL_PRECISE_BIT);
    command.Draw(4, 1, 0, 0);
    command.EndQuery(*m_pool, 0);
}
