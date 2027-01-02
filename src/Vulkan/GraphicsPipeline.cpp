#include "GraphicsPipeline.hpp"
#include "Device.hpp"

#include "Utils/Logging.h"
#include "vvk/vulkan_wrapper.hpp"
#include <array>
#include <cstdint>
#include <optional>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>

using namespace wallpaper::vulkan;

namespace
{

inline VkShaderStageFlagBits ToVkType(wallpaper::ShaderType stage) {
    using namespace wallpaper;
    switch (stage) {
    case ShaderType::VERTEX: return VK_SHADER_STAGE_VERTEX_BIT;
    case ShaderType::FRAGMENT: return VK_SHADER_STAGE_FRAGMENT_BIT;
    case ShaderType::GEOMETRY: return VK_SHADER_STAGE_GEOMETRY_BIT;
    default: assert(false); return VK_SHADER_STAGE_VERTEX_BIT;
    }
}

inline std::optional<vvk::ShaderModule> CreateShaderModule(const vvk::Device& device,
                                                           const ShaderSpv& spv) {
    auto&                    data = spv.spirv;
    VkShaderModuleCreateInfo ci {
        .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext    = nullptr,
        .codeSize = data.size() * sizeof(decltype(data.back())),
        .pCode    = data.data(),
    };
    vvk::ShaderModule sm;
    VVK_CHECK_ACT(return std::nullopt, device.CreateShaderModule(ci, sm));
    return sm;
}

constexpr std::array kDynamicStates { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };

template<typename T>
void HashValue(std::size_t& seed, const T& value) {
    static_assert(std::is_integral_v<T> || std::is_enum_v<T> || std::is_floating_point_v<T> ||
                      std::is_same_v<T, bool>,
                  "HashValue only accepts scalar pipeline-key fields");
    const auto hash = std::hash<T> {}(value);
    seed ^= hash + 0x9e3779b97f4a7c15ull + (seed << 6u) + (seed >> 2u);
}

void HashString(std::size_t& seed, std::string_view value) {
    const auto hash = std::hash<std::string_view> {}(value);
    seed ^= hash + 0x9e3779b97f4a7c15ull + (seed << 6u) + (seed >> 2u);
}

void HashColorBlend(std::size_t& seed, const VkPipelineColorBlendAttachmentState& state) {
    HashValue(seed, state.blendEnable);
    HashValue(seed, state.srcColorBlendFactor);
    HashValue(seed, state.dstColorBlendFactor);
    HashValue(seed, state.colorBlendOp);
    HashValue(seed, state.srcAlphaBlendFactor);
    HashValue(seed, state.dstAlphaBlendFactor);
    HashValue(seed, state.alphaBlendOp);
    HashValue(seed, state.colorWriteMask);
}

void HashStencilOp(std::size_t& seed, const VkStencilOpState& state) {
    HashValue(seed, state.failOp);
    HashValue(seed, state.passOp);
    HashValue(seed, state.depthFailOp);
    HashValue(seed, state.compareOp);
    HashValue(seed, state.compareMask);
    HashValue(seed, state.writeMask);
    HashValue(seed, state.reference);
}

void HashDescriptorBinding(std::size_t& seed, const VkDescriptorSetLayoutBinding& binding) {
    HashValue(seed, binding.binding);
    HashValue(seed, binding.descriptorType);
    HashValue(seed, binding.descriptorCount);
    HashValue(seed, binding.stageFlags);
    HashValue(seed, binding.pImmutableSamplers != nullptr);
}

void HashShaderSpv(std::size_t& seed, const ShaderSpv& spv) {
    HashValue(seed, spv.stage);
    HashString(seed, spv.entry_point);
    HashValue(seed, spv.spirv.size());
    for (const auto word : spv.spirv) {
        HashValue(seed, word);
    }
}

} // namespace

PipelineDescriptorSets::PipelineDescriptorSets(
    const vvk::Device& device, VkDescriptorSetLayout layout,
    std::span<const VkDescriptorSetLayoutBinding> bindings)
    : m_device(device), m_layout(layout) {
    m_sizes.reserve(bindings.size());
    for (const auto& binding : bindings) {
        m_sizes.push_back({ binding.descriptorType, binding.descriptorCount * batch_size });
    }
}

bool PipelineDescriptorSets::grow() {
    const auto& dispatch = m_device.Dispatch();
    const VkDescriptorPoolCreateInfo info {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = batch_size,
        .poolSizeCount = static_cast<uint32_t>(m_sizes.size()),
        .pPoolSizes = m_sizes.data(),
    };
    VkDescriptorPool pool;
    VVK_CHECK_BOOL_RE(dispatch.vkCreateDescriptorPool(*m_device, &info, nullptr, &pool));
    Batch batch;
    batch.pool = vvk::DescriptorPool(pool, *m_device, dispatch);
    std::array<VkDescriptorSetLayout, batch_size> layouts;
    layouts.fill(m_layout);
    const VkDescriptorSetAllocateInfo alloc {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = pool,
        .descriptorSetCount = batch_size,
        .pSetLayouts = layouts.data(),
    };
    VVK_CHECK_BOOL_RE(dispatch.vkAllocateDescriptorSets(*m_device, &alloc, batch.sets.data()));
    m_batches.push_back(std::move(batch));
    return true;
}

bool PipelineDescriptorSets::bind(uint64_t frame, const vvk::CommandBuffer& command,
                                  VkPipelineLayout layout, std::span<VkWriteDescriptorSet> writes) {
    // Both render paths wait for the previous frame fence before reusing the
    // command buffer. Within a frame, even consecutive draws sharing a pipeline
    // need distinct sets because an update would invalidate earlier bindings.
    if (frame != m_frame) {
        m_frame = frame;
        m_next = 0;
    }
    const auto batch = m_next / batch_size;
    if (batch == m_batches.size() && !grow()) return false;
    auto set = m_batches[batch].sets[m_next++ % batch_size];
    for (auto& write : writes) write.dstSet = set;
    m_device.Dispatch().vkUpdateDescriptorSets(*m_device, static_cast<uint32_t>(writes.size()),
                                              writes.data(), 0, nullptr);
    command.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, set, {});
    return true;
}

void PipelineDescriptorSets::abandon() noexcept {
    for (auto& batch : m_batches) batch.pool.abandon();
}

void CachedGraphicsPipelineState::abandon() noexcept {
    if (descriptor_sets) descriptor_sets->abandon();
    handle.abandon();
    layout.abandon();
    pass.abandon();
    descriptor_layout.abandon();
}

std::shared_ptr<CachedGraphicsPipelineState>
GraphicsPipelineStateCache::find(std::string_view key) const {
    const auto it = m_states.find(std::string(key));
    return it == m_states.end() ? nullptr : it->second;
}

void GraphicsPipelineStateCache::store(std::string key,
                                       std::shared_ptr<CachedGraphicsPipelineState> state) {
    if (key.empty() || state == nullptr) return;
    m_states[std::move(key)] = std::move(state);
}

void GraphicsPipelineStateCache::clear() { m_states.clear(); }

void GraphicsPipelineStateCache::abandon() noexcept {
    for (auto& [_, state] : m_states) {
        if (state) state->abandon();
    }
    m_states.clear();
}

void PipelineParameters::bindCachedState(std::shared_ptr<CachedGraphicsPipelineState> state) {
    cached_state = std::move(state);
    if (!cached_state) {
        handle.reset();
        layout.reset();
        pass.reset();
        return;
    }
    handle.handle = cached_state->handle ? *cached_state->handle : VK_NULL_HANDLE;
    layout.handle = cached_state->layout ? *cached_state->layout : VK_NULL_HANDLE;
    pass.handle   = cached_state->pass ? *cached_state->pass : VK_NULL_HANDLE;
}

void PipelineParameters::resetCachedState() {
    cached_state.reset();
    handle.reset();
    layout.reset();
    pass.reset();
}

GraphicsPipeline::GraphicsPipeline() {
    m_view = VkPipelineViewportStateCreateInfo {
        .sType         = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext         = nullptr,
        .viewportCount = 1,
        .scissorCount  = 1

    };
    multisample = VkPipelineMultisampleStateCreateInfo {
        .sType                 = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext                 = nullptr,
        .rasterizationSamples  = VK_SAMPLE_COUNT_1_BIT,
        .sampleShadingEnable   = false,
        .minSampleShading      = 1.0f,
        .alphaToCoverageEnable = false,
        .alphaToOneEnable      = false,
    };

    depth = VkPipelineDepthStencilStateCreateInfo {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .pNext = nullptr
    };

    raster = VkPipelineRasterizationStateCreateInfo {
        .sType            = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext            = nullptr,
        .depthClampEnable = false,
        .polygonMode      = VK_POLYGON_MODE_FILL,
        .cullMode         = VK_CULL_MODE_NONE,
        .frontFace        = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable  = false,
        .lineWidth        = 1.0f,
    };
    m_color_attachments.push_back(VkPipelineColorBlendAttachmentState {
        .blendEnable    = false,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT });
    m_color = VkPipelineColorBlendStateCreateInfo {
        .sType           = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext           = nullptr,
        .logicOpEnable   = false,
        .logicOp         = VK_LOGIC_OP_COPY,
        .attachmentCount = (uint32_t)m_color_attachments.size(),
        .pAttachments    = m_color_attachments.data(),
    };

    m_input_assembly = VkPipelineInputAssemblyStateCreateInfo {
        .sType                  = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext                  = nullptr,
        .topology               = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
        .primitiveRestartEnable = false
    };
}

GraphicsPipeline&
GraphicsPipeline::setColorBlendStates(std::span<const VkPipelineColorBlendAttachmentState> stats) {
    m_color_attachments     = { stats.begin(), stats.end() };
    m_color.attachmentCount = (u32)m_color_attachments.size();
    m_color.pAttachments    = m_color_attachments.data();
    return *this;
}

GraphicsPipeline& GraphicsPipeline::addStage(std::shared_ptr<const ShaderSpv> spv) {
    VkShaderStageFlagBits stage = ::ToVkType(spv->stage);
    m_stage_spv_map[stage]      = std::move(spv);
    return *this;
}

GraphicsPipeline& GraphicsPipeline::addInputAttributeDescription(
    std::span<const VkVertexInputAttributeDescription> attrs) {
    m_input_attr_descriptions.insert(m_input_attr_descriptions.end(), attrs.begin(), attrs.end());
    return *this;
}
GraphicsPipeline& GraphicsPipeline::addInputBindingDescription(
    std::span<const VkVertexInputBindingDescription> binds) {
    m_input_bind_descriptions.insert(m_input_bind_descriptions.end(), binds.begin(), binds.end());
    return *this;
}
GraphicsPipeline& GraphicsPipeline::setTopology(VkPrimitiveTopology topology) {
    m_input_assembly.topology = topology;
    return *this;
}

std::string GraphicsPipeline::buildCacheKey(
    std::string_view compatibility_key,
    std::span<const VkDescriptorSetLayoutBinding> descriptors) const {
    std::size_t seed = 0xcbf29ce484222325ull;
    HashString(seed, compatibility_key);

    for (const auto& [stage, spv] : m_stage_spv_map) {
        HashValue(seed, stage);
        if (spv) HashShaderSpv(seed, *spv);
    }
    HashValue(seed, descriptors.size());
    for (const auto& binding : descriptors) HashDescriptorBinding(seed, binding);
    for (const auto& binding : m_input_bind_descriptions) {
        HashValue(seed, binding.binding);
        HashValue(seed, binding.stride);
        HashValue(seed, binding.inputRate);
    }
    for (const auto& attribute : m_input_attr_descriptions) {
        HashValue(seed, attribute.location);
        HashValue(seed, attribute.binding);
        HashValue(seed, attribute.format);
        HashValue(seed, attribute.offset);
    }
    HashValue(seed, m_view.viewportCount);
    HashValue(seed, m_view.scissorCount);
    HashValue(seed, kDynamicStates.size());
    for (const auto dynamic_state : kDynamicStates) {
        HashValue(seed, dynamic_state);
    }
    HashValue(seed, m_color_attachments.size());
    for (const auto& blend : m_color_attachments) {
        HashColorBlend(seed, blend);
    }
    HashValue(seed, m_color.logicOpEnable);
    HashValue(seed, m_color.logicOp);
    for (const auto blend_constant : m_color.blendConstants) {
        HashValue(seed, blend_constant);
    }
    HashValue(seed, m_input_assembly.topology);
    HashValue(seed, m_input_assembly.primitiveRestartEnable);
    HashValue(seed, raster.depthClampEnable);
    HashValue(seed, raster.rasterizerDiscardEnable);
    HashValue(seed, raster.polygonMode);
    HashValue(seed, raster.cullMode);
    HashValue(seed, raster.frontFace);
    HashValue(seed, raster.depthBiasEnable);
    HashValue(seed, raster.depthBiasConstantFactor);
    HashValue(seed, raster.depthBiasClamp);
    HashValue(seed, raster.depthBiasSlopeFactor);
    HashValue(seed, raster.lineWidth);
    HashValue(seed, depth.depthTestEnable);
    HashValue(seed, depth.depthWriteEnable);
    HashValue(seed, depth.depthCompareOp);
    HashValue(seed, depth.depthBoundsTestEnable);
    HashValue(seed, depth.stencilTestEnable);
    HashStencilOp(seed, depth.front);
    HashStencilOp(seed, depth.back);
    HashValue(seed, depth.minDepthBounds);
    HashValue(seed, depth.maxDepthBounds);
    HashValue(seed, multisample.rasterizationSamples);
    HashValue(seed, multisample.sampleShadingEnable);
    HashValue(seed, multisample.minSampleShading);
    HashValue(seed, multisample.alphaToCoverageEnable);
    HashValue(seed, multisample.alphaToOneEnable);
    HashValue(seed, multisample.pSampleMask != nullptr);
    if (multisample.pSampleMask != nullptr) {
        HashValue(seed, multisample.pSampleMask[0]);
    }

    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%016zx", seed);
    return std::string(compatibility_key) + "|state=" + buffer;
}

bool GraphicsPipeline::create(const Device& device, vvk::RenderPass& pass,
                              PipelineParameters& pipeline,
                              std::span<const VkDescriptorSetLayoutBinding> descriptors,
                              GraphicsPipelineStateCache* cache) {
    [[maybe_unused]] const char* debug_name = pipeline.debug_name.empty() ? "(unnamed)" : pipeline.debug_name.c_str();
    const auto cache_key =
        pipeline.cache_key.empty() ? std::string {} : buildCacheKey(pipeline.cache_key, descriptors);
    if (cache != nullptr && !cache_key.empty()) {
        if (auto cached_state = cache->find(cache_key)) {
            pipeline.bindCachedState(std::move(cached_state));
            LOG_INFO("GraphicsPipelineCache: hit name=%s key=%s cached-states=%zu",
                     debug_name,
                     cache_key.c_str(),
                     cache->size());
            return true;
        }
    }

    // All scene shaders share set zero. Cache its layout together with the pipeline
    // so a failed build cannot publish partially initialized handles to a draw.
    auto state = std::make_shared<CachedGraphicsPipelineState>();
    const bool push = device.supportExt(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) &&
                      device.handle().Dispatch().vkCmdPushDescriptorSetKHR;
    LOG_INFO("GraphicsPipeline: create name=%s stageCount=%zu bindingCount=%zu push=%s",
             debug_name, m_stage_spv_map.size(), descriptors.size(), push ? "true" : "false");
    VkDescriptorSetLayoutCreateInfo set_info {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = static_cast<uint32_t>(descriptors.size()),
        .pBindings = descriptors.data(),
    };
    if (push) set_info.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    VVK_CHECK_BOOL_RE(device.handle().CreateDescriptorSetLayout(set_info, state->descriptor_layout));
    if (!push && !descriptors.empty()) {
        state->descriptor_sets = std::make_unique<PipelineDescriptorSets>(
            device.handle(), *state->descriptor_layout, descriptors);
    }
    const VkPipelineLayoutCreateInfo layout_info {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = state->descriptor_layout.address(),
    };
    VVK_CHECK_BOOL_RE(device.handle().CreatePipelineLayout(layout_info, state->layout));

    VkPipelineDynamicStateCreateInfo dynamic_info {
        .sType             = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext             = nullptr,
        .dynamicStateCount = (uint32_t)kDynamicStates.size(),
        .pDynamicStates    = kDynamicStates.data()
    };
    std::vector<VkPipelineShaderStageCreateInfo> shaderStages;
    std::vector<vvk::ShaderModule>               shader_modules;
    shaderStages.reserve(m_stage_spv_map.size());
    shader_modules.reserve(m_stage_spv_map.size());
    for (auto& item : m_stage_spv_map) {
        auto&                           spv = item.second;
        VkPipelineShaderStageCreateInfo info {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .stage = ::ToVkType(spv->stage),
            .pName = spv->entry_point.c_str()
        };
        auto module = CreateShaderModule(device.handle(), *spv);
        if (!module) return false;
        shader_modules.emplace_back(std::move(*module));
        info.module = *shader_modules.back();
        shaderStages.push_back(info);
    }

    VkPipelineVertexInputStateCreateInfo input {
        .sType                         = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext                         = nullptr,
        .vertexBindingDescriptionCount = (uint32_t)m_input_bind_descriptions.size(),
        .pVertexBindingDescriptions    = m_input_bind_descriptions.data(),
        .vertexAttributeDescriptionCount = (uint32_t)m_input_attr_descriptions.size(),
        .pVertexAttributeDescriptions    = m_input_attr_descriptions.data()
    };

    VkGraphicsPipelineCreateInfo create {
        .sType               = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext               = nullptr,
        .stageCount          = (uint32_t)shaderStages.size(),
        .pStages             = shaderStages.data(),
        .pVertexInputState   = &input,
        .pInputAssemblyState = &m_input_assembly,
        .pViewportState      = &m_view,
        .pRasterizationState = &raster,
        .pMultisampleState   = &multisample,
        .pDepthStencilState  = &depth,
        .pColorBlendState    = &m_color,
        .pDynamicState       = &dynamic_info,
        .layout              = *state->layout,
        .renderPass          = *pass,
    };
    VVK_CHECK_BOOL_RE(device.handle().CreateGraphicsPipeline(create, state->handle));
    state->pass = std::move(pass);
    pipeline.bindCachedState(std::move(state));
    if (cache != nullptr && !cache_key.empty()) {
        cache->store(cache_key, pipeline.cached_state);
        LOG_INFO("GraphicsPipelineCache: store name=%s key=%s cached-states=%zu",
                 debug_name,
                 cache_key.c_str(),
                 cache->size());
    }
    return true;
}
