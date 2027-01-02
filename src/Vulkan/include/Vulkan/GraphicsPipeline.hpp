#pragma once
#include "Instance.hpp"
#include "Core/MapSet.hpp"
#include "Spv.hpp"
#include <array>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>

namespace wallpaper
{
namespace vulkan
{

template<typename HandleType>
struct BorrowedPipelineHandle {
    HandleType handle { VK_NULL_HANDLE };

    explicit operator bool() const noexcept { return handle != VK_NULL_HANDLE; }
    const HandleType& operator*() const noexcept { return handle; }
    void reset() noexcept { handle = VK_NULL_HANDLE; }
    void abandon() noexcept { handle = VK_NULL_HANDLE; }
};

// Only created for devices without push descriptors. A batch owns all its
// sets through the pool and grows only when a frame exceeds the previous peak.
class PipelineDescriptorSets {
public:
    PipelineDescriptorSets(const vvk::Device&, VkDescriptorSetLayout,
                           std::span<const VkDescriptorSetLayoutBinding>);
    bool bind(uint64_t frame, const vvk::CommandBuffer&, VkPipelineLayout,
              std::span<VkWriteDescriptorSet>);
    void abandon() noexcept;

private:
    static constexpr uint32_t batch_size = 8;
    struct Batch {
        vvk::DescriptorPool pool;
        std::array<VkDescriptorSet, batch_size> sets;
    };
    bool grow();

    const vvk::Device& m_device;
    VkDescriptorSetLayout m_layout;
    std::vector<VkDescriptorPoolSize> m_sizes;
    std::vector<Batch> m_batches;
    uint64_t m_frame { 0 };
    size_t m_next { 0 };
};

struct CachedGraphicsPipelineState {
    vvk::Pipeline       handle;
    vvk::PipelineLayout layout;
    vvk::RenderPass     pass;
    vvk::DescriptorSetLayout descriptor_layout;
    std::unique_ptr<PipelineDescriptorSets> descriptor_sets;

    void abandon() noexcept;
};

class GraphicsPipelineStateCache {
public:
    std::shared_ptr<CachedGraphicsPipelineState> find(std::string_view key) const;
    void store(std::string key, std::shared_ptr<CachedGraphicsPipelineState> state);
    void clear();
    void abandon() noexcept;
    std::size_t size() const noexcept { return m_states.size(); }

private:
    std::unordered_map<std::string, std::shared_ptr<CachedGraphicsPipelineState>> m_states;
};

struct PipelineParameters {
    BorrowedPipelineHandle<VkPipeline>       handle;
    BorrowedPipelineHandle<VkPipelineLayout> layout;
    BorrowedPipelineHandle<VkRenderPass>     pass;

    std::string debug_name;
    // A caller-supplied semantic key that describes the render-pass compatibility contract
    // (attachment format/load operation/depth mode). GraphicsPipeline mixes this with reflected
    // shader, descriptor, vertex-input, and fixed-function state before touching the cache,
    // mirroring game-engine PSO caches where visibility/resource residency is separate from
    // pipeline lifetime.
    std::string cache_key;
    std::shared_ptr<CachedGraphicsPipelineState> cached_state;

    void bindCachedState(std::shared_ptr<CachedGraphicsPipelineState>);
    void resetCachedState();
};

class Device;

class GraphicsPipeline : NoCopy, NoMove {
public:
    GraphicsPipeline();

    bool create(const Device&, vvk::RenderPass&, PipelineParameters&,
                std::span<const VkDescriptorSetLayoutBinding> descriptors,
                GraphicsPipelineStateCache* cache = nullptr);

    VkPipelineMultisampleStateCreateInfo   multisample {};
    VkPipelineRasterizationStateCreateInfo raster {};
    VkPipelineDepthStencilStateCreateInfo  depth {};

    GraphicsPipeline& setColorBlendStates(std::span<const VkPipelineColorBlendAttachmentState>);
    GraphicsPipeline& addStage(std::shared_ptr<const ShaderSpv>);
    GraphicsPipeline& addInputAttributeDescription(std::span<const VkVertexInputAttributeDescription>);
    GraphicsPipeline& addInputBindingDescription(std::span<const VkVertexInputBindingDescription>);
    GraphicsPipeline& setTopology(VkPrimitiveTopology);

private:
    std::string buildCacheKey(std::string_view compatibility_key,
                              std::span<const VkDescriptorSetLayoutBinding> descriptors) const;

    VkPipelineInputAssemblyStateCreateInfo         m_input_assembly {};
    std::vector<VkVertexInputBindingDescription>   m_input_bind_descriptions;
    std::vector<VkVertexInputAttributeDescription> m_input_attr_descriptions;

    VkPipelineViewportStateCreateInfo                m_view;
    VkPipelineColorBlendStateCreateInfo              m_color;
    std::vector<VkPipelineColorBlendAttachmentState> m_color_attachments;
    Map<VkShaderStageFlagBits, std::shared_ptr<const ShaderSpv>> m_stage_spv_map;
};

} // namespace vulkan
} // namespace wallpaper
