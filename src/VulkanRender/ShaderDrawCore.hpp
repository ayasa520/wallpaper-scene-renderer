#pragma once

#include "Interface/IShaderValueUpdater.h"
#include "Resource.hpp"
#include "ShaderUniformTrace.hpp"
#include "SpriteOcclusion.hpp"
#include "Scene/Scene.h"
#include "Scene/SceneShader.h"
#include "SpriteAnimation.hpp"
#include "Vulkan/Device.hpp"
#include "Vulkan/GraphicsPipeline.hpp"
#include "Vulkan/Shader.hpp"
#include "Vulkan/ImmutableMeshStore.hpp"
#include "Vulkan/StagingBuffer.hpp"
#include "VulkanPass.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace wallpaper::vulkan
{

struct ShaderDrawRequest {
    Scene*                scene { nullptr };
    SceneDraw             draw;
    int32_t               layer_id { 0 };
    bool                  execute_when_hidden { false };
    std::function<bool()> should_execute;
    std::vector<std::string> textures;
    std::string              output;
    // Post-process draws replace resolved scene color, not the multisampled scene destination.
    // Keep that target role explicit: its color-only framebuffer must neither consume nor
    // replace the depth attachment shared by the scene traversal's already prepared draws.
    bool                     resolved_scene_color { false };
    AlphaWritePolicy         alpha_write_policy { AlphaWritePolicy::Preserve };
    // A final effect draw may temporarily select the owner's blend. Store that invocation's
    // selection in the request; the shared material remains the persistent authored state.
    std::optional<BlendMode>  blend_override {};
    std::optional<bool>       depth_test_override {};
    std::optional<bool>       depth_write_override {};
    // A final material draw uses destination alpha state instead of its persistent enum.
    bool                     destination_alpha_override { false };
    bool                     premultiplied_source_blend { false };
    bool                     clear_before_draw { false };
    std::string              camera_override;
    bool                     use_active_camera_for_uniforms { false };
    bool                     use_active_camera_for_parallax { false };
    bool                     suppress_destination_parallax { false };
    ShaderModelSpace         model_space { ShaderModelSpace::Object };
    bool                     reflection_pass { false };
    bool                     reflection_raster { false };
    bool                     reflection_snapshot { false };
    std::string              effect_snapshot_camera;
    sprite_map_t             sprites_map;
    bool                     model_pass { false };
    // Attachment ownership is independent of raw properties. Main/reflection draws share scene
    // depth, model targets own their depth, and ordinary effect FBOs remain color-only. The graph
    // captures effective test/write values for residency before mutable material state changes.
    bool                     shared_depth { false };
    bool                     depth_test { false };
    bool                     depth_write { false };
    bool                     clear_depth { true };
    // Scene depth is reversed (near = 1, far = 0): every depth-tested pass keeps the nearest
    // fragment with GREATER and starts from a far-cleared buffer of 0. There is no other compare
    // mode; depth-test off and depth-write off are the only variations.
    float                    depth_clear { 0.0f };
};

struct ShaderDrawState {
    std::vector<ImageSlotsRef> vk_textures;
    std::vector<i32>           vk_tex_binding;
    std::vector<VkImageMemoryBarrier> input_barriers;
    VkPipelineStageFlags input_stages {};
    ImageParameters            vk_output;
    ImageParameters            vk_resolve;
    VkSampleCountFlagBits      sample_count { VK_SAMPLE_COUNT_1_BIT };
    bool                       resolve_msaa { false };
    bool                       alpha_to_coverage { false };

    bool                          dyn_vertex { false };
    bool                          skip_empty_particles { false };
    bool                          force_dyn_upload { false };
    uint64_t                      uploaded_mesh_revision { 0 };
    std::shared_ptr<ImmutableMeshGpu> immutable_mesh;
    std::vector<StagingBufferRef> vertex_bufs;
    StagingBufferRef              index_buf;
    StagingBufferRef              ubo_buf;
    StagingBufferRef              storage_buf;
    uint32_t                      storage_binding { 0 };

    VkClearValue        clear_value;
    VkClearValue        depth_clear_value;
    bool                blending { false };
    vvk::Framebuffer    fb;
    VmaImageParameters* depth_stencil_image_ref { nullptr };
    PipelineParameters  pipeline;
    u32                 draw_count { 0 };
    u32                 index_element_bytes { 2 };

    std::function<void()> update_dynamic_mesh_op;
    std::function<void()> update_op;
};

// The graph-facing request and prepared Vulkan state are deliberately separate. The core keeps a
// combined internal object only so preparation helpers can receive one stable reference without
// leaking prepared resources back through RenderGraph::addPass().
struct ShaderDrawData : ShaderDrawRequest, ShaderDrawState {};

struct ShaderDrawRenderState {
    VkPipelineColorBlendAttachmentState color_blend {};
    VkAttachmentLoadOp                  color_load_op { VK_ATTACHMENT_LOAD_OP_DONT_CARE };

    bool canSkipEmptyParticles(const ShaderDrawData&) const;
};

ShaderDrawRenderState BuildShaderDrawRenderState(const SceneMaterial&, ShaderDrawData&);
void ApplyShaderDrawMaterialPipelineState(const SceneMaterial&, const ShaderDrawData&,
                                          GraphicsPipeline&);

struct ShaderDrawAttachmentDescription {
    VkFormat            format { VK_FORMAT_UNDEFINED };
    VkAttachmentLoadOp  depth_load_op { VK_ATTACHMENT_LOAD_OP_DONT_CARE };
    VkAttachmentStoreOp depth_store_op { VK_ATTACHMENT_STORE_OP_DONT_CARE };
    VkAttachmentLoadOp  stencil_load_op { VK_ATTACHMENT_LOAD_OP_DONT_CARE };
    VkAttachmentStoreOp stencil_store_op { VK_ATTACHMENT_STORE_OP_DONT_CARE };
    VkImageLayout       initial_layout { VK_IMAGE_LAYOUT_UNDEFINED };
    VkImageLayout       final_layout { VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    std::string_view    cache_tag;

    bool enabled() const { return format != VK_FORMAT_UNDEFINED; }
};

ShaderDrawAttachmentDescription SceneDepthAttachmentDescription(bool clear_depth);

struct ShaderDrawPipelineContext {
    const ShaderDrawData& data;
    const SceneMesh&      mesh;
    const SceneMaterial&  material;
    const std::vector<VkVertexInputBindingDescription>& binding_descriptions;
    const std::vector<VkVertexInputAttributeDescription>& attribute_descriptions;
    const ShaderDrawRenderState& render_state;
};

class DrawDescriptors;

struct ShaderDrawRecordContext {
    const ShaderDrawData& data;
    const Device&         device;
    RenderingResources&   resources;
    DrawDescriptors&      visible_descriptors;
};

std::optional<vvk::RenderPass> CreateShaderDrawRenderPass(
    const vvk::Device&, VkFormat, VkAttachmentLoadOp, VkImageLayout,
    const ShaderDrawAttachmentDescription& = {},
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT, bool resolve_msaa = false);
// Dynamic targets must use their render pass's actual color format. Masked draws
// always composite into an RGBA8 attachment and can use the default.
std::string ShaderDrawPipelineCompatibilityKey(
    VkAttachmentLoadOp, bool model_pass, VkAttachmentLoadOp model_depth_load_op,
    const ShaderDrawAttachmentDescription& = {},
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT, bool resolve_msaa = false,
    VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM);
void UpdateShaderDrawUniform(StagingBuffer*, const StagingBufferRef&,
                             const ShaderReflected::Block&, std::string_view,
                             std::span<const float>);

class ShaderDrawExtension {
public:
    virtual ~ShaderDrawExtension() = default;

    virtual bool configure(const Device&, const ShaderDrawData&, const SceneMesh&) = 0;
    virtual std::vector<std::string_view> resourceTextures(const SceneMesh&) const = 0;
    virtual bool refreshTextures(Scene&, const Device&, const ShaderDrawData&) = 0;
    virtual bool refreshFramebuffers(const Device&, RenderingResources&, const ShaderDrawData&) = 0;
    virtual void dropFramebuffers() = 0;
    virtual bool preparePipelines(const Device&, RenderingResources&,
                                  const ShaderDrawPipelineContext&) = 0;
    virtual void updateUniform(StagingBuffer*, std::string_view, std::span<const float>) = 0;
    virtual bool hasUniform(std::string_view) const = 0;
    virtual void updateMaterialUniforms(StagingBuffer*, const SceneMaterial&) = 0;
    virtual void initializeUniforms(StagingBuffer*) = 0;
    virtual void recordIndexed(const ShaderDrawRecordContext&) = 0;
    virtual void destroy(RenderingResources&) = 0;
};

class ShaderDrawCore {
public:
    explicit ShaderDrawCore(const ShaderDrawRequest&);

    void setExtension(ShaderDrawExtension* extension) { m_extension = extension; }

    bool prepare(Scene&, const Device&, RenderingResources&);
    bool refreshResources(Scene&, const Device&, RenderingResources&);
    bool refreshImportedTextureBindings(Scene&, const Device&);
    void dropOutputFramebuffers();
    void updateBeforeUpload();
    bool warmupPipeline(Scene&, const Device&, RenderingResources&);
    void execute(const Device&, RenderingResources&);
    void destroy(RenderingResources&);

    std::string residencyKey(std::string_view pass_kind) const;
    std::string profileName(std::string_view pass_kind) const;
    bool canReuseForResidency(const ShaderDrawCore&) const;
    void absorbResidencyGraphState(const ShaderDrawCore&);
    bool referencesRenderTarget(std::string_view) const;
    bool referencesImportedTexture(std::string_view) const;
    void setTexture(u32 index, std::string_view texture_key);

    const ShaderDrawData& data() const { return m_desc; }
    VulkanPass::LayerBindings layerBindings(std::span<std::string> releases) {
        return { m_desc.layer_id, m_desc.output, m_desc.textures, releases };
    }

private:
    ShaderDrawData       m_desc;
    std::unique_ptr<SpriteOcclusion> m_sprite_query;
    // Keep the draw identity by value. A topology diff can retire the source node or the
    // object's publication resources before querying the old pass. The copied generation
    // remains valid throughout residency matching and does not dereference retired storage.
    uint64_t             m_draw_identity { 0 };
    // Capture persistent raster state by value. Both graph generations can reference the same
    // mutable material, so dereferencing their material pointers cannot detect a live change.
    BlendMode            m_material_blend { BlendMode::Disable };
    SceneCullMode        m_material_cull { SceneCullMode::None };
    SceneAlphaWriting    m_material_alpha_writing { SceneAlphaWriting::Default };
    // Only development draws retain uploaded values for structural trace serialization.
    // Production keeps the upload callback but owns no copies of those uniform payloads.
    uint64_t             m_trace_draw_sequence { 0 };
    // Uniform updates precede the shared staging upload and may also run during graph
    // preparation. Retain optional per-pass writes until the actual draw is recorded,
    // so diagnostics can associate current values with a submitted command instead of
    // mistaking warmup or a repeated scene clock for another rendered invocation.
    [[no_unique_address]] ShaderUniformTrace m_trace_uniform_writes;
    ShaderDrawExtension* m_extension { nullptr };
};

} // namespace wallpaper::vulkan
