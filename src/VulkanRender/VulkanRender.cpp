#include "VulkanRender.hpp"
#include <typeinfo>

#include "Utils/Logging.h"
#include "RenderGraph/RenderGraph.hpp"
#include "Scene/Scene.h"
#include "Scene/SceneMesh.h"
#include "Scene/SceneResidency.h"
#include "SpecTexs.hpp"
#include "Interface/IImageParser.h"
#include "Interface/IShaderValueUpdater.h"

#include "Utils/Algorism.h"

#include "Vulkan/Device.hpp"
#include "Vulkan/TextureCache.hpp"
#include "Vulkan/Swapchain.hpp"
#include "Vulkan/VideoTextureCache.hpp"
#include "Vulkan/VulkanExSwapchain.hpp"

#include "Msaa.hpp"
#include "PassCommon.hpp"
#include "VulkanPass.hpp"
#include "FinPass.hpp"
#include "CopyPass.hpp"
#include "CustomShaderPass.hpp"
#include "Resource.hpp"
#include "RenderCommandTrace.hpp"
#include "GpuPassProfiler.hpp"
#include "Vulkan/Util.hpp"

#include "Core/ArrayHelper.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if ENABLE_RENDERDOC_API
#    include "RenderDoc.h"
#endif

using namespace wallpaper::vulkan;

constexpr uint64_t vk_wait_time { 10u * 1000u * 1000000u };
constexpr uint32_t vk_command_num { 1 };

constexpr std::array base_device_exts {
    Extension { false, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME },
    Extension { false, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME },
    Extension { false, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME },
    // This renderer requests Vulkan 1.1, where image-format lists are not core.
    // VK_EXT_image_drm_format_modifier therefore requires the KHR dependency to
    // be enabled explicitly (VUID-vkCreateDevice-ppEnabledExtensionNames-01387).
    Extension { false, VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME },
    Extension { false, VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME },
    // Only multisampled model depth needs a separate resolve pass.
    Extension { false, VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME },
    Extension { false, VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME },
    Extension { false, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME },
    Extension { false, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME }
};

namespace
{

std::mutex& VulkanInitMutex() {
    static std::mutex mutex;
    return mutex;
}

// A destination may invoke the same pass more than once. Match the nth invocation
// to the nth old pass even when an earlier invocation cannot keep its pipeline.
struct ResidentPassGroup {
    std::vector<std::shared_ptr<VulkanPass>> passes;
    size_t next { 0 };
};

void DestroyPassOnce(VulkanPass* pass, const Device& device, RenderingResources& resources,
                     std::unordered_set<VulkanPass*>& destroyed) {
    if (pass == nullptr || !destroyed.insert(pass).second) return;
    pass->destory(device, resources);
}

void WalkSceneMeshes(wallpaper::SceneNode* node,
                     const std::function<void(wallpaper::SceneMesh&)>& fn) {
    if (node == nullptr) return;
    if (auto* mesh = node->Mesh(); mesh != nullptr) fn(*mesh);
    for (auto& child : node->GetChildren()) {
        WalkSceneMeshes(child.get(), fn);
    }
}

void ReleaseUploadedFileMeshCpu(wallpaper::Scene& scene) {
    const auto release = [&](wallpaper::SceneMesh& mesh) {
        if (mesh.FileImmutable() && mesh.HasCpuPayload()) mesh.ReleaseCpuPayload();
    };
    WalkSceneMeshes(scene.sceneGraph.get(), release);
    for (auto& [_, object] : scene.sceneObjects) {
        if (object == nullptr) continue;
        for (auto* node : object->RuntimeNodes()) WalkSceneMeshes(node, release);
    }
}

const char* ExternalMemoryPreferenceName(wallpaper::ExternalFrameMemoryPreference preference) {
    switch (preference) {
    case wallpaper::ExternalFrameMemoryPreference::HostVisible: return "host-visible";
    case wallpaper::ExternalFrameMemoryPreference::DeviceLocal: return "device-local";
    case wallpaper::ExternalFrameMemoryPreference::Default:
    default: return "default";
    }
}

} // namespace

struct VulkanRender::Impl {
    Impl()  = default;
    ~Impl() = default;

    bool init(RenderInitInfo);
    void destroy();

    void drawFrame(Scene&);
    void setPaused(bool paused);
    void setOffscreenFrameReleaseCallback(OffscreenFrameReleaseCallback callback);
    void setOffscreenFrameReadyCallback(OffscreenFrameReadyCallback callback);
    bool reconfigureOffscreenExport(uint32_t width,
                                    uint32_t height,
                                    TexTiling tiling,
                                    ExternalFrameExportMode export_mode,
                                    uint32_t export_drm_fourcc,
                                    const std::vector<uint64_t>& export_drm_modifiers,
                                    ExternalFrameMemoryPreference memory_preference);

    bool CreateRenderingResource(RenderingResources&);
    void DestroyRenderingResource(RenderingResources&);

    void clearLastRenderGraph(bool clear_scene_caches);
    void forgetCompiledPasses();
    void finishSubmission();
    void prepareInitialPasses(const Scene&, const rg::RenderGraph&, std::span<const rg::NodeID>);
    void releasePendingSceneResources(Scene&);
    void compileRenderGraph(Scene&, rg::RenderGraph&, bool refresh_resources_only);
    void warmupRenderGraphPipelines(Scene&, rg::RenderGraph&);
    void refreshImportedTextures(Scene&);
    void UpdateCameraFillMode(Scene&, wallpaper::FillMode);

    bool initRes();
    bool beginFrameCommands();
    void drawFrameSwapchain();
    void drawFrameOffscreen(Scene&);
    bool drainOffscreenFrame();
    int  m_compiled_msaa_samples { -1 };
    void dropCompiledPassFramebuffers();
    void setRenderTargetSize(Scene&);
    bool isDeviceFaultResult(VkResult) const;
    bool checkVkResult(VkResult, const char* operation);
    void abandonDeviceOwnedResourcesAfterFault();

    Instance                m_instance;
    std::unique_ptr<Device> m_device;

    std::unique_ptr<FinPass> m_finpass { nullptr };
    ReDrawCB                 m_redraw_cb;

    std::unique_ptr<StagingBuffer> m_vertex_buf { nullptr };
    std::unique_ptr<StagingBuffer> m_dyn_buf { nullptr };

    vvk::CommandBuffers m_cmds;
    vvk::CommandBuffer  m_render_cmd;

    bool m_with_surface { false };
    bool m_inited { false };
    bool m_pass_loaded { false };
    bool m_device_faulted { false };
    bool m_device_fault_log_emitted { false };
    /*
     * Offscreen pipelining: the frame fence is waited at the start of the NEXT
     * draw (or before any structural GPU change) instead of right after
     * submit, so the render thread publishes the exported slot immediately.
     * m_offscreen_acquire_export_ok gates the per-slot acquire SYNC_FD export;
     * when it is false every frame keeps the historical synchronous wait.
     */
    bool m_offscreen_fence_pending { false };
    bool m_offscreen_acquire_export_ok { false };
    bool m_trace_next_offscreen_frame { true };

    std::unique_ptr<VulkanExSwapchain> m_ex_swapchain;
    RenderingResources                 m_rendering_resources;
    OffscreenFrameReleaseCallback      m_offscreen_frame_release_cb;
    OffscreenFrameReadyCallback        m_offscreen_frame_ready_cb;

    const auto& recordingPasses() const {
        return m_initial_passes.empty() ? m_passes : m_initial_passes;
    }
    std::vector<VulkanPass*> m_passes;
    std::vector<VulkanPass*> m_initial_passes;
    std::vector<std::shared_ptr<rg::Pass>> m_compiled_pass_refs;
    std::vector<std::function<void()>> m_frame_submitted_callbacks;

    [[no_unique_address]] GpuPassProfiler m_gpu_profiler;
};

VulkanRender::VulkanRender(): pImpl(std::make_unique<Impl>()) {}
VulkanRender::~VulkanRender() { pImpl->destroy(); };

bool VulkanRender::inited() const { return pImpl->m_inited; }
bool VulkanRender::supportsGeometryShaders() const {
    return pImpl->m_device->features().geometryShader;
}

bool VulkanRender::init(RenderInitInfo info) { return pImpl->init(info); }
void VulkanRender::destroy() { pImpl->destroy(); }
void VulkanRender::drawFrame(Scene& scene) { pImpl->drawFrame(scene); };
void VulkanRender::setPaused(bool paused) { pImpl->setPaused(paused); };
void VulkanRender::setOffscreenFrameReleaseCallback(OffscreenFrameReleaseCallback callback) {
    pImpl->setOffscreenFrameReleaseCallback(std::move(callback));
};
void VulkanRender::setOffscreenFrameReadyCallback(OffscreenFrameReadyCallback callback) {
    pImpl->setOffscreenFrameReadyCallback(std::move(callback));
};
bool VulkanRender::reconfigureOffscreenExport(
    uint32_t width,
    uint32_t height,
    TexTiling tiling,
    ExternalFrameExportMode export_mode,
    uint32_t export_drm_fourcc,
    const std::vector<uint64_t>& export_drm_modifiers,
    ExternalFrameMemoryPreference memory_preference) {
    return pImpl->reconfigureOffscreenExport(width,
                                             height,
                                             tiling,
                                             export_mode,
                                             export_drm_fourcc,
                                             export_drm_modifiers,
                                             memory_preference);
};
void VulkanRender::clearLastRenderGraph(bool clear_scene_caches) {
    pImpl->clearLastRenderGraph(clear_scene_caches);
};
void VulkanRender::compileRenderGraph(Scene& scene, rg::RenderGraph& rg, bool refresh_resources_only) {
    pImpl->compileRenderGraph(scene, rg, refresh_resources_only);
};
void VulkanRender::warmupRenderGraphPipelines(Scene& scene, rg::RenderGraph& rg) {
    pImpl->warmupRenderGraphPipelines(scene, rg);
};
void VulkanRender::refreshImportedTextures(Scene& scene) {
    pImpl->refreshImportedTextures(scene);
};
void VulkanRender::resizeSceneOutput(Scene& scene, wallpaper::FillMode fill) {
    // Publish output-dependent scene metadata before the retained script host
    // receives its resize event. The next ordinary draw refreshes affected GPU
    // state after callback mutations; none of this advances scene or path time.
    pImpl->UpdateCameraFillMode(scene, fill);
    pImpl->setRenderTargetSize(scene);
    scene.MarkRenderGraphResourcesDirty();
}
void VulkanRender::UpdateCameraFillMode(Scene& scene, wallpaper::FillMode fill) {
    pImpl->UpdateCameraFillMode(scene, fill);
};

wallpaper::ExSwapchain* VulkanRender::exSwapchain() const { return pImpl->m_ex_swapchain.get(); };

bool VulkanRender::Impl::init(RenderInitInfo info) {
    if (m_inited) return true;

    /*
     * Independent-display mode can start several scene renderers from the same
     * process. NVIDIA's Vulkan loader/ICD path has shown crashes when multiple
     * threads create instances and devices at the exact same time, so serialize
     * the one-time Vulkan bootstrap for this backend. The lock is deliberately
     * held only during init(); steady-state rendering remains fully parallel.
     */
    std::lock_guard<std::mutex> vulkan_init_lock(VulkanInitMutex());
    if (m_inited) return true;

    m_redraw_cb = info.redraw_callback;
    VkExtent2D extent { info.width, info.height };
    LOG_INFO("set swapchain image size: %ux%u", extent.width, extent.height);

    std::vector<Extension> inst_exts;
    std::vector<Extension> device_exts { base_device_exts.begin(), base_device_exts.end() };

    // Windowed presentation only needs the swapchain. Keep memory FD
    // interop available for embedded video when the driver provides it.
    device_exts.push_back({ info.offscreen, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME });
    if (info.render_node.empty())
        device_exts.push_back({ false, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME });
    if (! info.offscreen) {
        std::transform(info.surface_info.instanceExts.begin(),
                       info.surface_info.instanceExts.end(),
                       std::back_inserter(inst_exts),
                       [](const auto& s) {
                           return Extension { true, s.c_str() };
                       });
        device_exts.push_back({ true, VK_KHR_SWAPCHAIN_EXTENSION_NAME });
    }

    std::vector<InstanceLayer> inst_layers;
    // valid layer
    if (wallpaper::diagnostics::Enabled && info.enable_valid_layer) {
        inst_layers.push_back({ true, VALIDATION_LAYER_NAME });
        LOG_INFO("vulkan valid layer \"%s\" enabled", VALIDATION_LAYER_NAME.data());
    }

    if (! Instance::Create(m_instance, inst_exts, inst_layers)) {
        LOG_ERROR("init vulkan failed");
        return false;
    }
    if (! info.offscreen) {
        VkSurfaceKHR surface;
        VVK_CHECK_ACT(
            {
                LOG_ERROR("create vulkan surface failed");
                return false;
            },
            info.surface_info.createSurfaceOp(*m_instance.inst(), &surface));
        m_instance.setSurface(VkSurfaceKHR(surface));
        m_with_surface = true;
    }
    {
        DeviceRequest request {
            .extensions = device_exts,
            .uuid = info.uuid,
            .driver_uuid = info.driver_uuid,
            .render_node = info.render_node,
        };
        if (info.device_preference == wallpaper::VulkanDevicePreference::PreferIntegrated)
            request.preferred = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        else if (info.device_preference == wallpaper::VulkanDevicePreference::PreferDiscrete)
            request.preferred = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;

        m_device = std::make_unique<Device>();
        if (! Device::Create(m_instance, request, extent, *m_device)) {
            LOG_ERROR("init vulkan device failed");
            return false;
        }
    }

    if (info.offscreen) {
        if (info.ex_swapchain_factory) {
            const RenderInitInfo::ExSwapchainHandles handles {
                .instance = *m_instance.inst(),
                .physical_device = *m_device->gpu(),
                .device = *m_device->handle(),
                .graphics_queue = *m_device->graphics_queue().handle,
                .graphics_queue_family = m_device->graphics_queue().family_index,
                .renderer_device = m_device.get(),
            };
            m_ex_swapchain = info.ex_swapchain_factory(handles);
        } else {
            m_ex_swapchain = CreateExSwapchain(*m_device,
                                               extent.width,
                                               extent.height,
                                               (info.offscreen_tiling == TexTiling::OPTIMAL
                                                    ? VK_IMAGE_TILING_OPTIMAL
                                                    : VK_IMAGE_TILING_LINEAR),
                                               info.export_mode,
                                               info.export_drm_fourcc,
                                               info.export_drm_modifiers,
                                               info.export_memory_preference);
        }
        if (!m_ex_swapchain) {
            LOG_ERROR("failed to create offscreen swapchain");
            return false;
        }
        m_with_surface = false;
    }

    m_inited = initRes();
    return m_inited;
}

bool VulkanRender::Impl::isDeviceFaultResult(VkResult result) const {
    return result == VK_ERROR_DEVICE_LOST || result == VK_TIMEOUT;
}

bool VulkanRender::Impl::checkVkResult(VkResult result, const char* operation) {
    if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR) return true;

    const char* operation_name = operation ? operation : "unknown operation";
    if (isDeviceFaultResult(result)) {
        m_device_faulted = true;
        m_pass_loaded = false;
        if (!m_device_fault_log_emitted) {
            // Device loss is terminal for this VulkanRender instance.  Continuing to submit frames
            // only repeats VK_ERROR_DEVICE_LOST, and destroying every pipeline after an NVIDIA Xid
            // can enter driver teardown paths that have appeared in the Arsenal crash stacks.
            LOG_ERROR("HanabiScene Vulkan: device became unhealthy during %s (%s); "
                      "suppressing future frame submissions and abandoning deep Vulkan teardown",
                      operation_name,
                      vvk::ToString(result));
            m_device_fault_log_emitted = true;
        }
        return false;
    }

    LOG_ERROR("HanabiScene Vulkan: %s failed with %s", operation_name, vvk::ToString(result));
    return false;
}

bool VulkanRender::Impl::initRes() {
    m_finpass = m_with_surface
        ? std::make_unique<FinPass>(VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_QUEUE_FAMILY_IGNORED)
        : std::make_unique<FinPass>(VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_EXTERNAL);

    m_vertex_buf = std::make_unique<StagingBuffer>(*m_device,
                                                   2 * 1024 * 1024,
                                                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                                       VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    m_dyn_buf    = std::make_unique<StagingBuffer>(*m_device,
                                                2 * 1024 * 1024,
                                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                                    VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    if (! m_vertex_buf->allocate()) return false;
    if (! m_dyn_buf->allocate()) return false;
    {
        auto& pool = m_device->cmd_pool();
        VVK_CHECK_BOOL_RE(pool.Allocate(vk_command_num, VK_COMMAND_BUFFER_LEVEL_PRIMARY, m_cmds));
        m_render_cmd = vvk::CommandBuffer(m_cmds[0], m_device->handle().Dispatch());
    }
    if (! CreateRenderingResource(m_rendering_resources)) return false;

#if ENABLE_RENDERDOC_API
    load_renderdoc_api();
#endif
    return true;
}

void VulkanRender::Impl::abandonDeviceOwnedResourcesAfterFault() {
    // Once the GPU has reported timeout/device-lost, Vulkan object destruction is no longer a safe
    // cleanup mechanism on the observed NVIDIA path.  This routine intentionally abandons wrapper
    // ownership so process shutdown or backend replacement does not call back into driver destroy
    // functions with a broken device.  The leaked objects are bounded to this renderer instance and
    // are preferable to a SIGSEGV while switching away from the failed scene.
    m_rendering_resources.composition.abandon();
    m_rendering_resources.sem_swap_wait_image.abandon();
    for (auto& semaphore : m_rendering_resources.sem_offscreen_acquire) semaphore.abandon();
    m_rendering_resources.fence_frame.abandon();
    m_rendering_resources.command.abandon();
    for (auto& [_, attachment] : m_rendering_resources.model_depth_images) {
        auto& image = attachment.image;
        image.sampler.abandon();
        image.view.abandon();
        image.handle.abandon();
        if (attachment.resolve.has_value()) {
            auto& resolve = *attachment.resolve;
            resolve.framebuffer.abandon();
            resolve.pass.abandon();
            resolve.image.sampler.abandon();
            resolve.image.view.abandon();
            resolve.image.handle.abandon();
        }
    }
    m_rendering_resources.model_depth_images.clear();
    m_rendering_resources.masked_draw_attachments.abandon();
    if (m_rendering_resources.pipeline_cache) {
        m_rendering_resources.pipeline_cache->abandon();
    }
    m_rendering_resources.immutable_meshes.abandon();
    m_rendering_resources.vertex_buf = nullptr;
    m_rendering_resources.dyn_buf = nullptr;

    m_render_cmd.abandon();
    m_cmds.abandon();
    forgetCompiledPasses();
    (void)m_finpass.release();
    (void)m_vertex_buf.release();
    (void)m_dyn_buf.release();
    (void)m_ex_swapchain.release();
    (void)m_device.release();
    m_instance.Abandon();
    m_inited = false;
    m_pass_loaded = false;
}

void VulkanRender::Impl::destroy() {
    if (! m_inited && !m_device_faulted) return;
    if (m_device_faulted) {
        abandonDeviceOwnedResourcesAfterFault();
        return;
    }
    if (m_device && m_device->handle()) {
        if (!checkVkResult(m_device->handle().WaitIdle(), "device wait idle before destroy")) {
            abandonDeviceOwnedResourcesAfterFault();
            return;
        }

        m_rendering_resources.composition.reset();
        for (auto& p : m_passes) {
            p->destory(*m_device, m_rendering_resources);
        }
        forgetCompiledPasses();
        if (m_rendering_resources.pipeline_cache) {
            m_rendering_resources.pipeline_cache->clear();
        }
        m_rendering_resources.pipeline_cache.reset();
        m_rendering_resources.model_depth_images.clear();
        m_rendering_resources.masked_draw_attachments.clear();
        m_rendering_resources.immutable_meshes.clear();
        m_vertex_buf->destroy();
        m_dyn_buf->destroy();

        m_rendering_resources.command.reset();
        m_render_cmd.reset();
        m_cmds.reset();

        m_gpu_profiler.reset();
    }
    m_rendering_resources.sem_swap_wait_image.reset();
    for (auto& semaphore : m_rendering_resources.sem_offscreen_acquire) semaphore.reset();
    m_offscreen_fence_pending = false;
    m_offscreen_acquire_export_ok = false;
    m_rendering_resources.fence_frame.reset();
    m_rendering_resources.vertex_buf = nullptr;
    m_rendering_resources.dyn_buf = nullptr;
    m_finpass.reset();
    m_vertex_buf.reset();
    m_dyn_buf.reset();
    m_ex_swapchain.reset();
    m_device.reset();
    m_instance.Destroy();
    m_with_surface = false;
    m_inited = false;
    m_pass_loaded = false;
}

bool VulkanRender::Impl::CreateRenderingResource(RenderingResources& rr) {
    rr.mip_history = {};
    rr.command = m_render_cmd;
    VVK_CHECK_BOOL_RE(m_device->handle().CreateFence(
        VkFenceCreateInfo {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_FENCE_CREATE_SIGNALED_BIT,
        },
        rr.fence_frame));

    rr.fence_frame.Reset();

    if (m_with_surface) {
        VkSemaphoreCreateInfo ci { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                                   .pNext = nullptr };
        VVK_CHECK_BOOL_RE(m_device->handle().CreateSemaphore(ci, rr.sem_swap_wait_image));
    } else {
        /*
         * Best effort: drivers without SYNC_FD semaphore export simply keep
         * the synchronous per-frame fence wait, so failures here only disable
         * the pipelined publish, never the renderer.
         */
        VkExportSemaphoreCreateInfo export_ci {
            .sType       = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            .pNext       = nullptr,
            .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        VkSemaphoreCreateInfo ci { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                                   .pNext = &export_ci };
        m_offscreen_acquire_export_ok =
            m_device->supportExt(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME) &&
            m_device->handle().Dispatch().vkGetSemaphoreFdKHR &&
            m_device->gpu().SupportsSyncFdExport();
        for (auto& semaphore : rr.sem_offscreen_acquire) {
            if (!m_offscreen_acquire_export_ok) break;
            if (m_device->handle().CreateSemaphore(ci, semaphore) != VK_SUCCESS)
                m_offscreen_acquire_export_ok = false;
        }
        if (!m_offscreen_acquire_export_ok) {
            for (auto& semaphore : rr.sem_offscreen_acquire) semaphore.reset();
            LOG_INFO("offscreen acquire SYNC_FD export unavailable; "
                     "keeping synchronous frame fence waits");
        }
    }

    rr.vertex_buf = m_vertex_buf.get();
    rr.dyn_buf    = m_dyn_buf.get();
    rr.pipeline_cache = std::make_shared<GraphicsPipelineStateCache>();
    return true;
}

void VulkanRender::Impl::DestroyRenderingResource(RenderingResources& rr) {}

// VulkanExSwapchain* VulkanRender::exSwapchain() const { return m_ex_swapchain.get(); }

void VulkanRender::Impl::drawFrame(Scene& scene) {
    if (m_device_faulted) return;
    if (! (m_inited && m_pass_loaded)) return;
    // Polling video can overwrite a CUDA transfer buffer or retire the VA
    // surface still read by the last offscreen command buffer.
    if (!drainOffscreenFrame()) return;
    // The QuickJS host records getVideoTexture().play()/pause() decisions on Scene before the
    // renderer polls GStreamer. Applying them here keeps hidden authored videos from decoding
    // while prepared passes can still reuse the last uploaded frame when they are invisible.
    m_device->video_tex_cache().ApplyPlaybackStates(scene.videoTexturePaused,
                                                    scene.videoTextureStopped,
                                                    scene.videoTextureRates,
                                                    scene.videoTextureLoops);
    m_device->video_tex_cache().ApplyPlayRequests(scene.videoTexturePlayRequests);
    // setCurrentTime() requests are one-shot decoder commands, so the video cache consumes and
    // removes only the requests whose concrete GStreamer pipeline already exists.
    m_device->video_tex_cache().ApplySeekRequests(scene.videoTextureSeekRequests);
    m_device->video_tex_cache().Poll();
    m_device->video_tex_cache().PublishRuntimeStates(scene.videoTextureRuntimeStates);
    m_rendering_resources.scene = &scene;

#if ENABLE_RENDERDOC_API
    if (rdoc_api)
        rdoc_api->StartFrameCapture(
            RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE((VkInstance)m_instance.inst()), NULL);
#endif

    if (m_instance.offscreen()) {
        drawFrameOffscreen(scene);
    } else {
        drawFrameSwapchain();
    }

    if (m_redraw_cb) m_redraw_cb();

#if ENABLE_RENDERDOC_API
    if (rdoc_api)
        rdoc_api->EndFrameCapture(
            RENDERDOC_DEVICEPOINTER_FROM_VKINSTANCE((VkInstance)m_instance.inst()), NULL);
#endif
}

void VulkanRender::Impl::setPaused(bool paused) {
    if (!m_inited) return;
    m_device->video_tex_cache().SetGlobalPaused(paused);
}

void VulkanRender::Impl::setOffscreenFrameReleaseCallback(
    OffscreenFrameReleaseCallback callback) {
    m_offscreen_frame_release_cb = std::move(callback);
}

void VulkanRender::Impl::setOffscreenFrameReadyCallback(
    OffscreenFrameReadyCallback callback) {
    m_offscreen_frame_ready_cb = std::move(callback);
}

bool VulkanRender::Impl::reconfigureOffscreenExport(
    uint32_t width,
    uint32_t height,
    TexTiling tiling,
    ExternalFrameExportMode export_mode,
    uint32_t export_drm_fourcc,
    const std::vector<uint64_t>& export_drm_modifiers,
    ExternalFrameMemoryPreference memory_preference) {
    if (!m_inited || !m_device || !m_ex_swapchain || !m_instance.offscreen())
        return false;

    // Retire deferred staging before Reconfigure() waits the device idle and
    // replaces the exported ring the pending submission rendered into.
    if (!drainOffscreenFrame()) return false;
    m_rendering_resources.composition.reset();
    const bool ok = m_ex_swapchain->Reconfigure(*m_device,
                                                width,
                                                height,
                                                tiling == TexTiling::OPTIMAL
                                                    ? VK_IMAGE_TILING_OPTIMAL
                                                    : VK_IMAGE_TILING_LINEAR,
                                                export_mode,
                                                export_drm_fourcc,
                                                export_drm_modifiers,
                                                memory_preference);
    if (ok) {
        // Framebuffer sizing, projection and the final output pass all consume
        // this extent. Publish it only after the exported generation is ready so
        // the retained scene cannot prepare against a failed replacement size.
        m_device->set_out_extent(VkExtent2D { width, height });
    }
    LOG_INFO("HanabiScene Vulkan: offscreen export reconfigure %s size=%ux%u "
             "fourcc=0x%08x modifier-count=%zu first-modifier=0x%016llx memory=%s",
             ok ? "succeeded" : "failed",
             width,
             height,
             export_drm_fourcc,
             export_drm_modifiers.size(),
             export_drm_modifiers.empty()
                 ? 0ull
                 : static_cast<unsigned long long>(export_drm_modifiers.front()),
             ExternalMemoryPreferenceName(memory_preference));
    return ok;
}

void VulkanRender::Impl::refreshImportedTextures(Scene& scene) {
    if (!m_device) return;
    // CreateTex() can replace a texture the deferred submission still samples.
    (void)drainOffscreenFrame();

    for (const auto& key : scene.dirtyImportedTextureKeys) {
        scene.DropParsedImageCache(key);
        auto image = scene.ParseImageBlockingCached(key);
        if (!image) continue;
        m_device->tex_cache().CreateTex(*image);
        scene.DropParsedImageCache(key);
    }
    scene.dirtyImportedTextureKeys.clear();
}

bool VulkanRender::Impl::beginFrameCommands() {
    auto& rr = m_rendering_resources;
    const VkCommandBufferBeginInfo begin {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (!checkVkResult(rr.command.Begin(begin), "begin frame command buffer")) return false;
    ++rr.draw_index;
    BeginRenderCommandTrace(rr);
    return true;
}

void VulkanRender::Impl::drawFrameSwapchain() {
    RenderingResources& rr = m_rendering_resources;
    uint32_t image_index = 0;
    {
        if (!checkVkResult(m_device->handle().AcquireNextImageKHR(*m_device->swapchain().handle(),
                                                                  vk_wait_time,
                                                                  *rr.sem_swap_wait_image,
                                                                  {},
                                                                  &image_index),
                           "acquire swapchain image"))
            return;
    }
    const auto& slot = m_device->swapchain().slot(image_index);
    m_finpass->setPresent(slot.image, m_device->swapchain().format());

    for (auto* p : m_passes) {
        if (p->prepared()) {
            // Dynamic passes copy current CPU-side vertex/index bytes into staging before the
            // upload command is recorded. This keeps reused-source particle systems from binding a
            // freshly grown suballocation whose GPU contents have not been uploaded yet.
            p->updateBeforeUpload();
        }
    }

    if (!beginFrameCommands()) return;
    // A topology change prepares all new passes before this command is recorded. Their static
    // vertex/index subranges still need uploading before any draw in the new graph consumes them;
    // record those writes here rather than submitting a separate compile-time upload and WaitIdle.
    m_vertex_buf->recordUpload(rr.command);
    m_dyn_buf->recordUpload(rr.command);
    rr.immutable_meshes.recordUploads(rr.command);
    m_device->tex_cache().RecordUploads(rr.command);
    m_device->video_tex_cache().RecordUploads(rr.command);
    m_device->tex_cache().RecordUpscales(rr.command, 0, 0);
    for (auto* p : recordingPasses()) {
        if (p->prepared()) {
            p->execute(*m_device, rr);
        }
    }
    if (!checkVkResult(rr.command.End(), "end swapchain frame command buffer"))
        return;

    VkPipelineStageFlags wait_dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo         sub_info {
                .sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .pNext                = nullptr,
                .waitSemaphoreCount   = 1,
                .pWaitSemaphores      = rr.sem_swap_wait_image.address(),
                .pWaitDstStageMask    = &wait_dst_stage,
                .commandBufferCount   = 1,
                .pCommandBuffers      = rr.command.address(),
                .signalSemaphoreCount = 1,
                .pSignalSemaphores    = slot.ready.address(),
    };

    if (!checkVkResult(m_device->graphics_queue().handle.Submit(sub_info, *rr.fence_frame),
                       "submit swapchain frame"))
        return;
    if (RenderCommandTraceActive(rr)) {
        EndRenderCommandTrace(rr, m_device->out_extent().width, m_device->out_extent().height,
                              m_device->tex_cache().GetTrackedImageCount());
    }
    finishSubmission();
    VkPresentInfoKHR present_info {
        .sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .pNext              = nullptr,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores    = slot.ready.address(),
        .swapchainCount     = 1,
        .pSwapchains        = m_device->swapchain().handle().address(),
        .pImageIndices      = &image_index,
    };
    if (!checkVkResult(m_device->present_queue().handle.Present(present_info),
                       "present swapchain frame"))
        return;

    if (!checkVkResult(rr.fence_frame.Wait(vk_wait_time), "wait swapchain frame fence"))
        return;
    m_device->tex_cache().RetireCompletedUploads();
    rr.immutable_meshes.retireStaging();
    rr.immutable_meshes.retireUnused();
    if (rr.scene != nullptr) ReleaseUploadedFileMeshCpu(*rr.scene);
    if (!checkVkResult(rr.fence_frame.Reset(), "reset swapchain frame fence"))
        return;
}

/*
 * Deferred completion point of the previous offscreen submit. Runs at the
 * start of the next frame and before any operation that destroys or rewrites
 * GPU resources the in-flight submission may still reference.
 * Staging and unowned mesh retirement live here because both can free buffers
 * the deferred submission reads. Live payload owners retain their mesh storage,
 * including while hidden or between compiled draw passes.
 */
bool VulkanRender::Impl::drainOffscreenFrame() {
    if (!m_offscreen_fence_pending) return true;
    RenderingResources& rr = m_rendering_resources;
    m_offscreen_fence_pending = false;
    if (!checkVkResult(rr.fence_frame.Wait(vk_wait_time), "wait deferred offscreen fence"))
        return false;
    m_device->tex_cache().RetireCompletedUploads();
    rr.immutable_meshes.retireStaging();
    rr.immutable_meshes.retireUnused();
    if (!checkVkResult(rr.fence_frame.Reset(), "reset deferred offscreen fence"))
        return false;
    return true;
}

void VulkanRender::Impl::drawFrameOffscreen(Scene& scene) {
    RenderingResources& rr = m_rendering_resources;
    if (!m_ex_swapchain) {
        return;
    }
    m_gpu_profiler.collect(*m_device);

    auto render_lock = m_ex_swapchain->acquireRenderLock();
    auto* inprogress_handle = m_ex_swapchain->getInprogress();
    if (!inprogress_handle) {
        return;
    }

    const uint32_t slot_id = static_cast<uint32_t>(inprogress_handle->id());
    const bool trace_frame = wallpaper::diagnostics::Enabled && m_trace_next_offscreen_frame;
    if (trace_frame) {
        LOG_INFO("OffscreenFirstFrameTrace: stage=frame-begin slot=%u passes=%zu",
                 slot_id,
                 m_passes.size());
    }
    if (m_offscreen_frame_release_cb) {
        /*
         * Vivid reuses the exported offscreen image ring directly as the display
         * transport. Mirror waywallen's BridgeProducerCore::acquireSlot(): wait
         * for the consumer release timeline immediately before recording GPU
         * writes into the selected slot. A timeout skips this render tick without
         * calling renderFrame(), so the ready slot remains the last fully
         * published image and no still-owned DMA-BUF is overwritten.
         */
        if (!m_offscreen_frame_release_cb(slot_id)) {
            return;
        }
    }

    const auto& image = m_ex_swapchain->GetInprogressImage();

    rr.msaa_compose_dirty = false;
    rr.scene = &scene;
    m_finpass->setPresent(image, image.format);
    // Diagnostic partial frames use the exact intermediate output chosen by
    // the caller and must retain the ordinary transfer presentation path.
    if (m_finpass->prepared() && !wallpaper::diagnostics::Options().present_after) {
        rr.composition.select(*m_device, scene, m_finpass->result(), m_passes,
                              m_ex_swapchain->renderSlots(), slot_id);
    }

    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=pass-update-begin");
    for (auto* p : m_passes) {
        if (p->prepared()) {
            // Offscreen rendering exports the result to GTK, making stale particle bytes visible as
            // source-switch flicker. Pre-updating dynamic mesh data aligns the following m_dyn_buf
            // upload with the frame that will be exported.
            p->updateBeforeUpload();
        }
    }
    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=pass-update-complete");

    if (!beginFrameCommands()) return;
    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=command-begin-complete");
    m_gpu_profiler.beginFrame(*m_device, rr.command);

    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=uploads-begin");
    m_vertex_buf->recordUpload(rr.command);
    m_dyn_buf->recordUpload(rr.command);
    rr.immutable_meshes.recordUploads(rr.command);
    m_device->tex_cache().RecordUploads(rr.command);
    m_device->video_tex_cache().RecordUploads(rr.command);
    inprogress_handle->upscale =
        m_device->tex_cache().RecordUpscales(rr.command, scene.videoUpscale, scene.imageUpscale);
    inprogress_handle->upscale.reduced_image_resolution =
        scene.imageUpscale && scene.textureResolution.drop_mip0;
    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=uploads-complete");

    m_gpu_profiler.afterUploads(rr.command);

    const char* trace_present_after = wallpaper::diagnostics::Options().present_after;
    const auto& passes = recordingPasses();
    for (std::size_t pass_index = 0; pass_index < passes.size(); pass_index++) {
        auto* p = passes[pass_index];
        if (! p->prepared()) continue;
        std::string pass_name;
        if (trace_frame || trace_present_after != nullptr) {
            pass_name = p->profileName();
        }
        if (trace_frame) {
            LOG_INFO("OffscreenFirstFrameTrace: stage=pass-begin index=%zu name='%s'",
                     pass_index,
                     pass_name.c_str());
        }
        p->execute(*m_device, rr);
        if (trace_frame) {
            LOG_INFO("OffscreenFirstFrameTrace: stage=pass-complete index=%zu name='%s'",
                     pass_index,
                     pass_name.c_str());
        }
        m_gpu_profiler.afterPass(rr.command, *p);
        if (trace_present_after != nullptr && pass_name == trace_present_after) {
            // This opt-in inspection stops the offscreen frame at one exact pass identity and
            // presents that pass's physical output before a subsequent draw can overwrite it.
            // All dependencies up to this point execute in their ordinary order. No Workshop
            // properties, visibility gates or material values are changed, and the normal path
            // has no additional image allocation or copy. A diagnostic capture is intentionally
            // an intermediate result, so it cannot stand in for full-frame regression acceptance.
            auto* shader_pass = dynamic_cast<CustomShaderPass*>(p);
            if (shader_pass == nullptr) {
                LOG_ERROR("SceneTracePresent: pass has no custom-shader output name='%s'",
                          pass_name.c_str());
                continue;
            }
            const auto& output = shader_pass->outputImage();
            if (output.samples != 1) {
                LOG_ERROR("SceneTracePresent: output is multisampled name='%s' samples=%u",
                          pass_name.c_str(), output.samples);
                continue;
            }
            m_finpass->executeImage(*m_device, rr, output);
            if (trace_frame) {
                LOG_INFO("SceneTracePresent: name='%s' extent=%ux%u",
                         pass_name.c_str(), output.extent.width, output.extent.height);
            }
            break;
        }
    }

    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=command-end-begin");
    if (!checkVkResult(rr.command.End(), "end offscreen frame command buffer"))
        return;
    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=command-end-complete");

    const bool pipelined = m_offscreen_acquire_export_ok &&
                           slot_id < rr.sem_offscreen_acquire.size() &&
                           rr.sem_offscreen_acquire[slot_id];
    VkSubmitInfo sub_info {
        .sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext              = nullptr,
        .commandBufferCount = 1,
        .pCommandBuffers    = rr.command.address(),
    };
    if (pipelined) {
        sub_info.signalSemaphoreCount = 1;
        sub_info.pSignalSemaphores    = rr.sem_offscreen_acquire[slot_id].address();
    }
    if (trace_frame) {
        LOG_INFO("OffscreenFirstFrameTrace: stage=submit-begin pipelined=%s",
                 pipelined ? "true" : "false");
    }
    if (!checkVkResult(m_device->graphics_queue().handle.Submit(sub_info, *rr.fence_frame),
                       "submit offscreen frame"))
        return;
    if (RenderCommandTraceActive(rr)) {
        EndRenderCommandTrace(rr, m_device->out_extent().width, m_device->out_extent().height,
                              m_device->tex_cache().GetTrackedImageCount());
    }
    finishSubmission();
    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=submit-complete");
    m_gpu_profiler.submitted();

    /*
     * The immutable-mesh CPU payloads were memcpy'd into staging buffers at
     * create() time, so dropping them only needs the recording above to have
     * happened, not the fence.
     */
    ReleaseUploadedFileMeshCpu(scene);

    if (pipelined) {
        /*
         * Publish immediately: the exported SYNC_FD is the frame's explicit
         * acquire fence, so the consumer waits for the GPU on its side while
         * this thread already returns to the frame timer. SYNC_FD export has
         * copy transference with wait semantics, leaving the binary semaphore
         * unsignaled and reusable on this slot's next ring rotation. The
         * fence wait moves to drainOffscreenFrame() at the start of the next
         * frame (or before any structural GPU change).
         */
        int acquire_fd = -1;
        const VkResult export_result =
            rr.sem_offscreen_acquire[slot_id].GetSemaphoreFdKHR(
                VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT, &acquire_fd);
        if (export_result == VK_SUCCESS && acquire_fd >= 0) {
            m_ex_swapchain->storeAcquireFd(slot_id, acquire_fd);
            m_offscreen_fence_pending = true;
            if (trace_frame) {
                LOG_INFO("OffscreenFirstFrameTrace: stage=acquire-fd-export-complete fd=%d",
                         acquire_fd);
            }
        } else {
            checkVkResult(export_result, "export offscreen acquire SYNC_FD");
            LOG_INFO("offscreen acquire SYNC_FD export failed; "
                     "reverting to synchronous frame fence waits");
            m_offscreen_acquire_export_ok = false;
        }
    }

    if (!m_offscreen_fence_pending) {
        if (!checkVkResult(rr.fence_frame.Wait(vk_wait_time), "wait offscreen frame fence"))
            return;
        if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=fence-wait-complete");
        m_device->tex_cache().RetireCompletedUploads();
        rr.immutable_meshes.retireStaging();
        rr.immutable_meshes.retireUnused();
        if (!checkVkResult(rr.fence_frame.Reset(), "reset offscreen frame fence"))
            return;
    }
    m_ex_swapchain->renderFrame();
    if (trace_frame) LOG_INFO("OffscreenFirstFrameTrace: stage=slot-publish-complete");
    if (m_offscreen_frame_ready_cb) {
        // The slot just became eatFrame()-visible; wake the IPC relay so it
        // publishes now instead of on its next fixed-rate poll tick.
        m_offscreen_frame_ready_cb(slot_id);
    }
    if (trace_frame) {
        LOG_INFO("OffscreenFirstFrameTrace: stage=frame-ready-callback-complete");
        m_trace_next_offscreen_frame = false;
    }
}

void VulkanRender::Impl::setRenderTargetSize(Scene& scene) {
    SyncSceneMsaa(scene, *m_device);
    auto& ext = m_device->out_extent();
    for (auto& item : scene.renderTargets) {
        auto& rt = item.second;
        if (rt.bind.enable && rt.bind.screen) {
            const i32 new_w = (i32)(rt.bind.scale * ext.width);
            const i32 new_h = (i32)(rt.bind.scale * ext.height);
            if (rt.width != new_w || rt.height != new_h) {
                LOG_INFO("SceneScreenBoundTarget: name='%s' previous=[%d %d] screen=[%d %d] "
                         "scale=%.3f extent=%ux%u",
                         item.first.c_str(),
                         rt.width,
                         rt.height,
                         new_w,
                         new_h,
                         rt.bind.scale,
                         ext.width,
                         ext.height);
            }
            rt.width  = new_w;
            rt.height = new_h;
            // Screen-sized render targets expose the full framebuffer as both their physical and
            // logical extent. Only text-owned runtime targets intentionally diverge these values.
            rt.mapWidth = rt.width;
            rt.mapHeight = rt.height;
            rt.reference_extent = { rt.width, rt.height };
        }
    }
    for (auto& item : scene.renderTargets) {
        auto& rt = item.second;
        if (rt.bind.screen || ! rt.bind.enable) continue;
        auto bind_rt = scene.renderTargets.find(rt.bind.name);
        if (rt.bind.name.empty() || bind_rt == scene.renderTargets.end()) {
            LOG_ERROR("unknonw render target bind: %s", rt.bind.name.c_str());
            continue;
        }
        rt.width  = (i32)(rt.bind.scale * bind_rt->second.width);
        rt.height = (i32)(rt.bind.scale * bind_rt->second.height);
        // Bound render targets inherit the sampled content rectangle from their source target so
        // shader uniforms continue to describe the authored image area rather than the raw backing
        // allocation. This keeps generic effect chains consistent whenever the source target uses
        // a logical content rectangle that differs from its physical allocation.
        rt.mapWidth = (i32)(rt.bind.scale * bind_rt->second.ContentWidth());
        rt.mapHeight = (i32)(rt.bind.scale * bind_rt->second.ContentHeight());
        rt.reference_extent = { rt.width, rt.height };
    }
    for (auto& item : scene.renderTargets) {
        auto& rt = item.second;
        // Allocation requires positive axes. Effect sizing supplies its own minimum; an area
        // threshold incorrectly rejects legal 2x2 targets and can overflow for large extents.
        if (! item.first.empty() && (rt.width <= 0 || rt.height <= 0)) {
            LOG_ERROR("wrong size for render target: %s", item.first.c_str());
        } else if (rt.has_mipmap) {
            rt.mipmap_level =
                std::max(3u,
                         static_cast<uint>(std::floor(std::log2(std::min(rt.width, rt.height))))) -
                2u;
        }
    }
    scene.shaderValueUpdater->SetScreenSize((i32)ext.width, (i32)ext.height);
}

void VulkanRender::Impl::UpdateCameraFillMode(wallpaper::Scene&   scene,
                                              wallpaper::FillMode fillmode) {
    using namespace wallpaper;
    auto width  = m_device->out_extent().width;
    auto height = m_device->out_extent().height;

    if (width == 0 || height == 0) return;
    scene.physicalOutputExtent = { width, height };
    scene.ApplyTextureResolutionForCurrentOutput();
    double sw = scene.ortho[0], sh = scene.ortho[1];
    double fboAspect = width / (double)height, sAspect = sw / sh;
    auto&  gCam    = *scene.cameras.at("global");
    auto&  gPerCam = *scene.cameras.at("global_perspective");

    // Fill mode rebuilds the shared orthographic camera after frame selection, including on
    // resize. Reuse the scene's general-times-selected zoom rather than selecting another raw
    // factor here; otherwise framing overwrites the path/layer projection prepared this frame.
    const double active_global_zoom = scene.ResolveOrthographicCameraZoom();

    // Perspective camera layers can animate FOV directly. Keep that authored value when the active
    // layer explicitly targets the shared perspective camera. Otherwise use the scene's authored
    // particle-camera FOV. Derive an angle from the 1000-unit eye distance only when that override
    // is missing or non-finite.
    bool  use_active_global_perspective_fov = false;
    float active_global_perspective_fov = 50.0f;
    if (scene.activeCameraLayerId != 0) {
        if (const auto* active_layer_state =
                scene.FindCameraLayerState(scene.activeCameraLayerId)) {
            const auto& active_layer = *active_layer_state;
            if (active_layer.camera_name == "global_perspective" &&
                       std::isfinite(active_layer.fov) && active_layer.fov > 0.0001f) {
                use_active_global_perspective_fov = true;
                active_global_perspective_fov = active_layer.fov;
            }
        }
    }

    double framed_width = sw;
    double framed_height = sh;
    double perspective_aspect = sAspect;

    switch (fillmode) {
    case FillMode::STRETCH:
        framed_width = sw;
        framed_height = sh;
        perspective_aspect = sAspect;
        break;
    case FillMode::ASPECTFIT:
        if (fboAspect < sAspect) {
            // Preserve the full scene width and add vertical space when the output is taller.
            framed_width = sw;
            framed_height = sw / fboAspect;
        } else {
            framed_width = sh * fboAspect;
            framed_height = sh;
        }
        perspective_aspect = fboAspect;
        break;
    case FillMode::ASPECTCROP:
    default:
        if (fboAspect > sAspect) {
            // Preserve the full scene width and crop vertically when the output is wider.
            framed_width = sw;
            framed_height = sw / fboAspect;
        } else {
            framed_width = sh * fboAspect;
            framed_height = sh;
        }
        perspective_aspect = fboAspect;
        break;
    }

    gCam.SetCanvasFrame(framed_width, framed_height, active_global_zoom);
    gPerCam.SetAspect(perspective_aspect);
    gPerCam.SetNearClip(scene.generalProjection.nearClip);
    gPerCam.SetFarClip(scene.generalProjection.farClip);
    gPerCam.SetFov(use_active_global_perspective_fov
                       ? active_global_perspective_fov
                       : algorism::ResolvePerspectiveFov(
                             scene.generalProjection.perspectiveOverrideFov, gCam.Height()));
    gCam.Update();
    gPerCam.Update();
    scene.UpdateLinkedCamera("global");

    if (!scene.modelPerspectiveCameraName.empty()) {
        auto model_camera_it = scene.cameras.find(scene.modelPerspectiveCameraName);
        if (model_camera_it != scene.cameras.end() && model_camera_it->second) {
            // 3D model chunks render through a camera that is intentionally isolated from the
            // legacy `global_perspective` camera, but its projection still has to follow the same
            // fill-mode-adjusted framebuffer aspect. Without this, a 16:9-authored model scene keeps
            // its native projection while Vulkan draws into a 16:10 or other non-native viewport,
            // which changes the apparent object proportions even though the model transform itself
            // is uniform. Only the aspect is synchronized here: UpdateActiveCameraLayer owns
            // the frame's general/layer FOV selection and general clip planes, while camera
            // paths and selected layers own the eye/center/up basis.
            model_camera_it->second->SetAspect(perspective_aspect);
            model_camera_it->second->Update();
            scene.UpdateLinkedCamera(scene.modelPerspectiveCameraName);
        } else {
            // A named model camera should exist whenever model nodes were materialized. Log this
            // explicitly instead of silently falling back to another camera, because choosing a
            // substitute would hide the real render-graph/parser state mismatch and make 3D aspect
            // regressions harder to diagnose from run.log.
            LOG_ERROR("Scene3DModelCameraAspect: missing model camera '%s' while applying "
                      "fill-mode perspective aspect %.6f",
                      scene.modelPerspectiveCameraName.c_str(),
                      perspective_aspect);
        }
    }

    if (wallpaper::diagnostics::Options().trace_scene_projection) {
        // Inspect the actual post-framing matrix, not just a successful script setter.
        // This opt-in frame trace distinguishes raw scene storage, selected layer FOV,
        // effective clip planes and the independent orthographic perspective override.
        const auto& camera = *scene.activeCamera;
        const auto matrix = camera.GetProjectionMatrix();
        const auto& raw = scene.generalProjection;
        LOG_INFO("SceneProjectionFrame: time=%.6f orthographic=%s layer=%d "
                 "owner=%s raw-fov=%.6f raw-override=%.6f raw-near=%.6f raw-far=%.6f "
                 "perspective=%s fov=%.6f near=%.6f far=%.6f aspect=%.6f "
                 "p00=%.9f p11=%.9f p22=%.9f p23=%.9f auxiliary-fov=%.6f "
                 "general-zoom=%.9f framed-zoom=%.9f path-zoom=%.9f",
                 scene.elapsingTime,
                 scene.cameraOrthographic ? "true" : "false",
                 scene.activeCameraLayerId,
                 scene.cameraOrthographic ? "orthographic"
                     : (scene.activeCameraLayerId != 0 ? "camera-layer" : "general"),
                 raw.fov, raw.perspectiveOverrideFov, raw.nearClip, raw.farClip,
                 camera.IsPerspective() ? "true" : "false",
                 camera.Fov(), camera.NearClip(), camera.FarClip(), camera.Aspect(),
                 matrix(0, 0), matrix(1, 1), matrix(2, 2), matrix(2, 3), gPerCam.Fov(),
                 scene.defaultGlobalCameraZoom, active_global_zoom, scene.cameraPathZoom);

        // A correct layer id/FOV alone does not establish pose restoration. Record
        // the selected eye, direction, up and actual post-framing view together so
        // a release can be distinguished from retaining the previous layer's view.
        // GetUp reports the selected input direction; the matrix also exposes the
        // orthogonalized look-at basis actually consumed by rendering.
        const auto eye = camera.GetPosition();
        const auto direction = camera.GetDirection();
        const auto up = camera.GetUp();
        const auto view = camera.GetViewMatrix();
        LOG_INFO("SceneCameraPoseFrame: time=%.6f orthographic=%s layer=%d source=%s "
                 "eye=[%.6f,%.6f,%.6f] direction=[%.9f,%.9f,%.9f] "
                 "up=[%.9f,%.9f,%.9f] "
                 "view=[%.9f,%.9f,%.9f,%.9f;%.9f,%.9f,%.9f,%.9f;"
                 "%.9f,%.9f,%.9f,%.9f]",
                 scene.elapsingTime,
                 scene.cameraOrthographic ? "true" : "false",
                 scene.activeCameraLayerId,
                 scene.cameraOrthographic ? "orthographic"
                     : (scene.activeCameraLayerId != 0 ? "camera-layer"
                         : (scene.modelCameraPathEnabled ? "camera-path" : "authored")),
                 eye.x(), eye.y(), eye.z(), direction.x(), direction.y(), direction.z(),
                 up.x(), up.y(), up.z(),
                 view(0, 0), view(0, 1), view(0, 2), view(0, 3),
                 view(1, 0), view(1, 1), view(1, 2), view(1, 3),
                 view(2, 0), view(2, 1), view(2, 2), view(2, 3));
    }

    // Text layers with Wallpaper Engine's screen-anchor property are authored against the project
    // canvas edge, but the active orthographic camera edge moves when aspect crop/fit changes the
    // visible frame. Re-apply those anchor transforms after camera framing so HUD-style text
    // remains inside the actual output instead of the uncropped project bounds.
    ApplyTextLayerScreenAnchorTransforms(scene);
    // Text bridge images are final-screen-density resources, not glyph-atlas-density resources.
    // Recompute them only after fill mode and screen anchors have produced the frame's authoritative
    // camera and world transforms.
    UpdateAllTextLayerBridgeBackings(scene);
}

void VulkanRender::Impl::finishSubmission() {
    m_initial_passes.clear();
    for (const auto& callback : m_frame_submitted_callbacks) callback();
}

void VulkanRender::Impl::forgetCompiledPasses() {
    m_initial_passes.clear();
    m_passes.clear();
    m_compiled_pass_refs.clear();
    m_frame_submitted_callbacks.clear();
}

void VulkanRender::Impl::clearLastRenderGraph(bool clear_scene_caches) {
    m_frame_submitted_callbacks.clear();
    if (m_device_faulted) {
        // After device loss, pass destruction can call vkDestroyPipeline and friends on a driver
        // context that already timed out.  Leave the bounded stale graph abandoned with the renderer
        // instead of turning a recoverable backend replacement into a process crash.
        return;
    }
    // Pass destruction below must not race the deferred offscreen submission.
    if (!drainOffscreenFrame()) return;
    m_rendering_resources.composition.reset();

    /*
     * The next submitted frame is the first point where a newly compiled
     * graph records every pass together. Keep a bounded stage trace enabled
     * until that frame is published so a process-level crash identifies the
     * exact CPU recording boundary without logging every steady-state frame.
     */
    m_trace_next_offscreen_frame = true;

    // A topology rebuild invalidates the compiled pass list and the backing mesh buffers that were
    // uploaded for the previous graph. Reallocating those buffers keeps the full rebuild path
    // conservative and mirrors the historical behavior used when nodes were added or removed.
    for (auto& p : m_passes) {
        p->destory(*m_device, m_rendering_resources);
    }
    forgetCompiledPasses();
    if (clear_scene_caches) {
        // Scene switches and renderer shutdown own a full cache teardown. Structural graph rebuilds
        // keep scene-level caches alive; dynamic layer destruction releases only keys that no
        // surviving object references.
        m_device->tex_cache().Clear();
        m_device->video_tex_cache().Clear();
        if (m_rendering_resources.pipeline_cache) {
            m_rendering_resources.pipeline_cache->clear();
        }
    }
    // Shared model depth images are tied to the compiled graph's output targets. Dropping them on
    // full graph rebuilds keeps 3D model depth opt-in and avoids stale depth attachments surviving
    // after scene topology or render-target ownership changes.
    m_rendering_resources.model_depth_images.clear();
    m_rendering_resources.masked_draw_attachments.clear();
    if (clear_scene_caches) {
        // Scene switches drop GPU file meshes. Ordinary topology rebuilds keep them: the host
        // vertex bytes are released after the first upload, and the exact-size VB/IB pairs are
        // the scene-lifetime objects.
        m_rendering_resources.immutable_meshes.clear();
    }

    m_vertex_buf->destroy();
    m_dyn_buf->destroy();

    m_vertex_buf->allocate();
    m_dyn_buf->allocate();
}

void VulkanRender::Impl::releasePendingSceneResources(Scene& scene) {
    if (m_device_faulted || !m_device) return;
    if (scene.pendingStaticTextureReleaseKeys.empty() &&
        scene.pendingVideoTextureReleaseKeys.empty() &&
        scene.pendingRenderTargetRetirementKeys.empty() &&
        scene.pendingRenderTargetReleaseKeys.empty()) {
        return;
    }

    const auto before_texture_bytes = m_device->tex_cache().GetTrackedBytes();
    const auto before_texture_count = m_device->tex_cache().GetTrackedImageCount();
    const auto before_video_bytes   = m_device->video_tex_cache().GetTrackedBytes();
    const auto before_video_count   = m_device->video_tex_cache().GetTrackedEntryCount();

    std::size_t released_static = 0;
    std::size_t released_render_targets = 0;
    std::size_t released_videos = 0;
    std::size_t retained_static = 0;
    std::size_t retained_videos = 0;
    std::size_t retired_destinations = 0;
    std::size_t retained_destinations = 0;

    // Property changes and layer callbacks can acquire an imported key after it was queued.
    // Prior submissions are complete and the graph now describes the new scene, so decide
    // reachability here using all retained materials, including hidden and inactive sources.
    // Keeping this check at destruction also covers script deletion and model replacement.
    const auto retained = CollectRetainedResidencyResources(scene);

    // Destination references can change more than once while script callbacks and parent setup
    // drain. Decide retirement against the final scene, before preparing its new GPU consumers.
    // GPU-only release requests remain separate: disabling a stage keeps its CPU descriptors
    // available for reactivation even though that stage's current GPU allocation is released.
    for (const auto& key : scene.pendingRenderTargetRetirementKeys) {
        if (retained.render_targets.contains(key)) {
            retained_destinations++;
            continue;
        }
        scene.renderTargets.erase(key);
        scene.pendingRenderTargetReleaseKeys.insert(key);
        retired_destinations++;
    }
    for (const auto& key : scene.pendingStaticTextureReleaseKeys) {
        if (retained.static_textures.contains(key)) {
            retained_static++;
            continue;
        }
        if (m_device->tex_cache().ReleaseTexture(key)) released_static++;
        scene.DropParsedImageCache(key);
    }
    for (const auto& key : scene.pendingRenderTargetReleaseKeys) {
        if (m_device->tex_cache().ReleaseRenderTarget(key)) released_render_targets++;
    }
    for (const auto& key : scene.pendingVideoTextureReleaseKeys) {
        if (retained.video_textures.contains(key)) {
            retained_videos++;
            continue;
        }
        if (m_device->video_tex_cache().Release(key)) released_videos++;
    }

    LOG_INFO("SceneResidencyRelease: static=%zu/%zu render-target=%zu/%zu video=%zu/%zu "
             "texture-bytes-before=%zu texture-bytes-after=%zu texture-images-before=%zu "
             "texture-images-after=%zu video-bytes-before=%zu video-bytes-after=%zu "
             "video-entries-before=%zu video-entries-after=%zu retained-static=%zu retained-video=%zu",
             released_static,
             scene.pendingStaticTextureReleaseKeys.size(),
             released_render_targets,
             scene.pendingRenderTargetReleaseKeys.size(),
             released_videos,
             scene.pendingVideoTextureReleaseKeys.size(),
             before_texture_bytes,
             m_device->tex_cache().GetTrackedBytes(),
             before_texture_count,
             m_device->tex_cache().GetTrackedImageCount(),
             before_video_bytes,
             m_device->video_tex_cache().GetTrackedBytes(),
             before_video_count,
             m_device->video_tex_cache().GetTrackedEntryCount(),
             retained_static,
             retained_videos);
    if (!scene.pendingRenderTargetRetirementKeys.empty()) {
        LOG_INFO("SceneDestinationRetirement: retired=%zu retained=%zu candidates=%zu",
                 retired_destinations, retained_destinations,
                 scene.pendingRenderTargetRetirementKeys.size());
    }

    scene.pendingStaticTextureReleaseKeys.clear();
    scene.pendingVideoTextureReleaseKeys.clear();
    scene.pendingRenderTargetRetirementKeys.clear();
    scene.pendingRenderTargetReleaseKeys.clear();
}

void VulkanRender::Impl::dropCompiledPassFramebuffers() {
    for (auto& pass_ref : m_compiled_pass_refs) {
        if (auto* pass = dynamic_cast<VulkanPass*>(pass_ref.get())) {
            pass->dropOutputFramebuffers();
        }
    }
    for (auto* pass : m_passes) {
        if (pass != nullptr) pass->dropOutputFramebuffers();
    }
}

void VulkanRender::Impl::prepareInitialPasses(const Scene& scene, const rg::RenderGraph& graph,
                                               std::span<const rg::NodeID> nodes) {
    // Keep preparation, residency and subsequent submissions in normal order.
    // A private layer image cannot alias another writer's transient storage.
    m_initial_passes.clear();
    if (scene.first_frame_ok) return;
    const auto initial = graph.initialOrder(nodes, [&](const rg::TexNode& target) {
        if (!IsImageLayerCompositeTex(target.key())) return false;
        const auto output = scene.renderTargets.find(target.key());
        if (output == scene.renderTargets.end() || output->second.allowReuse) return false;
        auto* pass = static_cast<VulkanPass*>(graph.getPass(target.writer()->ID()));
        const auto bindings = pass->layerBindings();
        return bindings && scene.IsLayerOffscreenDependencySource(bindings->layer_id) &&
               target.key() == GenImageLayerCompositeTex(bindings->layer_id);
    });
    if (initial.empty()) return;
    m_initial_passes.reserve(m_passes.size());
    for (const auto id : initial)
        m_initial_passes.push_back(static_cast<VulkanPass*>(graph.getPass(id)));
    m_initial_passes.push_back(m_finpass.get());
}

void VulkanRender::Impl::compileRenderGraph(Scene& scene, rg::RenderGraph& rg,
                                            bool refresh_resources_only) {
    if (m_device_faulted) return;
    if (! m_inited) return;
    // Framebuffer drops, stale-pass destruction and residency releases below
    // must not race the deferred offscreen submission.
    if (!drainOffscreenFrame()) return;
    m_rendering_resources.composition.reset();
    SyncSceneMsaa(scene, *m_device);
    const int msaa_samples = scene.MsaaSampleCount();
    if (msaa_samples != m_compiled_msaa_samples) {
        dropCompiledPassFramebuffers();
        m_rendering_resources.model_depth_images.clear();
        m_rendering_resources.masked_draw_attachments.clear();
        m_compiled_msaa_samples = msaa_samples;
    }
    m_pass_loaded = false;

    if (refresh_resources_only && !m_passes.empty()) {
        // A private text image can be replaced under the same name while its
        // passes remain compiled. Retire the previous generation after draining
        // the frame and before a writer or sampler queries the replacement.
        if (!scene.pendingRenderTargetRetirementKeys.empty()) releasePendingSceneResources(scene);
        setRenderTargetSize(scene);

        const bool refresh_all = !scene.HasTargetedResourceRefresh();
        for (auto* pass : m_passes) {
            if (!pass) continue;
            const bool refresh_pass = refresh_all ||
                pass->referencesAnyRenderTarget(scene.dirtyRenderTargetKeys) ||
                pass->referencesAnyTextLayer(scene.dirtyTextLayerIds);
            if (!refresh_pass &&
                !pass->referencesAnyImportedTexture(scene.dirtyImportedTextureResourceKeys))
                continue;

            // Imported-only updates leave transient output bindings and framebuffers alone.
            // A pass that cannot refresh its current pipeline requests preparation instead.
            if (pass->prepared()) {
                if (refresh_pass) pass->refreshResources(scene, *m_device, m_rendering_resources);
                else pass->refreshImportedTextureBindings(scene, *m_device);
            }
            if (!pass->prepared()) pass->prepare(scene, *m_device, m_rendering_resources);
        }
        m_device->tex_cache().RetireUnusedRenderTargets();
        // Mature renderers do not submit a separate upload command and idle the whole device while
        // rebuilding resource bindings. The next draw command records all dirty vertex, dynamic,
        // and texture uploads before executing passes, preserving ordering without a render-thread
        // queue drain.
        m_pass_loaded = true;
        return;
    }

    auto nodes             = rg.topologicalOrder();
    auto node_release_texs = rg.getLastReadTexs(nodes);
    m_frame_submitted_callbacks = rg.frameSubmittedCallbacks();

    m_passes.clear();
    m_passes.resize(nodes.size());

    std::unordered_map<std::string, ResidentPassGroup> reusable_passes;
    reusable_passes.reserve(m_compiled_pass_refs.size());
    for (const auto& old_pass_ref : m_compiled_pass_refs) {
        auto old_pass = std::dynamic_pointer_cast<VulkanPass>(old_pass_ref);
        if (!old_pass) continue;
        auto key = old_pass->residencyKey();
        if (!key.empty()) reusable_passes[std::move(key)].passes.push_back(std::move(old_pass));
    }

    std::vector<bool> reused(nodes.size(), false);
    std::vector<std::shared_ptr<rg::Pass>> next_compiled_pass_refs;
    next_compiled_pass_refs.reserve(nodes.size());
    std::size_t reused_count = 0;
    std::size_t new_count = 0;

    for (std::size_t index = 0; index < nodes.size(); ++index) {
        const auto node_id = nodes[index];
        auto       pass_ref = rg.getPassShared(node_id);
        assert(pass_ref != nullptr);
        auto*      vpass = dynamic_cast<VulkanPass*>(pass_ref.get());
        assert(vpass != nullptr);

        auto it = reusable_passes.find(vpass->residencyKey());
        if (it != reusable_passes.end()) {
            auto& group = it->second;
            if (group.next < group.passes.size()) {
                auto& candidate = group.passes[group.next++];
                if (candidate->canReuseForResidency(*vpass)) {
                    // Transfer the retained pass to the new graph, leaving only stale
                    // invocations in the group for retirement after matching finishes.
                    candidate->absorbResidencyGraphState(*vpass);
                    vpass = candidate.get();
                    pass_ref = std::move(candidate);
                    rg.replacePass(node_id, pass_ref);
                    reused[index] = true;
                    ++reused_count;
                }
            }
        }
        if (!reused[index]) ++new_count;

        // Release ownership is compiled from the current render graph topology, not from pass
        // construction. Clear stale metadata before assigning this graph's final-reader keys so
        // reused pass objects keep an exact lifecycle contract.
        vpass->clearReleaseTexs();
        for (auto& tex : node_release_texs[index]) {
            vpass->addReleaseTexs(spanone<const std::string_view> { tex->key() });
        }
        m_passes[index] = vpass;
        next_compiled_pass_refs.push_back(std::move(pass_ref));
    }

    std::unordered_set<VulkanPass*> destroyed_passes;
    for (const auto& [_, group] : reusable_passes) {
        for (const auto& stale_pass : group.passes) {
            if (stale_pass)
                DestroyPassOnce(stale_pass.get(), *m_device, m_rendering_resources, destroyed_passes);
        }
    }
    const auto retired_count = destroyed_passes.size();
    m_compiled_pass_refs = std::move(next_compiled_pass_refs);
    // Drop the temporary references to retired pass objects before checking allocation owners.
    // Reused passes are already retained by the new graph and keep their image references.
    reusable_passes.clear();
    releasePendingSceneResources(scene);

    LOG_INFO("RenderGraphResidencyDiff: reused=%zu new=%zu retired=%zu graph-passes=%zu",
             reused_count,
             new_count,
             retired_count,
             nodes.size());

    m_passes.push_back(m_finpass.get());
    prepareInitialPasses(scene, rg, nodes);

    setRenderTargetSize(scene);

    std::size_t reused_refreshed_count = 0;
    std::size_t refreshed_count = 0;
    std::size_t prepared_count = 0;
    std::size_t dependency_prepared_count = 0;
    std::size_t already_prepared_count = 0;
    std::size_t unprepared_count = 0;
    // CopyPass is a lightweight graph-residency pass, not a heavy shader pass: it registers
    // dynamic copy render targets such as `_rt_default_pingpong` in Scene::renderTargets and binds
    // their TextureCache images. Reused shader passes can legitimately sample those copy targets
    // during the same topology compile, so deferring CopyPass creation lets refreshed passes see a
    // missing input and black out the frame. Prepare copy dependencies before refreshing the
    // retained consumers; the ordinary preparation walk then completes every remaining pass.
    for (size_t pass_index = 0; pass_index < m_passes.size(); ++pass_index) {
        auto* p = m_passes[pass_index];
        if (p == nullptr || p->prepared()) continue;
        if (dynamic_cast<CopyPass*>(p) == nullptr) continue;
        p->prepare(scene, *m_device, m_rendering_resources);
        dependency_prepared_count++;
    }
    // Only the initial live graph determines which images will be bound.
    // The pipeline warmup graph also includes hidden layers. Looking ahead
    // there would load unused assets and could outlive their scene.
    struct ImageReadAhead {
        size_t pass;
        std::string key;
    };
    std::vector<ImageReadAhead> reads;
    const auto cores = std::thread::hardware_concurrency();
    const size_t limit = cores > 1 ? std::min(cores - 1, 3u) : 0;
    if (!scene.first_frame_ok && limit) {
        std::unordered_set<std::string> seen;
        for (size_t index = 0; index < m_passes.size(); ++index) {
            auto* pass = m_passes[index];
            if (!pass || pass->prepared()) continue;
            const auto bindings = pass->layerBindings();
            if (!bindings) continue;
            for (const auto& key : bindings->inputs) {
                const auto texture = scene.textures.find(key);
                if (texture == scene.textures.end() || !texture->second.canPrefetch ||
                    scene.renderTargets.contains(key) || IsSpecTex(key) ||
                    scene.dirtyImportedTextureKeys.contains(key) || !seen.insert(key).second ||
                    m_device->tex_cache().FindTex(key)) continue;
                reads.push_back({ index, key });
            }
        }
    }
    // Both in-flight work and completed images count against the limit
    // until the first consuming pass has uploaded or discarded them.
    size_t scheduled = 0;
    size_t consumed = 0;
    for (size_t pass_index = 0; pass_index < m_passes.size(); ++pass_index) {
        while (scheduled < reads.size() && scheduled < consumed + limit)
            scene.PrefetchImage(reads[scheduled++].key);
        auto* p = m_passes[pass_index];
        // The final presentation pass is renderer-owned, outside graph residency. A topology
        // change can coincide with output replacement, so refresh this retained pass alongside
        // reused graph passes. It must bind the current scene result image while preserving its
        // fullscreen pipeline and mesh, even when every graph-owned pass is newly constructed.
        if (p != nullptr && p->prepared() &&
            (p == m_finpass.get() || (pass_index < reused.size() && reused[pass_index]))) {
            p->refreshResources(scene, *m_device, m_rendering_resources);
            reused_refreshed_count++;
        }
        if (refresh_resources_only && p != nullptr && p->prepared()) {
            p->refreshResources(scene, *m_device, m_rendering_resources);
            refreshed_count++;
        }
        if (p != nullptr && !p->prepared()) {
            // A visibility change selects the source slot and the complete ordered effect
            // sequence for this draw. All newly routed passes must finish preparation before that
            // graph executes. Preparing only a budgeted prefix allowed resident downstream
            // effects to sample targets whose new cover writers had not run, producing a
            // one-frame default record and missing square cover on a valid media replacement.
            // Residency diffing above still preserves unchanged pipelines and GPU resources;
            // activation itself has one preparation boundary, independent of update origin.
            p->prepare(scene, *m_device, m_rendering_resources);
            prepared_count++;
        } else if (p != nullptr) {
            already_prepared_count++;
        }
        if (p != nullptr && !p->prepared()) unprepared_count++;
        while (consumed < reads.size() && reads[consumed].pass == pass_index) {
            if (consumed < scheduled) scene.DiscardPrefetch(reads[consumed].key);
            ++consumed;
        }
        // A single pass may have more inputs than the window can hold.
        // Excess inputs have already been read by the synchronous path.
        scheduled = std::max(scheduled, consumed);
    }

    m_device->tex_cache().RetireUnusedRenderTargets();

    LOG_INFO("RenderGraphCompileSummary: total=%zu reused-refreshed=%zu refreshed=%zu "
             "prepared=%zu dependency-prepared=%zu already-prepared=%zu unprepared=%zu mode=%s "
             "texture-bytes=%zu texture-images=%zu video-bytes=%zu video-entries=%zu",
             m_passes.size(),
             reused_refreshed_count,
             refreshed_count,
             prepared_count,
             dependency_prepared_count,
             already_prepared_count,
             unprepared_count,
             refresh_resources_only ? "resources" : "topology",
             m_device->tex_cache().GetTrackedBytes(),
             m_device->tex_cache().GetTrackedImageCount(),
             m_device->video_tex_cache().GetTrackedBytes(),
             m_device->video_tex_cache().GetTrackedEntryCount());

    // Upload work queued by prepare() is recorded at the start of the next frame command buffer.
    // Avoiding a compile-time queue submit + DeviceWaitIdle keeps structural dynamic-layer changes
    // from behaving like a scene load.
    m_pass_loaded = true;
};

void VulkanRender::Impl::warmupRenderGraphPipelines(Scene& scene, rg::RenderGraph& rg) {
    if (m_device_faulted) return;
    if (!m_inited || !m_device || !m_rendering_resources.pipeline_cache) return;
    // setRenderTargetSize() can reallocate screen-bound render targets.
    if (!drainOffscreenFrame()) return;
    m_rendering_resources.composition.reset();

    std::chrono::steady_clock::time_point started_at;
    if constexpr (wallpaper::diagnostics::Enabled) started_at = std::chrono::steady_clock::now();
    auto       nodes      = rg.topologicalOrder();

    setRenderTargetSize(scene);

    std::size_t pipeline_passes = 0;
    std::size_t warmed_passes   = 0;

    for (const auto node_id : nodes) {
        auto pass_ref = rg.getPassShared(node_id);
        auto vpass = std::dynamic_pointer_cast<VulkanPass>(pass_ref);
        if (!vpass) continue;
        pipeline_passes++;
        if (vpass->warmupPipeline(scene, *m_device, m_rendering_resources)) {
            warmed_passes++;
        }
    }

    if constexpr (wallpaper::diagnostics::Enabled) {
        const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - started_at).count();
        LOG_INFO("RenderGraphPipelineWarmup: graph-passes=%zu pipeline-passes=%zu warmed=%zu "
                 "cached-states=%zu duration=%.2fms",
                 nodes.size(),
                 pipeline_passes,
                 warmed_passes,
                 m_rendering_resources.pipeline_cache->size(),
                 static_cast<double>(elapsed_us) / 1000.0);
    }
}
