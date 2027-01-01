#pragma once

#include "Scene/Scene.h"
#include "SpecTexs.hpp"
#include "Vulkan/Device.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace wallpaper
{

inline void ConfigureSceneMsaa(Scene& scene) {
    const int         samples = scene.MsaaSampleCount();
    const std::string ms_name(SpecTex_DefaultMS);
    scene.msaa.built_quality = scene.EffectiveMsaaQuality();
    if (samples <= 1) {
        if (scene.renderTargets.erase(ms_name) > 0) {
            scene.pendingRenderTargetReleaseKeys.insert(ms_name);
        }
        return;
    }

    const auto def_it = scene.renderTargets.find(SpecTex_Default);
    if (def_it == scene.renderTargets.end()) return;
    const auto& def = def_it->second;
    scene.renderTargets[ms_name] = SceneRenderTarget {
        .width        = def.width,
        .height       = def.height,
        .mapWidth     = def.mapWidth,
        .mapHeight    = def.mapHeight,
        .sample_count = samples,
        .bind         = { .enable = true, .screen = true },
    };
}

namespace vulkan
{

inline VkSampleCountFlagBits MsaaSupportedSampleCount(const Device& device, int requested) {
    // Scene color and depth are both sampled attachments. A single-sample
    // depth image can be read directly when a hardware resolve is unavailable.
    if (requested <= 1 || !device.supportExt(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME))
        return VK_SAMPLE_COUNT_1_BIT;
    const auto& limits = device.limits();
    const VkSampleCountFlags bits = limits.framebufferColorSampleCounts &
                                    limits.framebufferDepthSampleCounts &
                                    limits.sampledImageColorSampleCounts &
                                    limits.sampledImageDepthSampleCounts;
    for (int n = requested; n > 1; n >>= 1) {
        const auto flag = static_cast<VkSampleCountFlagBits>(n);
        if ((bits & static_cast<VkSampleCountFlags>(flag)) ==
            static_cast<VkSampleCountFlags>(flag)) {
            return flag;
        }
    }
    return VK_SAMPLE_COUNT_1_BIT;
}

inline bool ComposeOutputUsesMsaa(const Scene& scene, std::string_view output) {
    return scene.MsaaSampleCount() > 1 && output == SpecTex_Default;
}

inline const std::string& ColorAttachmentName(const std::string& output,
                                              VkSampleCountFlagBits samples) {
    static const std::string multisampled(SpecTex_DefaultMS);
    return samples != VK_SAMPLE_COUNT_1_BIT && output == SpecTex_Default ? multisampled : output;
}

// Bloom/HDR combine sample `_rt_default` and replace it. Those posts stay 1x on
// the resolved color. Layer draws that sample the framebuffer still write the
// MS compose target; they read the resolved image, which is a different RT.
inline bool ShaderDrawSamplesResolvedDefault(const std::vector<std::string>& textures) {
    for (const auto& texture : textures) {
        if (texture == SpecTex_Default) return true;
    }
    return false;
}

inline bool ShaderDrawCanUseMsaa(const Scene& scene, std::string_view output,
                                 bool resolved_scene_color) {
    // The graph selects a destination role rather than identifying post-processes by node name.
    // Pipeline warmup, residency and actual framebuffer binding must all use this same choice;
    // resolved-color passes never borrow the multisampled scene's color/depth attachments.
    return ComposeOutputUsesMsaa(scene, output) && !resolved_scene_color;
}

struct RenderingResources;
struct ModelDepthResolve;

void NoteComposeMsaaDraw(RenderingResources& rr, VkSampleCountFlagBits samples);
bool ResolveComposeMsaaIfNeeded(Scene& scene, const Device& device, RenderingResources& rr);
bool CreateModelDepthResolve(const Device& device, const VmaImageParameters& source,
                             ModelDepthResolve& resolve);
// Model draws mark the shared multisampled depth dirty; the depth-sampling consumer calls this
// once to materialize the single-sample copy before reading it.
bool ResolveModelDepthIfNeeded(RenderingResources& rr, std::string_view output);

inline void SyncSceneMsaa(Scene& scene, const Device& device) {
    const int requested =
        Scene::MsaaSettings::RequestedSampleCount(scene.EffectiveMsaaQuality());
    scene.msaa.device_samples = static_cast<int>(MsaaSupportedSampleCount(device, requested));
    ConfigureSceneMsaa(scene);
}

} // namespace vulkan
} // namespace wallpaper
