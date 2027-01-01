#include "VulkanPass.hpp"

#include "Vulkan/Device.hpp"
#include "Vulkan/TextureCache.hpp"

using namespace wallpaper::vulkan;

bool VulkanPass::canReuseForResidency(const VulkanPass& next_pass) const {
    const auto key = residencyKey();
    return !key.empty() && key == next_pass.residencyKey();
}

void VulkanPass::LayerBindings::rename(const StringMap<std::string>& names) const {
    const auto rebind = [&](std::string& key) {
        if (auto it = names.find(key); it != names.end()) key = it->second;
    };
    rebind(output);
    std::ranges::for_each(inputs, rebind);
    std::ranges::for_each(releases, rebind);
}

void VulkanPass::releaseFinalReadTexs(const Device& device) const {
    for (const auto& tex : releaseTexs()) {
        // A pass-local release key means this pass is the render graph's final reader for that
        // logical render target. Centralizing the cache handoff here keeps each concrete pass
        // focused on recording its own GPU work while sharing the same lifetime boundary logic.
        device.tex_cache().MarkShareReady(tex);
    }
}
