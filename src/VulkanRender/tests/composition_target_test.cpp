#include "CompositionTarget.hpp"
#include "Scene/Scene.h"
#include "SpecTexs.hpp"
#include "Vulkan/VulkanExSwapchain.hpp"

#include <array>
#include <cstdlib>
#include <iostream>

using namespace wallpaper;
using namespace wallpaper::vulkan;

int main() {
    Scene scene;
    ImageParameters result;
    result.extent = { 1280, 720, 1 };
    std::array<VulkanExHandle, 3> slots;
    for (auto& slot : slots) {
        slot.image.usage = CompositionImageUsage;
        slot.image.extent = result.extent;
    }
    const auto expect = [&](bool eligible, const char* condition) {
        if (CompositionTarget::compatible(scene, result, slots) != eligible) {
            std::cerr << "Unexpected composition eligibility for " << condition << '\n';
            std::exit(EXIT_FAILURE);
        }
    };
    expect(false, "missing result target");
    auto& target = scene.renderTargets[std::string(SpecTex_Default)];
    expect(true, "matching result and export ring");

    auto& last = slots.back().image;
    last.usage &= ~VK_IMAGE_USAGE_SAMPLED_BIT;
    expect(false, "one slot without sampling");
    last.usage = CompositionImageUsage;
    last.format = VK_FORMAT_B8G8R8A8_UNORM;
    expect(false, "format conversion");
    last.format = VK_FORMAT_R8G8B8A8_UNORM;
    last.extent.height /= 2;
    expect(false, "scaled output");
    last.extent = result.extent;
    target.allowReuse = true;
    expect(false, "aliased result");
    target.allowReuse = false;
    result.samples = 4;
    expect(false, "unresolved multisample result");
    result.samples = 1;
    result.mipmap_level = 2;
    expect(false, "mip chain");
    result.mipmap_level = 1;

    scene.clearEnabled = false;
    expect(false, "preserved contents");
    scene.clearEnabled = true;
    scene.scriptRegistrations.emplace_back().target_kind = WPSceneScriptTargetKind::Layer;
    expect(false, "script with access to global scene properties");
    scene.scriptRegistrations.clear();
    auto& binding = scene.bindingRegistrations.emplace_back();
    binding.target_kind = WPSceneScriptTargetKind::Scene;
    binding.property_name = "clearcolor";
    expect(true, "animated color with a guaranteed clear");
    binding.property_name = "clearenabled";
    expect(false, "mutable clear binding");
    scene.propertyAnimationRegistrations.swap(scene.bindingRegistrations);
    expect(false, "animated clear flag");
    scene.propertyAnimationRegistrations.clear();
    expect(true, "rebuilt graph with a guaranteed clear");
}
