#include "CustomShaderPass.hpp"
#include "RenderGraph/RenderGraph.hpp"
#include "Scene/Scene.h"
#include "TextPass.hpp"
#include "VulkanRender/SceneToRenderGraph.hpp"

#include <array>
#include <cstdlib>

using namespace wallpaper;

static bool ResizeEffectChain(int32_t reader_layer) {
    Scene scene;
    scene.pendingDestinationChanges[1] = { { "seed", "blur" }, { "wide", "filtered" } };
    rg::RenderGraph graph;
    rg::TexNode* seed;
    rg::TexNode* blur;
    using Type = rg::PassNode::Type;
    using Tex = rg::TexNode::TexType;
    const auto writer = graph.addPass<vulkan::TextPass>("text", Type::Text,
        [&](auto& builder, auto& desc) {
            seed = builder.createTexNode({ "seed", "seed", Tex::Temp }, true);
            builder.write(seed);
            desc.layer_id = 1;
            desc.output = seed->key();
        });
    const auto effect = graph.addPass<vulkan::CustomShaderPass>("effect", Type::CustomShader,
        [&](auto& builder, auto& desc) {
            builder.read(seed);
            blur = builder.createTexNode({ "blur", "blur", Tex::Temp }, true);
            builder.write(blur);
            desc.layer_id = 1;
            desc.textures = { "seed", "mask" };
            desc.output = blur->key();
        });
    const auto reader = graph.addPass<vulkan::CustomShaderPass>("publish", Type::CustomShader,
        [&](auto& builder, auto& desc) {
            builder.read(blur);
            desc.layer_id = reader_layer;
            desc.textures = { "blur" };
            desc.output = "screen";
        });
    auto* text = static_cast<vulkan::TextPass*>(graph.getPass(writer->ID()));
    auto* shader = static_cast<vulkan::CustomShaderPass*>(graph.getPass(effect->ID()));
    auto* publish = static_cast<vulkan::CustomShaderPass*>(graph.getPass(reader->ID()));
    shader->addReleaseTexs(std::array<std::string_view, 1> { "seed" });
    publish->addReleaseTexs(std::array<std::string_view, 1> { "blur" });

    // On a veto the graph will be rebuilt, but its resident passes can still
    // be matched for reuse. A partly applied rename would corrupt those keys.
    const bool moved = RetargetLayerDestinations(scene, graph);
    const auto source = moved ? "wide" : "seed";
    const auto result = moved ? "filtered" : "blur";
    return moved == (reader_layer == 1) && text->referencesRenderTarget(source) &&
           shader->referencesImportedTexture(source) && shader->referencesImportedTexture("mask") &&
           shader->referencesRenderTarget(result) && shader->releaseTexs().front() == source &&
           publish->referencesImportedTexture(result) && publish->releaseTexs().front() == result &&
           publish->referencesRenderTarget("screen");
}

int main() {
    return ResizeEffectChain(1) && ResizeEffectChain(2) ? EXIT_SUCCESS : EXIT_FAILURE;
}
