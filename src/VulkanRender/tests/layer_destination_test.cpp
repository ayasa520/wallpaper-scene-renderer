#include "CustomShaderPass.hpp"
#include "RenderGraph/RenderGraph.hpp"
#include "Scene/Scene.h"
#include "Scene/SceneCamera.h"
#include "Scene/SceneMesh.h"
#include "Scene/SceneNode.h"
#include "TextPass.hpp"
#include "VulkanRender/SceneToRenderGraph.hpp"

#include <array>
#include <cstdlib>
#include <string>
#include <vector>

using namespace wallpaper;

static bool ResizeEffectChain(int32_t reader_layer) {
    Scene scene;
    scene.RetainLayerDestinationTargets(1, { "wide", "filtered" });
    scene.QueueDestinationChange(1, { "seed", "blur" });
    scene.RetainLayerDestinationTargets(2, { "seed", "blur" });
    scene.QueueDestinationChange(2, { "wide", "filtered" });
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
    // The second layer exchanges its two slots with the first. A former
    // owner that samples the other layer still prevents the exchange.
    rg::TexNode* wide;
    const auto second = graph.addPass<vulkan::TextPass>("second", Type::Text,
        [&](auto& builder, auto& desc) {
            wide = builder.createTexNode({ "wide", "wide", Tex::Temp }, true);
            builder.write(wide);
            desc.layer_id = 2;
            desc.output = wide->key();
        });
    auto* text = static_cast<vulkan::TextPass*>(graph.getPass(writer->ID()));
    auto* other = static_cast<vulkan::TextPass*>(graph.getPass(second->ID()));
    auto* shader = static_cast<vulkan::CustomShaderPass*>(graph.getPass(effect->ID()));
    auto* publish = static_cast<vulkan::CustomShaderPass*>(graph.getPass(reader->ID()));
    shader->addReleaseTexs(std::array<std::string_view, 1> { "seed" });
    publish->addReleaseTexs(std::array<std::string_view, 1> { "blur" });

    // On a veto the graph will be rebuilt, but its resident passes can still
    // be matched for reuse. A partly applied rename would corrupt those keys.
    const bool moved = RetargetLayerDestinations(scene, graph);
    const auto source = moved ? "wide" : "seed";
    const auto result = moved ? "filtered" : "blur";
    const auto peer = moved ? "seed" : "wide";
    return moved == (reader_layer == 1) && text->referencesRenderTarget(source) &&
           seed->key() == source && blur->key() == result && wide->key() == peer &&
           other->referencesRenderTarget(peer) &&
           shader->referencesImportedTexture(source) && shader->referencesImportedTexture("mask") &&
           shader->referencesRenderTarget(result) && shader->releaseTexs().front() == source &&
           publish->referencesImportedTexture(result) && publish->releaseTexs().front() == result &&
           publish->referencesRenderTarget("screen");
}

static bool EmptyParticleDraw() {
    Scene scene;
    auto& owner = scene.EnsureSceneObject(1);
    owner.SetKind(SceneObjectKind::Particle);
    vulkan::ShaderDrawData draw {};
    draw.scene = &scene;
    draw.layer_id = 1;
    draw.dyn_vertex = true;
    draw.shared_depth = true;
    draw.clear_depth = false;
    SceneMaterial material;
    material.blenmode = BlendMode::Additive;
    const auto skipped = [&] {
        return vulkan::BuildShaderDrawRenderState(material, draw).canSkipEmptyParticles(draw);
    };
    if (!skipped()) return false;
    draw.clear_before_draw = true;
    if (skipped()) return false;
    draw.clear_before_draw = false;
    draw.clear_depth = true;
    if (skipped()) return false;
    draw.clear_depth = false;
    draw.resolve_msaa = true;
    if (skipped()) return false;
    draw.resolve_msaa = false;
    draw.shared_depth = false;
    if (skipped()) return false;
    draw.shared_depth = true;
    owner.SetKind(SceneObjectKind::Model);
    return !skipped();
}

static bool ReuseShaderDraw() {
    using vulkan::ShaderDrawCore;
    SceneNode node;
    node.AddMesh(std::make_shared<SceneMesh>());
    node.Mesh()->AddMaterial(SceneMaterial {});
    auto& material = *node.Mesh()->Material();
    vulkan::ShaderDrawRequest request;
    request.draw = &node;
    request.output = "color";
    request.textures = { "original" };
    request.should_execute = [] { return false; };
    ShaderDrawCore resident(request);

    request.textures = { "resized" };
    request.should_execute = [] { return true; };
    ShaderDrawCore replacement(request);
    if (!resident.canReuseForResidency(replacement)) return false;
    resident.absorbResidencyGraphState(replacement);
    if (!resident.data().should_execute() || !resident.referencesImportedTexture("resized") ||
        resident.referencesImportedTexture("original")) return false;

    const auto compatible = [&] { return resident.canReuseForResidency(ShaderDrawCore(request)); };
    request.depth_write = true;
    if (compatible()) return false;
    request.depth_write = false;
    request.camera_override = "secondary";
    if (compatible()) return false;
    request.camera_override.clear();
    request.clear_before_draw = true;
    if (compatible()) return false;
    request.clear_before_draw = false;
    material.alphaWriting = SceneAlphaWriting::Disabled;
    if (compatible()) return false;

    // Changing the shared material must only invalidate state that this
    // particular invocation consumes.
    request.blend_override = BlendMode::Normal;
    request.alpha_write_policy = AlphaWritePolicy::Max;
    ShaderDrawCore overridden(request);
    material.alphaWriting = SceneAlphaWriting::Enabled;
    material.blenmode = BlendMode::Additive;
    if (!overridden.canReuseForResidency(ShaderDrawCore(request))) return false;
    material.cullMode = SceneCullMode::Front;
    return !overridden.canReuseForResidency(ShaderDrawCore(request));
}

static bool TransparentSceneOrder() {
    Scene scene;
    SceneCamera camera(1.0f, 0.1f, 500.0f, 60.0f);
    scene.activeCamera = &camera;
    scene.cameraOrthographic = false;
    scene.shadows.quality = 0;
    auto layer = [&](int32_t id, SceneObjectKind kind, float z) {
        auto node = std::make_shared<SceneNode>();
        node->ID() = id;
        node->SetTranslate({ 0, 0, z });
        scene.sceneGraph->AppendChild(node);
        scene.EnsureSceneObject(id).SetKind(kind);
        scene.SetLayerNode(id, node.get());
        scene.layerOrder.push_back(id);
        return node;
    };
    auto mesh = [](const auto& node, std::string name, BlendMode blend) {
        SceneMaterial material;
        material.name = std::move(name);
        material.blenmode = blend;
        node->AddMesh(std::make_shared<SceneMesh>());
        node->Mesh()->AddMaterial(std::move(material));
    };
    auto particle = layer(1, SceneObjectKind::Particle, -4);
    mesh(particle, "particle", BlendMode::Normal);
    auto model = layer(2, SceneObjectKind::Model, -8);
    for (auto blend : { BlendMode::Normal, BlendMode::Translucent }) {
        auto chunk = std::make_shared<SceneNode>();
        chunk->ID() = model->ID();
        model->AppendChild(chunk);
        mesh(chunk, blend == BlendMode::Normal ? "solid" : "glass", blend);
        chunk->Mesh()->Material()->modelRenderState.emplace();
    }
    mesh(layer(3, SceneObjectKind::Image, -100), "screen", BlendMode::Translucent);
    scene.FindSceneObject(3)->SetSortInScreenSpace(true);
    mesh(layer(4, SceneObjectKind::Image, -4), "glow", BlendMode::Additive);
    mesh(layer(5, SceneObjectKind::Image, -2), "coverage", BlendMode::AlphaToCoverage);
    mesh(layer(6, SceneObjectKind::Particle, -1), "early", BlendMode::Additive);
    scene.FindSceneObject(6)->SetSortOrder(-1);

    using Order = std::vector<std::string>;
    const auto order = [&] {
        auto graph = sceneToRenderGraph(scene);
        Order draws;
        for (auto id : graph->topologicalOrder()) {
            auto* pass = graph->getPassNode(id);
            if (pass->type() == rg::PassNode::Type::CustomShader) draws.emplace_back(pass->name());
        }
        return draws;
    };
    const Order authored { "particle", "solid", "glass", "screen", "glow", "coverage", "early" };
    if (order() != authored || TransparentLayerOrderChanged(scene)) return false;
    scene.transparentSorting = true;
    if (order() != Order { "solid", "coverage", "early", "glass", "particle", "glow", "screen" } ||
        TransparentLayerOrderChanged(scene)) return false;
    particle->SetTranslate({ 0, 0, -12 });
    if (!TransparentLayerOrderChanged(scene) ||
        order() != Order { "solid", "coverage", "early", "particle", "glass", "glow", "screen" })
        return false;
    camera.SetExplicitView({ 0, 0, -20 }, { 0, 0, 0 }, { 0, 1, 0 });
    if (!TransparentLayerOrderChanged(scene) ||
        order() != Order { "solid", "coverage", "early", "glow", "glass", "particle", "screen" })
        return false;
    scene.cameraOrthographic = true;
    return order() == authored && !TransparentLayerOrderChanged(scene);
}

int main() {
    return ResizeEffectChain(1) && ResizeEffectChain(2) && EmptyParticleDraw() &&
           ReuseShaderDraw() && TransparentSceneOrder() ? EXIT_SUCCESS : EXIT_FAILURE;
}
