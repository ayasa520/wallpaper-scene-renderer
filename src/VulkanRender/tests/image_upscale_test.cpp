#include "VulkanRender/SceneToRenderGraph.hpp"
#include "Scene/Scene.h"
#include "Scene/SceneDestinationTarget.h"
#include "Scene/SceneImageEffectLayer.h"
#include "Scene/SceneImageSource.h"
#include "Scene/SceneNode.h"
#include "SpriteAnimation.hpp"
#include "Video/Upscale.hpp"
#include "WPShaderValueUpdater.hpp"

#include <cstdlib>
#include <iostream>

using namespace wallpaper;

int main() {
    Scene scene;
    scene.imageUpscale = video::Upscale::CFast;
    scene.physicalOutputExtent = { 640, 360 };
    scene.shaderValueUpdater = std::make_unique<WPShaderValueUpdater>(&scene);
    auto& camera = scene.cameras["global"];
    camera = std::make_shared<SceneCamera>(640, 360, -1.f, 1.f);
    camera->Update();

    // Render-order routing keeps both nodes at the root. The authored parent
    // binding still changes the size of the image that reaches the display.
    auto parent = std::make_shared<SceneNode>();
    auto child = std::make_shared<SceneNode>();
    parent->ID() = 1;
    child->ID() = 2;
    scene.sceneGraph->AppendChild(parent);
    scene.sceneGraph->AppendChild(child);
    scene.SetLayerNode(1, parent.get());
    scene.SetLayerNode(2, child.get());
    scene.SetLayerParentBinding(2, 1, "");

    auto& texture = scene.textures["color"];
    texture.mapWidth = texture.mapHeight = texture.width = texture.height = 128;
    texture.sample.magFilter = TextureFilter::LINEAR;
    SceneMaterial material;
    material.textures = { "color" };
    material.customShader.shader = std::make_shared<SceneShader>();
    material.customShader.shader->supportsColorUpscale = true;
    SceneMesh mesh;
    mesh.AddMaterial(std::move(material));
    auto& owner = scene.EnsureSceneObject(2);
    owner.SetKind(SceneObjectKind::Image);
    owner.SetImageRuntimeState({ .size = { 128, 128 } });
    owner.SetImageSource(std::make_shared<SceneImageSource>(
        owner, child, mesh, SceneImageSource::Policy {}, std::nullopt, ImageCardMapping {}));

    const auto frame = [&](const char* name, bool rebind, bool rebuild = false) {
        UpdateImageColorUpscaling(scene);
        if (scene.renderGraphDirty != rebind || scene.renderGraphTopologyDirty != rebuild ||
            scene.renderGraphAllResourcesDirty ||
            scene.dirtyImportedTextureResourceKeys.contains("color") != rebind) {
            std::cerr << "Unexpected image refresh on " << name << '\n';
            std::exit(EXIT_FAILURE);
        }
        scene.ClearRenderGraphDirty();
    };
    frame("native size", false);
    child->SetScale({ 1.1f, 1.1f, 1 });
    frame("below threshold", false);
    child->SetScale({ 1.5f, 1.5f, 1 });
    frame("scale up", true);
    child->SetScale({ 2, 2, 1 });
    frame("still magnified", false);
    child->SetScale({ 1, 1, 1 });
    frame("scale down", true);
    parent->SetScale({ 2, 2, 1 });
    frame("parent magnified", true);
    parent->SetScale({ 1, 1, 1 });
    frame("parent restored", true);

    // The graph must select the same target as the texture binding. A small
    // stretch can affect just one axis. Fixed 2x models stay active even on
    // a shrinking layer, and a video uses its own independent selection.
    scene.imageUpscale = video::Upscale::Easu;
    child->SetScale({ 1, 1.1f, 1 });
    frame("vertical FSR", true);
    child->SetScale({ .9f, .9f, 1 });
    frame("native FSR", true);
    scene.imageUpscale = video::Upscale::Cunny3x12;
    texture.sample.minFilter = TextureFilter::LINEAR;
    frame("fixed image reconstruction", true);
    if (!texture.upscaleMips) return EXIT_FAILURE;
    child->SetScale({ 1.5f, 1.5f, 1 });
    frame("shared reconstruction at a larger size", false);
    child->SetScale({ .9f, .9f, 1 });
    frame("reuse mip chain after zoom", false);
    scene.videoUpscale = video::Upscale::Nis20;
    texture.isVideo = true;
    frame("native NIS", true);
    child->SetScale({ 1.1f, 1, 1 });
    frame("horizontal NIS", true);
    child->SetScale({ 1, 1, 1 });
    texture.isVideo = false;
    scene.videoUpscale = video::Upscale::Off;
    scene.imageUpscale = video::Upscale::CFast;
    frame("native Anime4K", true);

    const SceneRenderTarget target {
        .width = 128, .height = 128, .mapWidth = 128, .mapHeight = 128, .allowReuse = true
    };
    const auto names = ResolveSceneDestinationRenderTargets(scene, 2, 1, false, target);
    auto layer = std::make_shared<SceneImageEffectLayer>(owner, 128, 128, names[0], names[1]);
    layer->SetFinalOutputCapability(FinalOutputCapability::SceneAuthoredWriter);
    layer->AddEffect(std::make_shared<SceneImageEffect>());
    owner.SetImageEffectLayer(layer);
    camera->SetCanvasFrame(640, 360, 1.5);
    camera->Update();
    frame("zoom into effect", true, true);
    frame("stable zoom", false);
    camera->SetCanvasFrame(640, 360, 1);
    camera->Update();
    frame("zoom out of effect", true, true);

    // An effect gets a 2x color target. Mips on its input would never be
    // sampled, even when that target eventually covers a very small card.
    texture.upscaleMips = false;
    scene.imageUpscale = video::Upscale::CunnyDS3x12;
    child->SetScale({ .5f, .5f, 1 });
    frame("effect with reduced output", true, true);
    if (texture.upscaleMips) return EXIT_FAILURE;

    // The reduction scale follows scene settings even for a draw without mipmapped
    // inputs. A zero value would make transformed blend coordinates undefined.
    scene.activeCamera = camera.get();
    const SceneDraw draw(child.get());
    auto& updater = *scene.shaderValueUpdater;
    updater.InitUniforms(draw, [](std::string_view name) {
        return name == "g_TextureReductionScale";
    });
    sprite_map_t sprites;
    const auto verify_scale = [&](int quality, uint32_t width, uint32_t height, float expected) {
        scene.ApplyTextureResolution(quality, width, height);
        float scale = 0.0f;
        updater.UpdateUniforms(draw, sprites, [&](std::string_view name, std::span<const float> v) {
            if (name == "g_TextureReductionScale" && v.size() == 1) scale = v.front();
        });
        if (scale != expected) {
            std::cerr << "Unexpected texture scale " << scale << " for quality " << quality << '\n';
            std::exit(EXIT_FAILURE);
        }
    };
    verify_scale(0, 640, 360, 1);
    verify_scale(1, 3200, 2000, 2);
    verify_scale(2, 640, 360, 2);
    verify_scale(2, 3200, 2000, 1);
}
