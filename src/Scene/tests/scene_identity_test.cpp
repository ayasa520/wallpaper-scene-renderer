// Contract tests for the SceneObject identity model: one authored layer owns all of its
// per-layer state, node ids are the only layer back-reference, and render-order proxy
// routing derives from authored parent bindings. These are the invariants the golden-frame
// acceptance runs rely on; they are plain assert tests in the style of the daemon tests.
#include "Scene/Scene.h"
#include "Scene/SceneDestinationTarget.h"
#include "Scene/SceneFrustum.h"
#include "Scene/SceneImageEffectLayer.h"
#include "Scene/SceneNode.h"
#include "Scene/SceneObject.h"
#include "WPSceneScriptHost.hpp"
#include "WPTextLayer.hpp"
#include "Utils/Eigen.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <memory>

using namespace wallpaper;

static void TestLayerIdForNode() {
    Scene scene;
    assert(scene.LayerIdForNode(nullptr) == 0);

    SceneNode helper;
    assert(scene.LayerIdForNode(&helper) == 0); // helper nodes keep the default id 0

    SceneNode handle;
    handle.ID() = 42;
    assert(scene.LayerIdForNode(&handle) == 42);
}

static void TestIdentityLifecycle() {
    Scene scene;
    assert(scene.FindSceneObject(7) == nullptr);

    auto& object = scene.EnsureSceneObject(7);
    assert(&scene.EnsureSceneObject(7) == &object); // idempotent
    assert(scene.FindSceneObject(7) == &object);

    // Per-layer records live on the object and die with it.
    scene.SetLayerSoundHandle(7, 0); // a failed mount's 0 handle stays "present"
    assert(scene.GetLayerSoundHandle(7).has_value());
    scene.SetLayerInitialConfigJson(7, "{}");
    assert(scene.GetLayerInitialConfigJson(7) != nullptr);
    scene.MarkLayerOffscreenDependencySource(7);
    assert(scene.IsLayerOffscreenDependencySource(7));

    scene.DestroySceneObject(7);
    assert(scene.FindSceneObject(7) == nullptr);
    assert(!scene.GetLayerSoundHandle(7).has_value());
    assert(scene.GetLayerInitialConfigJson(7) == nullptr);
    assert(!scene.IsLayerOffscreenDependencySource(7));
}

static void TestLayerNodeSlotTriState() {
    Scene scene;
    SceneNode handle;
    handle.ID() = 3;

    assert(!scene.HasLayerNodeSlot(3));
    assert(scene.GetLayerNode(3) == nullptr);

    // Registered-but-null: the layer exists while its handle is temporarily absent.
    scene.SetLayerNode(3, nullptr);
    assert(scene.HasLayerNodeSlot(3));
    assert(scene.GetLayerNode(3) == nullptr);
    assert(scene.FindLayerIdByNode(nullptr) == 0); // null queries must not match null slots

    scene.SetLayerNode(3, &handle);
    assert(scene.GetLayerNode(3) == &handle);
    assert(scene.FindLayerIdByNode(&handle) == 3);

    scene.ClearAllLayerNodeSlots();
    assert(!scene.HasLayerNodeSlot(3));
    assert(scene.FindLayerIdByNode(&handle) == 0);
}

static void TestScriptLayerLookupById() {
    Scene scene;
    SceneNode target, controller;
    target.ID() = 1;
    controller.ID() = 42;
    scene.SetLayerNode(1, &target);
    scene.SetLayerNode(42, &controller);
    scene.SetLayerNode(73, nullptr);
    scene.layerOrder = { 1, 42, 73 };
    // The name and index both select the controller, while the ID selects the target.
    scene.layerNameToId["1"] = 42;
    scene.layerNameToId["7"] = 42;

    WPSceneScriptRegistration script;
    script.object_id = 42;
    script.property_name = "origin";
    script.value_type = WPDynamicValue::Type::Float3;
    script.setting.value = WPDynamicValue(std::array<float, 3> {});
    script.setting.script = R"(
        let started = false;
        export function update() {
            if (started) return thisScene.getLayerByID('1') === null ? new Vec3(9) : new Vec3(-1);
            started = true;
            const layer = thisScene.getLayerByID('1');
            if (scene.getLayerByID() !== undefined || scene.getLayerByID(1) !== null ||
                scene.getLayerByID({ toString: () => '1' }) !== null ||
                scene.getLayerByID('7') !== null || scene.getLayerByID('4294967297') !== null ||
                scene.getLayerByID('73') === null) throw Error('wrong layer ID resolution');
            layer.origin = new Vec3(3, 4, 5);
            if (scene.getLayer(1).origin.x !== 0 || scene.getLayer('1').origin.x !== 0 ||
                scene.getLayerByID('01').origin.x !== 3 ||
                scene.getLayerByID('1tail').origin.x !== 3) throw Error('wrong layer owner');
            scene.destroyLayer(layer);
            return scene.getLayerByID('1').origin;
        }
    )";
    WPSceneScriptHost host(&scene, 1920, 1080);
    const bool registered = host.RegisterPropertyScript(script);
    assert(registered);
    host.Initialize();
    host.FrameBegin(1.0 / 60.0);
    assert(target.Translate() == Eigen::Vector3f(3, 4, 5));
    assert(controller.Translate() == target.Translate());
    host.FrameBegin(1.0 / 60.0);
    assert(controller.Translate() == Eigen::Vector3f::Constant(9));
}

static void TestRuntimeResourceLists() {
    Scene scene;
    assert(scene.GetLayerRuntimeLights(9).empty());
    assert(scene.GetLayerRuntimeNodes(9).empty());
    assert(scene.GetLayerRuntimeParticleSubsystems(9).empty());

    SceneNode draw_handle;
    draw_handle.ID() = 9;
    scene.AddLayerRuntimeNode(9, &draw_handle);
    assert(scene.GetLayerRuntimeNodes(9).size() == 1);

    // The list is cleared at the exact point the nodes are freed; the identity survives.
    scene.ClearLayerRuntimeNodes(9);
    assert(scene.GetLayerRuntimeNodes(9).empty());
    assert(scene.FindSceneObject(9) != nullptr);
}

static void TestCameraLayerState() {
    Scene scene;
    assert(!scene.HasCameraLayers());
    assert(scene.FindCameraLayerState(4) == nullptr);

    Scene::CameraLayerRuntimeState state;
    state.zoom = 2.0;
    const bool first = scene.FindCameraLayerState(4) == nullptr;
    scene.SetCameraLayerState(4, state);
    if (first) scene.cameraLayerOrder.push_back(4);

    assert(scene.HasCameraLayers());
    assert(scene.FindCameraLayerState(4) != nullptr);
    assert(scene.FindCameraLayerState(4)->zoom == 2.0);

    // Registration overwrites the record without duplicating the order entry.
    state.zoom = 3.0;
    const bool again = scene.FindCameraLayerState(4) == nullptr;
    scene.SetCameraLayerState(4, state);
    if (again) scene.cameraLayerOrder.push_back(4);
    assert(scene.cameraLayerOrder.size() == 1);
    assert(scene.FindCameraLayerState(4)->zoom == 3.0);
}

static void TestEffectBridgeOwnership() {
    Scene scene;
    auto bridge = std::make_shared<SceneImageEffectLayer>(
        scene.EnsureSceneObject(11), 100.0f, 100.0f, "a", "b");
    bridge->SetBridgeCameraName("cam11");
    bridge->AddRuntimeCameraName("cam11");
    scene.EnsureSceneObject(11).SetImageEffectLayer(bridge);

    assert(scene.FindImageEffectLayer(11) == bridge.get());
    assert(scene.FindImageEffectLayer(11)->BridgeCameraName() == "cam11");
    assert(scene.FindImageEffectLayer(12) == nullptr);

    // The object owns the bridge: dropping the identity drops the resolution result.
    std::weak_ptr<SceneImageEffectLayer> watch = bridge;
    bridge.reset();
    assert(!watch.expired());
    scene.DestroySceneObject(11);
    assert(watch.expired());
}

static void TestEffectColorUpscale() {
    Scene scene;
    const SceneRenderTarget target {
        .width = 100, .height = 70, .mapWidth = 100, .mapHeight = 70, .allowReuse = true
    };
    const auto make_layer = [&](int id, bool private_output = false) {
        auto& owner = scene.EnsureSceneObject(id);
        owner.SetKind(SceneObjectKind::Image);
        const auto names = ResolveSceneDestinationRenderTargets(scene, id, 0, private_output, target);
        auto layer = std::make_shared<SceneImageEffectLayer>(
            owner, 100.0f, 70.0f, names[0], names[1]);
        layer->SetFinalOutputCapability(private_output ? FinalOutputCapability::PrivateDependency
                                                      : FinalOutputCapability::SceneAuthoredWriter);
        layer->AddEffect(std::make_shared<SceneImageEffect>());
        owner.SetImageEffectLayer(layer);
        return layer;
    };
    auto large = make_layer(1);
    auto small = make_layer(2);
    const auto native = small->SourceTarget();
    assert(large->SourceTarget() == native);

    // Changing raster density must preserve authored texel units and isolate
    // this layer from a second placement of the same native-size source.
    large->SetColorUpscale(scene, true);
    assert(scene.renderGraphTopologyDirty);
    assert(large->SourceTarget() != native);
    const auto& enlarged = scene.renderTargets.at(large->SourceTarget());
    assert(enlarged.RequestsColorUpscale() && enlarged.ResolutionVector() == target.ResolutionVector());
    assert(small->SourceTarget() == native && !scene.renderTargets.at(native).UsesColorUpscale());
    large->ResolveColorUpscale(scene, false);
    assert(!enlarged.UsesColorUpscale());
    large->ResolveColorUpscale(scene, true);
    assert(!enlarged.UsesColorUpscale());
    scene.MarkRenderGraphResourcesDirty();
    large->SetColorUpscale(scene, true);
    large->ResolveColorUpscale(scene, true);
    assert(enlarged.UsesColorUpscale());
    scene.ClearRenderGraphDirty();
    large->SetColorUpscale(scene, true);
    assert(!scene.renderGraphDirty);
    large->SetColorUpscale(scene, false);
    assert(scene.renderGraphTopologyDirty && large->SourceTarget() == native);

    // An unfiltered copy into a declared FBO requires its original source extent.
    large->GetEffect(0)->commands.push_back({ .authored_dst = "feedback" });
    large->SetColorUpscale(scene, true);
    assert(large->SourceTarget() == native);
    large->GetEffect(0)->commands.clear();
    large->GetEffect(0)->SetLocalVisible(false);
    large->SetColorUpscale(scene, true);
    assert(large->UsesDirectDraw() && large->SourceTarget() == native);

    auto publisher = make_layer(3, true);
    publisher->GetEffect(0)->SetLocalVisible(false);
    const auto publication = publisher->SourceTarget();
    publisher->SetColorUpscale(scene, true);
    assert(publisher->SourceTarget() == publication);
    assert(scene.renderTargets.at(publication).UsesColorUpscale());
    assert(!scene.renderTargets.at(publication).allowReuse);
}

static void TestPrivateTextResize(TextLayerRenderContract contract) {
    Scene scene;
    auto& owner = scene.EnsureSceneObject(11);
    owner.SetKind(SceneObjectKind::Text);
    const SceneRenderTarget target { .width = 100, .height = 50, .mapWidth = 100, .mapHeight = 50 };
    assert(contract.UsesPrivateDestination());
    const auto names = ResolveSceneDestinationRenderTargets(
        scene, 11, 0, contract.UsesPrivateDestination(), target);
    auto layer = std::make_shared<SceneImageEffectLayer>(owner, 100, 50, names[0], names[1]);
    layer->SetFinalOutputCapability(contract.OutputCapability());
    owner.SetImageEffectLayer(layer);
    auto text = std::make_shared<SceneTextPrimitive>();
    text->render_contract = contract;
    text->bridge.pingpong_a = names[0];
    text->bridge.pingpong_b = names[1];
    text->bridge.bridge_backing_extent = { 100, 50 };
    text->layout.logical_size = { 102, 50 };
    scene.SetTextLayerState(11, { .primitive = text, .render_contract = contract });
    scene.ClearRenderGraphDirty();
    UpdateAllTextLayerBridgeBackings(scene);
    assert(scene.renderGraphResourcesDirty && !scene.renderGraphTopologyDirty);
    assert(!scene.renderGraphAllResourcesDirty && scene.dirtyRenderTargetKeys.contains(names[0]));
    assert(scene.HasTargetedResourceRefresh() && scene.NeedsRenderTargetRefresh(names[0]));
    assert(!scene.NeedsRenderTargetRefresh("unrelated"));
    assert(text->bridge.pingpong_a == names[0] && text->bridge.pingpong_b != names[1]);
    assert(scene.renderTargets.at(names[0]).width == 102);
    assert(scene.pendingRenderTargetReleaseKeys.contains(names[0]));
    assert(scene.pendingRenderTargetRetirementKeys.contains(names[1]));

    // A second layout in the same update can reclaim a retired scratch name.
    // The private publication stays distinct from any shared, equal-sized card.
    const auto shared = ResolveSceneDestinationRenderTargets(scene, 12, 0, false, target);
    auto effect = std::make_shared<SceneImageEffect>();
    effect->SetLocalVisible(false);
    layer->AddEffect(effect);
    text->layout.logical_size[0] = 100;
    UpdateAllTextLayerBridgeBackings(scene);
    assert(!scene.renderGraphTopologyDirty);
    assert(text->bridge.pingpong_b == shared[1] && text->bridge.pingpong_a != shared[0]);
    assert(scene.renderTargets.at(names[0]).width == 100);
    assert(!scene.renderTargets.at(names[0]).allowReuse);

    // A setup callback recreates the private assignment even for unchanged bounds.
    scene.ClearRenderGraphDirty();
    assert(SyncTextLayerEffectVisibility(scene, 11));
    assert(!scene.renderGraphTopologyDirty && scene.dirtyRenderTargetKeys.contains(names[0]));

    // Once an effect can address the second slot, its new name must reach the graph.
    effect->SetLocalVisible(true);
    scene.ClearRenderGraphDirty();
    text->layout.logical_size[0] = 104;
    UpdateAllTextLayerBridgeBackings(scene);
    assert(!scene.DestinationRenames());
    assert(!scene.renderTargets.at(shared[1]).destination_released);
    scene.ClearRenderGraphDirty();
    scene.DestroySceneObject(11);
    assert(scene.renderGraphTopologyDirty);
    assert(!scene.HasTargetedResourceRefresh() && scene.NeedsRenderTargetRefresh("unrelated"));
}

static void TestEffectTextResize() {
    Scene scene;
    auto& owner = scene.EnsureSceneObject(21);
    owner.SetKind(SceneObjectKind::Text);
    const SceneRenderTarget target { .width = 80, .height = 24, .mapWidth = 80, .mapHeight = 24 };
    const auto names = ResolveSceneDestinationRenderTargets(scene, 21, 0, false, target);
    auto layer = std::make_shared<SceneImageEffectLayer>(owner, 80, 24, names[0], names[1]);
    layer->SetFinalOutputCapability(FinalOutputCapability::SceneAuthoredWriter);
    layer->AddEffect(std::make_shared<SceneImageEffect>());
    owner.SetImageEffectLayer(layer);
    auto text = std::make_shared<SceneTextPrimitive>();
    text->bridge.pingpong_a = names[0];
    text->bridge.pingpong_b = names[1];
    text->bridge.bridge_backing_extent = { 80, 24 };
    text->render_contract.has_materialized_authored_effects = true;
    text->render_contract.has_visible_authored_effects = true;
    scene.SetTextLayerState(21, { .primitive = text, .render_contract = text->render_contract });

    scene.ClearRenderGraphDirty();
    for (float width : { 85.f, 93.f, 81.f }) {
        text->layout.logical_size = { width, 24 };
        UpdateAllTextLayerBridgeBackings(scene);
        assert(scene.HasTargetedResourceRefresh());
        const auto& change = scene.pendingDestinationChanges.at(21);
        assert(change.previous == names && change.current[0] == text->bridge.pingpong_a);
        const auto renames = scene.DestinationRenames();
        assert(renames && renames->at(names[0]) == change.current[0]);
        assert(scene.NeedsRenderTargetRefresh(change.current[0]));
    }
    scene.ClearRenderGraphDirty();
    assert(scene.pendingDestinationChanges.empty());

    // Joining a retained, same-sized peer changes which writers share each slot.
    ResolveSceneDestinationRenderTargets(scene, 22, 0, false, target);
    text->layout.logical_size[0] = 80;
    UpdateAllTextLayerBridgeBackings(scene);
    assert(!scene.DestinationRenames());
}

static void TestSharedTextResize() {
    Scene scene;
    const auto allocate = [&](int id, int width) {
        return ResolveSceneDestinationRenderTargets(scene, id, 0, false,
            { .width = width, .height = 24, .mapWidth = width, .mapHeight = 24 });
    };
    const auto small = allocate(1, 80);
    const auto large = allocate(2, 96);
    allocate(3, 80);
    allocate(4, 96);
    scene.ClearRenderGraphDirty();

    // Two pairs of labels exchange sizes. Only their final state preserves
    // the sharing relation of every original writer and reader.
    for (int id : { 1, 2, 3, 4 }) {
        const bool was_small = id == 1 || id == 3;
        allocate(id, was_small ? 96 : 80);
        scene.QueueDestinationChange(id, was_small ? small : large);
        if (id != 4) assert(!scene.DestinationRenames());
    }
    const auto renames = scene.DestinationRenames();
    assert(renames && renames->size() == 4);
    for (size_t slot = 0; slot < small.size(); ++slot) {
        assert(renames->at(small[slot]) == large[slot]);
        assert(renames->at(large[slot]) == small[slot]);
    }

    // A split remains incompatible even when neither label keeps the old name.
    scene.ClearRenderGraphDirty();
    allocate(1, 88);
    scene.QueueDestinationChange(1, large);
    allocate(3, 92);
    scene.QueueDestinationChange(3, large);
    assert(!scene.DestinationRenames());
}

static void TestLayerVisibility() {
    Scene scene;
    scene.SetLayerParentBinding(1, 2, "");
    scene.SetLayerParentBinding(2, 3, "");
    assert(scene.IsLayerVisible(1));

    scene.SetLayerLocalVisibility(3, false);
    assert(!scene.IsLayerVisible(1));
    scene.SetLayerLocalVisibility(3, true);

    // A cycle only hides its descendants when a member is locally hidden.
    scene.SetLayerParentBinding(3, 2, "");
    assert(scene.IsLayerVisible(1));
    scene.SetLayerLocalVisibility(3, false);
    assert(!scene.IsLayerVisible(1));
    scene.ClearLayerParentBinding(2);
    assert(scene.IsLayerVisible(1));
}

static void TestRenderOrderProxyDerivation() {
    Scene scene;
    auto parent_node = std::make_shared<SceneNode>();
    auto routed_child = std::make_shared<SceneNode>();
    auto attached_child = std::make_shared<SceneNode>();
    parent_node->ID()    = 1;
    routed_child->ID()   = 2;
    attached_child->ID() = 3;

    // Routed children stay root-owned for transform correctness; attached children live
    // under their physical parent.
    scene.sceneGraph->AppendChild(parent_node);
    scene.sceneGraph->AppendChild(routed_child);
    parent_node->AppendChild(attached_child);

    scene.SetLayerNode(1, parent_node.get());
    scene.SetLayerNode(2, routed_child.get());
    scene.SetLayerNode(3, attached_child.get());
    scene.SetLayerParentBinding(2, 1, "");
    scene.SetLayerParentBinding(3, 1, "");
    scene.layerOrder = { 1, 2, 3 };

    assert(!scene.IsRenderOrderProxyNode(parent_node.get()));  // no parent binding
    assert(scene.IsRenderOrderProxyNode(routed_child.get()));  // root-owned + routed binding
    assert(!scene.IsRenderOrderProxyNode(attached_child.get())); // physically parented

    const auto children = scene.RenderOrderProxyChildrenOf(parent_node.get());
    assert(children.size() == 1 && children[0] == routed_child.get());

    // An attachment binding routes through the puppet machinery, not render order.
    scene.SetLayerParentBinding(2, 1, "bone_3");
    assert(!scene.IsRenderOrderProxyNode(routed_child.get()));
    assert(scene.RenderOrderProxyChildrenOf(parent_node.get()).empty());

    // Reparenting by binding alone re-routes the derived answer with no table upkeep.
    scene.SetLayerParentBinding(2, 1, "");
    assert(scene.IsRenderOrderProxyNode(routed_child.get()));
}

static void TestModelFrustum() {
    using namespace Eigen;
    const Matrix4d projection = Perspective(std::acos(-1.0) / 2.0, 1.0, 1.0, 10.0);
    const SceneFrustum view(projection);
    assert(view.Intersects({ { 0, 0, -5 }, 0.5 }));
    assert(!view.Intersects({ { 0, 0, 5 }, 0.5 }));
    assert(!view.Intersects({ { 0, 0, -0.25 }, 0.5 }));
    assert(!view.Intersects({ { 0, 0, -11 }, 0.5 }));
    assert(view.Intersects({ { 0, 0, -10.5 }, 0.5 }));
    for (const double sign : { -1.0, 1.0 }) {
        assert(!view.Intersects({ { sign * 6, 0, -5 }, 0.5 }));
        assert(!view.Intersects({ { 0, sign * 6, -5 }, 0.5 }));
        assert(view.Intersects({ { sign * 5.5, 0, -5 }, 0.5 }));
    }

    const AlignedBox3f box(Vector3f(-1, -2, -1), Vector3f(1, 2, 1));
    Affine3d model = Translation3d(20, -1, -5) * Scaling(-3.0, 1.0, 0.5) *
                     AngleAxisd(0.7, Vector3d::UnitZ());
    auto sphere = SceneBoundingSphere::FromBox(box, model.matrix());
    for (int i = 0; i < 8; ++i) {
        const auto corner = box.corner(static_cast<AlignedBox3f::CornerType>(i));
        assert((model * corner.cast<double>() - sphere.center).norm() <= sphere.radius + 1e-8);
    }
    // A caster can be outside the camera while still influencing a visible shadow.
    const SceneFrustum light(projection * Affine3d(Translation3d(-20, 0, 0)).matrix());
    assert(!view.Intersects(sphere));
    assert(light.Intersects(sphere));
    model.translation().x() = 0;
    sphere = SceneBoundingSphere::FromBox(box, model.matrix());
    assert(view.Intersects(sphere));
    assert(!light.Intersects(sphere));
    assert(view.Intersects(SceneBoundingSphere::FromBox(AlignedBox3f(), model.matrix())));
    assert(SceneFrustum(Matrix4d::Zero()).Intersects(sphere));
}

int main() {
    TestModelFrustum();
    TestLayerIdForNode();
    TestIdentityLifecycle();
    TestLayerNodeSlotTriState();
    TestScriptLayerLookupById();
    TestRuntimeResourceLists();
    TestCameraLayerState();
    TestEffectBridgeOwnership();
    TestPrivateTextResize({ .uses_private_dependency_bridge = true });
    TestPrivateTextResize({ .uses_shader_color_blend_bridge = true });
    TestPrivateTextResize({ .uses_path_deformation_bridge = true });
    TestEffectTextResize();
    TestSharedTextResize();
    TestEffectColorUpscale();
    TestLayerVisibility();
    TestRenderOrderProxyDerivation();
    std::printf("scene_identity_test: all checks passed\n");
    return 0;
}
