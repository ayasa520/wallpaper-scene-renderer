#include "Scene/Scene.h"
#include "Scene/SceneLight.hpp"
#include "Scene/SceneNode.h"
#include "WPSceneScriptHost.hpp"
#include "WPShaderValueUpdater.hpp"

#include <array>
#include <cstdlib>
#include <iostream>

using namespace wallpaper;

namespace
{
void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

void test_script_bindings() {
    Scene scene;
    std::array<SceneNode, 3> nodes;
    WPSceneScriptHost host(&scene, 1920, 1080);
    for (int i = 0; i < 3; ++i) {
        auto& node = nodes[static_cast<size_t>(i)];
        node.ID() = i + 1;
        scene.SetLayerNode(node.ID(), &node);
        scene.EnsureSceneObject(node.ID()).SetKind(SceneObjectKind::Image);
        WPSceneScriptRegistration script;
        script.object_id = node.ID();
        script.property_name = "origin";
        script.value_type = WPDynamicValue::Type::Float3;
        check(ParseUserSetting(nlohmann::json { { "value", "0 0 0" } }, script.setting,
                               script.value_type), "binding input parsing failed");
        // Two instances share a compiled module, another has distinct source.
        // All three still need a fresh engine, lexical state and event list.
        script.setting.script = R"(
            if (arguments.length !== 1 || arguments[0] !== __env)
                throw new Error('module arguments changed');
            const __workshopId = String(__nodeId);
            const asset = createLayerAssetHandle('models/test.json');
            let ticks = 0;
            engine.tag = __nodeId;
            scene.on('update', () => ++ticks);
            export function init() { thisLayer = { tag: engine.tag }; }
            export function update() {
                if (asset.workshopId !== __workshopId) return new Vec3(-1);
                return new Vec3(engine.tag, thisLayer.tag, ticks);
            }
        )";
        if (i == 2) {
            script.setting.script += R"(
                function createVideoTexture() { return __nodeId; }
                if (thisLayer.getVideoTexture() !== __nodeId)
                    throw new Error('layer ignored the local helper');
                createVideoTexture = () => __nodeId + 1;
                if (thisLayer.getVideoTexture() !== __nodeId + 1)
                    throw new Error('layer ignored a reassigned helper');
                const __bindings = 'local';
                if (__bindings !== 'local') throw new Error('module scope collision');
            )";
        }
        check(host.RegisterPropertyScript(script), "binding registration failed");
    }
    host.Initialize();
    for (int step = 1; step <= 2; ++step) {
        host.FrameBegin(1.0 / 60.0);
        for (const auto& node : nodes) {
            const float id = static_cast<float>(node.ID());
            check(node.Translate() == Eigen::Vector3f(id, id, static_cast<float>(step)),
                  "module binding, workshop namespace or update callback leaked across owners");
        }
    }
}

void test_camera_properties(bool orthographic) {
    Scene scene;
    scene.ortho[0] = 1920;
    scene.ortho[1] = 1081;
    scene.cameraOrthographic = orthographic;
    scene.shaderValueUpdater = std::make_unique<WPShaderValueUpdater>(&scene);
    scene.cameras["global"] = std::make_shared<SceneCamera>(1920, 1081, -2000.0f, 2000.0f);
    scene.modelPerspectiveCameraName = "perspective";
    scene.cameras["perspective"] = std::make_shared<SceneCamera>(1.6f, 0.1f, 100.0f, 50.0f);
    const Eigen::Vector3d center = orthographic ? Eigen::Vector3d(960, 540.5, 0)
                                               : Eigen::Vector3d::Zero();

    auto node = std::make_shared<SceneNode>();
    node->ID() = 3;
    scene.SetLayerNode(3, node.get());
    scene.EnsureSceneObject(3).SetKind(SceneObjectKind::Camera);
    scene.SetCameraLayerState(3, { .node = node });
    scene.cameraLayerOrder.push_back(3);
    scene.UpdateActiveCameraLayer();

    WPSceneScriptRegistration script;
    script.target_kind = WPSceneScriptTargetKind::Camera;
    script.object_id = 3;
    script.property_name = "origin";
    script.value_type = WPDynamicValue::Type::Float3;
    check(ParseUserSetting(nlohmann::json { { "value", "0 0 0" } }, script.setting,
                           script.value_type),
          "camera origin parsing failed");
    script.setting.script = R"(
        let base;
        export function init(value) { base = value; }
        export function applyUserProperties() {
            const dx = engine.userProperties.offset;
            thisLayer.origin = new Vec3(base.x + dx, base.y - dx, base.z);
        }
        export function update(value) {
            const pos = thisLayer.getTransformMatrix().translation();
            if (value.x !== thisObject.origin.x || value.y !== thisLayer.origin.y ||
                value.x !== pos.x || value.y !== pos.y ||
                !('zoom' in thisLayer) || !('fov' in thisObject)) return new Vec3(-100);
            thisLayer.zoom = 2;
            thisObject.fov = 65;
            if (thisObject.zoom !== 2 || thisLayer.fov !== 65) return new Vec3(-100);
            return new Vec3(value.x + 1, value.y, 4);
        }
    )";
    auto& properties = scene.userProperties;
    properties["offset"].value = MakeUserPropertyNumber(0);
    WPSceneScriptHost host(&scene, 800, 500);
    check(host.RegisterPropertyScript(script), "camera script registration failed");
    host.Initialize();
    check(scene.activeCamera->GetPosition() == center, "zero camera offset moved the eye");
    check(scene.activeCamera->GetViewMatrix().block<3, 1>(0, 3) == -center,
          "zero offset did not center the view");
    properties["offset"].value = MakeUserPropertyNumber(0.1f);
    host.ApplyUserProperties(properties, false);
    const Eigen::Vector3f offset(0.1f, -0.1f, 0.0f);
    const Eigen::Vector3f centered_eye = center.cast<float>() + offset;
    check(node->Translate() == offset && scene.activeCamera->GetPosition() == centered_eye.cast<double>(),
          "fractional offsets must survive on the layer while the eye uses scene precision");
    properties["offset"].value = MakeUserPropertyNumber(12.5f);
    host.ApplyUserProperties(properties, false);
    check(scene.activeCamera->GetPosition() == center + Eigen::Vector3d(12.5, -12.5, 0),
          "direct camera write used the wrong coordinate space");
    host.FrameBegin(1.0 / 60.0);
    const Eigen::Vector3d eye = center + Eigen::Vector3d(13.5, -12.5, 4);
    check(scene.activeCamera->GetPosition() == eye &&
              scene.activeCamera->GetViewMatrix().block<3, 1>(0, 3) == -eye,
          "camera script and property callback disagreed on the live origin");
    check(orthographic ? scene.activeCamera->Width() == 960 : scene.activeCamera->Fov() == 65,
          "direct camera properties did not update the selected projection");

    if (orthographic) {
        scene.defaultGlobalCameraNode = std::make_shared<SceneNode>();
        scene.defaultGlobalCameraNode->SetTranslate(center.cast<float>());
        scene.SetLayerLocalVisibility(3, false);
        scene.ApplyLayerVisibility(3);
        check(scene.activeCamera->GetPosition() == center && scene.activeCamera->Width() == 1920,
              "the default camera retained the hidden layer's anchor or zoom");
        scene.SetLayerLocalVisibility(3, true);
        scene.ApplyLayerVisibility(3);
        check(scene.activeCamera->GetPosition() == eye && scene.activeCamera->Width() == 960,
              "the selected camera lost its offset or zoom");

        // A tilted view distinguishes centering the destination from moving the layer
        // before the look-at rotation. The lighting eye still uses canvas coordinates.
        node->SetRotation(Eigen::Vector3f(0.0f, 0.25f, 0.0f));
        scene.UpdateActiveCameraLayer();
        const Eigen::Vector4d layer_eye = (eye - center).homogeneous();
        check((scene.activeCamera->GetViewMatrix() * layer_eye).head<3>().isApprox(-center),
              "camera rotation moved the canvas anchor");
        Eigen::Vector3f frame_eye = eye.cast<float>();
        frame_eye.z() = 2000.0f;
        check(scene.FrameEyePosition() == frame_eye, "camera rotation moved the lighting eye");
    }
}
} // namespace

int main() {
    test_script_bindings();
    test_camera_properties(true);
    test_camera_properties(false);

    Scene scene;
    SceneNode node;
    node.ID() = 1;
    scene.SetLayerNode(1, &node);
    scene.EnsureSceneObject(1).SetKind(SceneObjectKind::Image);

    WPSceneScriptRegistration script;
    script.object_id = 1;
    script.property_name = "origin";
    script.value_type = WPDynamicValue::Type::Float3;
    const auto config = nlohmann::json::parse(R"({
        "value": "0 0 0",
        "scriptproperties": {
            "speed": {"value": 1, "user": "rate"},
            "raw": {"value": 0, "user": "rate"},
            "offset": {"value": 0, "user": "shift"},
            "opacity": {"value": false, "user": "opacity"},
            "index": {"value": 1, "user": "index"},
            "label": {"value": "1  2 3", "user": "label"},
            "choice": {"value": "01", "user": "choice"},
            "enabled": {"value": false, "user": "enabled"},
            "tint": {"value": "0.5  0.25 1", "user": "color"},
            "branch": {"value": 3, "user": {"name": "choice", "condition": "02"}}
        }
    })");
    check(ParseUserSetting(config, script.setting, script.value_type), "option parsing failed");
    script.setting.script = R"(
        export const scriptProperties = createScriptProperties()
            .addSlider({name: 'speed', value: 1, integer: false})
            .addSlider({name: 'offset', value: 0})
            .addSlider({name: 'opacity', value: 1})
            .addSlider({name: 'index', value: 1, integer: true})
            .addText({name: 'label', value: ''})
            .addCombo({name: 'choice', options: [{value: '01'}, {value: '02'}]})
            .addCheckbox({name: 'enabled', value: false})
            .addColor({name: 'tint', value: new Vec3(1)})
            .finish();
        const p = scriptProperties;
        let started, valid;
        export function init() {
            started = !('zoom' in thisLayer) && !('fov' in thisLayer)
                && p.speed === 1 && p.label === '1  2 3' && p.choice === '01'
                && p.tint instanceof Vec3 && p.tint.y === 0.25;
        }
        export function applyUserProperties(changed) {
            const u = engine.userProperties;
            valid = started && p.speed === u.rate && p.raw === u.rate && p.index === 2
                && p.enabled === u.enabled && typeof u.enabled === 'boolean'
                && p.choice === u.choice && p.branch === (p.choice === '02' ? 3 : 0)
                && u.label === ' 3 2 1 ' && p.label === u.label
                && p.tint instanceof Vec3 && p.tint.z === 0.125 && u.color.y === 0.5
                && (!('color' in changed) || changed.color.z === 0.125)
                && (!('enabled' in changed) || changed.enabled === p.enabled)
                && (!('rate' in changed) || changed.rate === p.speed);
        }
        export function update() {
            if (!valid) return new Vec3(-10);
            return new Vec3(p.speed, p.offset, p.opacity);
        }
    )";

    auto& properties = scene.userProperties;
    properties["rate"].value = MakeUserPropertyNumber(0.5f);
    properties["shift"] = { MakeUserPropertyNumber(-0.25f), "enabled.value" };
    properties["opacity"].value = MakeUserPropertyNumber(0.375f);
    properties["index"].value = MakeUserPropertyNumber(2.75f);
    properties["label"].value = std::string(" 3 2 1 ");
    properties["choice"].value = std::string("02");
    properties["enabled"] = { MakeUserPropertyBool(true), {}, true };
    properties["color"].value = ShaderValue(std::array { 1.0f, 0.5f, 0.125f });

    SceneNode light_node;
    light_node.ID() = 2;
    scene.SetLayerNode(2, &light_node);
    scene.EnsureSceneObject(2).SetKind(SceneObjectKind::Light);
    SceneLight lamp(Eigen::Vector3f::Ones(), 5.0f, 2.0f);
    scene.AddLayerRuntimeLight(2, &lamp);
    WPSceneScriptRegistration tint;
    tint.object_id = 2;
    tint.property_name = "color";
    tint.value_type = WPDynamicValue::Type::Float3;
    check(ParseUserSetting(nlohmann::json { { "value", "1 1 1" } }, tint.setting, tint.value_type),
          "light color parsing failed");
    tint.setting.script = R"(
        export function update() {
            return new Vec3(thisLayer.color.x * 0.5, 0.25, 0.125);
        }
    )";

    WPSceneScriptHost host(&scene, 1920, 1080);
    check(host.RegisterPropertyScript(script), "property script registration failed");
    check(host.RegisterPropertyScript(tint), "light script registration failed");
    host.Initialize();
    host.FrameBegin(1.0 / 60.0);
    check(node.Translate() == Eigen::Vector3f(0.5f, -0.25f, 0.375f),
          "initial property types or callback order changed");
    check(lamp.colorIntensity().isApprox(Eigen::Vector3f(1.0f, 0.5f, 0.25f)),
          "light color did not reach the shader payload");

    properties["rate"].value = MakeUserPropertyNumber(1.75f);
    properties["choice"].value = std::string("01");
    properties["enabled"].value = MakeUserPropertyBool(false);
    host.ApplyUserProperties(properties, false);
    host.FrameBegin(1.0 / 60.0);
    check(node.Translate() == Eigen::Vector3f(1.75f, 0.0f, 0.375f),
          "live properties, disabled controls or conditional branches changed");
    check(lamp.color().isApprox(Eigen::Vector3f(0.25f, 0.25f, 0.125f)),
          "light property did not read back the previous frame's color");
}
