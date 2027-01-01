#include "WPParticleParser.hpp"
#include "WPShaderValueUpdater.hpp"
#include "Particle/ParticleSystem.h"
#include "Scene/Scene.h"
#include "Scene/SceneCamera.h"
#include "Scene/SceneNode.h"
#include "SpecTexs.hpp"
#include "wpscene/WPParticleObject.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>

using namespace wallpaper;

namespace
{
void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

void test_sprite_facing() {
    using Mode = ParticleOrientation::Mode;
    wpscene::ParticleRender renderer;
    check(renderer.FromJson({ { "name", "sprite" }, { "flags", 1 } }) &&
              renderer.orientation.mode == Mode::Screen && renderer.orientation.ignore_emitter_rotation,
          "camera roll flag lost");
    const auto screen = renderer.orientation;
    check(screen.UsesDynamicBasis(true) && !screen.UsesDynamicBasis(false),
          "only perspective screen sprites need a camera basis");
    check(renderer.FromJson({ { "name", "sprite" }, { "orientation", "fixed" },
                              { "axis", "4 0 0" } }) &&
              renderer.orientation.mode == Mode::Fixed && !renderer.orientation.ignore_emitter_rotation,
          "fixed orientation inherited camera roll");
    const auto fixed_axis = renderer.orientation;
    check(fixed_axis.UsesDynamicBasis(true) && fixed_axis.UsesDynamicBasis(false),
          "fixed orientation was disabled by the projection");
    check(renderer.FromJson({ { "name", "sprite" }, { "orientation", "fixed" } }) &&
              renderer.orientation.axis == std::array<float, 3> {},
          "fixed emitter inherited a previous axis");

    Scene scene;
    scene.cameraOrthographic = false;
    scene.modelPerspectiveCameraName = "view";
    auto& camera = scene.cameras["view"];
    camera = std::make_shared<SceneCamera>(1.0f, 0.01f, 100.0f, 60.0f);
    scene.activeCamera = camera.get();
    SceneNode node;
    node.ID() = 1;
    node.SetCamera("view");
    scene.SetLayerNode(1, &node);
    WPShaderValueUpdater updater(&scene);
    sprite_map_t sprites;
    using Vec = Eigen::Vector3f;
    using Basis = Eigen::Matrix3f;
    constexpr std::array<std::string_view, 3> axes {
        G_ORIENTATION_RIGHT, G_ORIENTATION_UP, G_ORIENTATION_FORWARD
    };
    const auto bind = [&](std::optional<ParticleOrientation> orientation) {
        WPShaderValueData data;
        data.particle_orientation = orientation;
        updater.SetNodeData(&node, data);
        updater.InitUniforms(&node, [&](std::string_view name) {
            return std::find(axes.begin(), axes.end(), name) != axes.end();
        });
    };
    const auto view = [&](Vec eye, Vec up, bool mirror = false) {
        updater.PrepareFrame();
        camera->SetExplicitView(eye.cast<double>(), Eigen::Vector3d::Zero(), up.cast<double>());
        ShaderUniformOverrides pass;
        pass.reflection_raster = pass.reflection_pass = mirror;
        Basis basis = Basis::Zero();
        updater.UpdateUniforms(&node, sprites, [&](std::string_view name, std::span<const float> v) {
            auto axis = std::find(axes.begin(), axes.end(), name);
            if (axis == axes.end()) return;
            check(v.size() == 3, "wrong sprite basis size");
            basis.col(axis - axes.begin()) = Eigen::Map<const Vec>(v.data());
        }, &pass);
        return basis;
    };
    const auto axes_match = [](const Basis& basis, Vec right, Vec up, Vec forward) {
        return basis.col(0).isApprox(right) && basis.col(1).isApprox(up) &&
               basis.col(2).isApprox(forward);
    };
    const Vec x = Vec::UnitX(), y = Vec::UnitY(), z = Vec::UnitZ();
    bind(ParticleOrientation {});
    check(axes_match(view(x, y), -z, y, x), "side view collapsed the sprite");
    check(axes_match(view(y, -z), x, -z, y), "top view lost its camera roll fallback");
    check(view(z, x).isIdentity(), "camera roll overrode emitter up");
    bind(screen);
    check(axes_match(view(z, x), -y, x, z), "sprite ignored camera roll");
    check(view(y + z, y - z, true).col(2).isApprox((z - y).normalized()),
          "reflected sprite did not face its own camera");
    updater.InitUniforms(&node, [](std::string_view name) { return name == G_ORIENTATION_UP; });
    check(view(z, x).col(1).isApprox(x), "shader using only the up axis lost camera roll");
    bind(screen);
    node.SetScale({ 2, 1, 3 });
    const Vec normal = (x + y + z).normalized();
    const Basis local = view(normal, y);
    const Basis world = Vec(2, 1, 3).asDiagonal() * local;
    check(local.isUnitary() && std::abs(normal.dot(world.col(0))) < 1e-5f &&
              std::abs(normal.dot(world.col(1))) < 1e-5f, "scaled sprite tilted out of view");

    bind(fixed_axis);
    check(axes_match(view(z, y), -z, y, x), "fixed axis must be the plane normal");
    node.SetRotation({ 0, 0.7f, 0 });
    check(axes_match(view(y, x, true), -z, y, x), "fixed plane lost its emitter orientation");
    const Basis model = node.GetLocalTrans().topLeftCorner<3, 3>().cast<float>();
    bind(ParticleOrientation { Mode::Fixed, true, { 1, 1, 1 } });
    const Basis fixed = view(z, y);
    const Basis transformed = model * fixed;
    check(fixed.isUnitary() && fixed.isApprox(view(x, y, true)) &&
              std::abs(normal.dot(transformed.col(0))) < 1e-5f &&
              std::abs(normal.dot(transformed.col(1))) < 1e-5f,
          "fixed world plane followed the camera or emitter");
    bind(renderer.orientation);
    check(axes_match(view(x, y), x, -z, y), "missing axis lost its default plane");
    bind(ParticleOrientation { Mode::Fixed, false, { 0, -1, 0 } });
    check(axes_match(view(z, y), -x, -z, -y), "negative vertical axis flipped texture up");
    bind(ParticleOrientation { Mode::Fixed, false, { 0, 0, 1 } });
    check(view(x, y).isIdentity(), "forward axis rotated the texture");
    bind(std::nullopt);
    check(view(x, y).isZero(), "static shader constants were overwritten");
}

void test_size_defaults() {
    const auto sample = [](nlohmann::json settings, bool orthographic) {
        settings["name"] = "sizerandom";
        auto op = WPParticleParser::genParticleInitOp(settings, orthographic);
        Particle p {};
        op(p, {});
        check(p.init.size == p.size, "size initializer did not retain the birth size");
        return p.size;
    };
    check(sample({ { "min", 1.0f } }, false) == 1.0f, "perspective maximum size");
    check(sample({ { "max", 0.001f } }, false) == 0.001f, "perspective minimum size");
    check(sample({ { "min", 50.0f } }, true) == 50.0f, "orthographic maximum size");
    check(sample({ { "max", 5.0f } }, true) == 5.0f, "orthographic minimum size");
    check(sample({ { "min", 2.0f }, { "max", 2.0f } }, false) == 2.0f, "explicit size");
}

Particle sample_operator(nlohmann::json settings, float age, float duration = 4.0f) {
    auto op = WPParticleParser::genParticleOperatorOp(settings, {});
    check(static_cast<bool>(op), "operator missing");
    std::array<Particle, 1> particles {};
    auto& p = particles[0];
    p.init.lifetime = duration;
    p.lifetime = duration - age;
    std::array<ParticleControlpoint, 1> points {};
    op(ParticleInfo { particles, points, 17.0, 1.0 / 30.0 });
    return p;
}

void test_oscillation() {
    nlohmann::json osc = {
        { "name", "oscillatealpha" }, { "scalemin", 0.25 }, { "scalemax", 0.25 },
        { "frequencymin", 1 }, { "frequencymax", 1 }, { "phasemin", 0 }, { "phasemax", 0 }
    };
    check(sample_operator(osc, 1).alpha == 0.25f, "default modulation lost");
    osc["blendinend"] = 1.0;
    osc["blendoutstart"] = 0.0;
    check(sample_operator(osc, 2).alpha == 0.8125f && sample_operator(osc, 1, 2).alpha == 0.8125f,
          "overlapping envelopes must multiply at the same normalized age");
    osc["name"] = "oscillatesize";
    auto half = sample_operator(osc, 2);
    check(half.size == half.init.size * 0.8125f, "size did not blend from the neutral scale");
    osc["name"] = "oscillateposition";
    osc["mask"] = "1 0 0";
    auto shifted = sample_operator(osc, 2);
    check(std::abs(shifted.position.x() - 0.0625 * (std::sin(2.0) - std::sin(2.0 - 1.0 / 30.0))) < 1e-6 &&
              shifted.position.y() == 0, "position must blend the displacement of this step");
    osc["name"] = "oscillatealpha";
    osc["blendinstart"] = 0.9;
    osc["blendinend"] = 0.25;
    osc["blendoutstart"] = 0.75;
    osc["blendoutend"] = 0.75;
    check(sample_operator(osc, 0.5).alpha == 1 && sample_operator(osc, 2).alpha == 0.25f &&
              sample_operator(osc, 3.5).alpha == 1, "reversed and zero-length blend windows changed");
    osc["blendinend"] = 0.0;
    osc["blendoutstart"] = osc["blendoutend"] = 0.0;
    check(sample_operator(osc, 2).alpha == 0.25f, "disabled envelope suppressed the oscillator");
}

void test_attraction() {
    auto p = sample_operator({ { "name", "controlpointattract" }, { "controlpoint", 0 },
                     { "offset", "100 0 0" }, { "origin", "-20 0 0" } }, 1);
    check(p.velocity.isZero(), "operator data displaced the resolved control point");
}

void test_spawn_oscillation() {
    nlohmann::json settings = {
        { "name", "oscillatealpha" }, { "scalemin", 0.25 }, { "scalemax", 1.0 },
        { "frequencymin", 0.5 }, { "frequencymax", 1.5 }, { "phasemin", 0 }, { "phasemax", 2 }
    };
    std::array<Particle, 1> particles {};
    std::array<ParticleControlpoint, 1> points {};
    for (bool size : { false, true }) {
        if (size) {
            settings["name"] = "oscillatesize";
            settings["scalemin"] = 1.0;
            settings["scalemax"] = 0.25;
        }
        const auto op = WPParticleParser::genParticleOperatorOp(settings, {});
        // Exercise the same emitter slot with different spawns, including a zero-amplitude one.
        for (float unit : { 0.5f, 0.25f, 0.0f, 1.0f }) {
            auto& p = particles.front();
            p = Particle {};
            p.remap_seed = std::bit_cast<uint32_t>(unit);
            p.init.lifetime = 10;
            p.lifetime = 8;
            op(ParticleInfo { particles, points, 17.0, 1.0 / 60.0 });
            const double wave = 0.5 + 0.5 * std::sin((0.5 + unit) * (2.0 + 2.0 * unit));
            const double expected = size ? 1.0 - 0.75 * unit * wave : 0.25 + 0.75 * unit * wave;
            const double actual = size ? p.size / p.init.size : p.alpha;
            check(std::abs(actual - expected) < 1e-6, "oscillation lost the spawn's range or phase");
        }
    }
}

void test_script_playback() {
    Scene scene;
    SceneNode node;
    node.ID() = 1;
    scene.SetLayerNode(1, &node);
    scene.EnsureSceneObject(1).SetKind(SceneObjectKind::Particle);
    scene.layerNameToId["mist"] = 1;
    SceneNode image;
    image.ID() = 2;
    scene.SetLayerNode(2, &image);
    scene.EnsureSceneObject(2).SetKind(SceneObjectKind::Image);
    scene.layerNameToId["background"] = 2;
    ParticleSubSystem system(*scene.paritileSys, 8, 0.5, 1, 1.0,
                             ParticleSubSystem::SpawnType::STATIC, {});
    scene.AddLayerRuntimeParticleSubsystem(1, &system);
    wpscene::Emitter emitter;
    emitter.name = "boxrandom";
    emitter.rate = 2;
    ParticleEmitterTiming timing;
    auto emit = WPParticleParser::genParticleEmittOp(emitter, {}, timing);
    system.AddEmitter(std::move(emit), timing);
    int spawned = 0;
    system.AddInitializer([&](Particle&, const ParticleInitInfo&) { ++spawned; });

    WPSceneScriptHost host(&scene, 1920, 1080);
    WPSceneScriptRegistration script;
    script.object_id = 1;
    script.property_name = "alpha";
    script.value_type = WPDynamicValue::Type::Float;
    const nlohmann::json config = {
        { "value", 1.0 },
        { "scriptproperties", { { "speed", { { "value", 1 }, { "user", "speed" } } } } }
    };
    check(ParseUserSetting(config, script.setting, script.value_type), "option parse failed");
    script.setting.script = R"(
        export var scriptProperties = createScriptProperties()
            .addSlider({ name: 'speed', value: 1, integer: false }).finish();
        let modifiers;
        export function init() {
            const image = thisScene.getLayer('background');
            if ('instance' in image || image.getParticleSystem || image.emitParticles ||
                image.play || image.stop) return;
            modifiers = thisLayer.getParticleSystem();
            modifiers.rate = thisLayer.instance.rate * 2;
            thisScene.getLayer('mist').stop();
            if (!thisLayer.isPlaying()) modifiers.size = 1.5;
        }
        export function update() {
            thisScene.getLayer('mist').play();
            modifiers.rate = scriptProperties.speed;
            if (thisLayer.isPlaying()) thisLayer.instance.alpha = modifiers.rate / 4;
        }
    )";
    check(host.RegisterPropertyScript(std::move(script)), "particle script registration failed");
    host.Initialize();
    check(!system.IsPlaying() && system.RuntimeSizeOverride() == 1.5f, "script stop failed");
    scene.frameTime = 0.25;
    system.Emitt();
    check(spawned == 0 && system.Rate() == 1.0, "stopped emitter or instance rate changed");
    for (int i = 0; i < 3; ++i) {
        host.FrameBegin(scene.frameTime);
        system.Emitt();
    }
    check(spawned == 1 && system.RuntimeAlphaOverride() == 0.25f,
          "repeated play lost emission credit or the retained instance");
    system.Pause();
    check(system.IsPlaying(), "pause discarded a live particle");
    for (int i = 0; i < 4; ++i) system.Emitt();
    check(!system.IsPlaying() && spawned == 1, "paused particles did not drain");
    system.Play();
    system.Emitt();
    check(spawned == 2, "resume lost fractional emission credit");
    system.Emitt();
    system.Stop();
    system.Stop();
    check(!system.IsPlaying(), "stop left a live particle");
    system.Play();
    system.Emitt();
    check(spawned == 2, "restart retained emission credit");
    system.Emitt();
    check(spawned == 3, "restart did not emit");
    host.ApplyUserProperties({ { "speed", { MakeUserPropertyNumber(0.5f) } } }, false);
    host.FrameBegin(scene.frameTime);
    check(system.Rate() == 0.5, "fractional speed was truncated to the option's default type");
}

void test_script_burst() {
    Scene scene;
    SceneNode node, parent, sibling;
    parent.ID() = 2;
    sibling.ID() = 3;
    node.ID() = 1;
    scene.SetLayerNode(2, &parent);
    scene.SetLayerNode(3, &sibling);
    scene.SetLayerNode(1, &node);
    scene.SetLayerParentBinding(3, 2, "");
    scene.SetLayerParentBinding(1, 2, "");
    scene.layerOrder = { 2, 3, 1 };
    scene.EnsureSceneObject(1).SetKind(SceneObjectKind::Particle);
    ParticleSubSystem system(*scene.paritileSys, 8, 1.0, 1, 1.0,
                             ParticleSubSystem::SpawnType::STATIC, {});
    scene.AddLayerRuntimeParticleSubsystem(1, &system);
    wpscene::Emitter emitter;
    emitter.name = "sphererandom";
    emitter.rate = 0;
    ParticleEmitterTiming timing;
    auto emit = WPParticleParser::genParticleEmittOp(emitter, {}, timing);
    system.AddEmitter(std::move(emit), timing);
    int spawned = 0;
    system.AddInitializer([&](Particle&, const ParticleInitInfo&) { ++spawned; });

    WPSceneScriptHost host(&scene, 640, 360);
    WPSceneScriptRegistration script;
    script.object_id = 1;
    script.property_name = "alpha";
    script.value_type = WPDynamicValue::Type::Float;
    script.setting.value = WPDynamicValue(1.0f);
    script.setting.script = R"(
        export function init() {
            const children = thisLayer.getParent().getChildren();
            if (children.length !== 2 || children[0].emitParticles) return;
            children[1].emitParticles(-1);
            children[1].emitParticles(0);
            thisLayer.emitParticles();
            children[1].emitParticles(3);
        }
    )";
    check(host.RegisterPropertyScript(std::move(script)), "burst script registration failed");
    host.Initialize();
    check(spawned == 5, "unexpected burst count before the first simulation step");
    scene.frameTime = 0.01;
    system.Emitt();
    check(spawned == 5, "manual burst repeated during normal emission");
    system.EmitParticles(10);
    check(spawned == 8, "manual burst did not respect particle capacity");
}
} // namespace

int main() {
    test_sprite_facing();
    test_size_defaults();
    test_oscillation();
    test_spawn_oscillation();
    test_attraction();
    test_script_playback();
    test_script_burst();
}
