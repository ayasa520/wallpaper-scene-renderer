#include "Scene/SceneMotionPath.h"
#include "Scene/SceneMesh.h"
#include "Scene/SceneNode.h"
#include "SceneParser/WPSceneParserShared.hpp"
#include "WPPropertyAnimation.hpp"
#include "WPSceneScriptHost.hpp"

#include <cstdlib>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace wallpaper;

namespace
{
void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

void TestCurve() {
    using Mode = SceneMotionPath::Mode;
    using Point = SceneMotionPath::Point;
    SceneMotionPath curve({
        Point { .position = { 0, 0, 0 }, .outgoing = { 0, 4, 0 }, .mode = Mode::Mirrored },
        Point { .position = { 4, 0, 0 }, .incoming = { 0, 4, 0 }, .mode = Mode::Free },
    }, false, 1);
    const Eigen::Affine3d middle(curve.Transform(0.5f, true));
    check(middle.translation().isApprox(Eigen::Vector3d(2, 3, 0), 1e-5),
          "cubic did not pass through its midpoint");
    check(middle.linear().isIdentity(1e-5), "unexpected midpoint heading");
    check(curve.Transform(3, true).isApprox(curve.Transform(1, true)), "open path did not clamp");

    SceneMotionPath closed({
        Point { .position = { 0, 0, 0 } }, Point { .position = { 1, 0, 0 } },
        Point { .position = { 1, 1, 1 } }, Point { .position = { 0, 1, 0 } },
    }, true, 1);
    check(closed.Transform(-0.25f, true).isApprox(closed.Transform(0.75f, true)),
          "negative progress did not wrap");
    check(closed.Transform(0.4f, true).col(2).isApprox(Eigen::Vector4d::UnitZ()),
          "height along a path tilted the follower");
    check(closed.Transform(0.4f, false).topLeftCorner<3, 3>().isIdentity(),
          "disabled path alignment changed the local basis");
}

void TestDeformedSurface() {
    ParseContext context {};
    context.scene = std::make_shared<Scene>();
    auto& scene = *context.scene;
    SceneNode path, image;
    path.ID() = 1;
    image.ID() = 2;
    path.SetTranslate({ 10, 20, 30 });
    image.SetTranslate({ 0, 1, 0 });
    scene.SetLayerNode(1, &path);
    scene.SetLayerNode(2, &image);
    auto& owner = scene.EnsureSceneObject(2);
    owner.SetKind(SceneObjectKind::Image);
    LoadMotionPath(context, nlohmann::json::parse(R"({
        "id":1,"path":{"points":[{"mode":3,"position":"0 0 0"},
                                  {"mode":3,"position":"0.5 0 0"}]}
    })"));
    LoadPathDeformation(context, nlohmann::json::parse(R"({
        "id":2,"pathdeform":true,"pathdeformsource":1,"pathdeformwidth":0.15,
        "pathdeformlength":1,"pathdeformprogress":{"value":0}
    })"));
    const auto& binding = owner.Path().deformation;
    check(binding && binding->path && binding->progress == 0, "missing path surface");
    const std::array<float, 2> size { 4096, 4096 };
    SceneMesh mesh;
    check(binding->path->BuildStrip(mesh, *binding, size), "strip generation failed");
    check(mesh.Dynamic() && mesh.LogicalIndexCount() == 6, "unexpected strip topology");
    check(mesh.BoundsMin().isApprox(Eigen::Vector3f(0, -0.075f, 0)) &&
          mesh.BoundsMax().isApprox(Eigen::Vector3f(0.5f, 0.075f, 0)),
          "texture dimensions leaked into path-local coordinates");
    const auto first_u = [&]() {
        const auto& v = mesh.GetVertexArray(0);
        const auto offset = v.GetAttrOffsetMap().at(v.Attributes()[1].name).offset;
        return v.Data()[offset / sizeof(float)];
    };
    check(first_u() == 0, "deformation did not start at the texture origin");
    SceneMesh publisher;
    publisher.ChangeMeshDataFrom(mesh);
    const auto revision = mesh.DataRevision();
    binding->progress = 1;
    check(binding->path->BuildStrip(mesh, *binding, size) && first_u() == 0.5f,
          "scrolling surface did not clip the texture at the path end");
    check(publisher.DataRevision() == mesh.DataRevision() && revision != mesh.DataRevision(),
          "unchanged strip topology replaced its shared vertex storage");
    check(publisher.GetIndexArray(0).Data() == mesh.GetIndexArray(0).Data(),
          "scrolling rebuilt unchanged indices");
    WPShaderValueUpdater updater(&scene);
    const auto model = updater.ResolveModelTransformForProjection(&image, nullptr, false);
    check(model.col(3).head<3>().isApprox(Eigen::Vector3d(10, 21, 30)),
          "surface did not inherit the path transform and layer offset exactly once");
}

void TestStripIntervals() {
    using Point = SceneMotionPath::Point;
    using Mode = SceneMotionPath::Mode;
    const std::array<float, 2> size { 1024, 1024 };
    ScenePathDeformation strip { .width = 0.2f, .length = 1.0f };
    SceneMesh mesh;
    SceneMotionPath empty({ Point {}, Point {} }, false, 1);
    check(!empty.HasLength() && !empty.BuildStrip(mesh, strip, size),
          "a coincident path was accepted as a surface");
    const std::vector<Point> square {
        { .position = { 0, 0, 0 }, .mode = Mode::Linear },
        { .position = { 1, 0, 0 }, .mode = Mode::Linear },
        { .position = { 1, 1, 0 }, .mode = Mode::Linear },
        { .position = { 0, 1, 0 }, .mode = Mode::Linear },
    };
    SceneMotionPath closed(square, true, 1);
    for (float progress : { 0.f, 0.125f, 0.25f, 0.9f, 1.f }) {
        strip.progress = progress;
        check(closed.BuildStrip(mesh, strip, size), "failed to span a path seam");
        const auto& vertices = mesh.GetVertexArray(0);
        const auto offset = vertices.GetAttrOffsetMap().at(vertices.Attributes()[1].name).offset;
        float last = 0.f;
        for (size_t i = 0; i < vertices.VertexCount(); ++i) {
            const auto u = vertices.Data()[i * vertices.OneSize() + offset / sizeof(float)];
            check(u >= last && u <= 1.f, "UV order reversed at a seam");
            last = u;
        }
        check(last == 1.f, "closed path lost the end of the texture");
        const auto& indices = mesh.GetIndexArray(0);
        for (size_t i = 0; i < indices.DataCount(); ++i)
            check(indices.Data()[i] < vertices.VertexCount(), "strip index outside vertex stream");
    }
    SceneMotionPath open(square, false, 1);
    strip.align_start = strip.align_end = false;
    for (float progress : { 0.f, 1.f }) {
        strip.progress = progress;
        check(open.BuildStrip(mesh, strip, size) && mesh.LogicalIndexCount() == 6,
              "fully clipped window left a stale strip");
        check((mesh.BoundsMax() - mesh.BoundsMin()).norm() <= strip.width + 1e-5f,
              "fully clipped surface still covers the path");
    }
}

void TestCalendarTimeline() {
    const auto source = nlohmann::json::parse(R"json({
        "animation":{
            "c0":[{"frame":0,"value":0},{"frame":12,"value":1}],
            "options":{"mode":"timeofday","length":24,"fps":30,"wraploop":true}
        }
    })json");
    WPPropertyAnimationDefinition timeline;
    const auto type = WPDynamicValue::Type::Double;
    check(ParsePropertyAnimationDefinition(source, type, timeline), "calendar timeline parse");
    WPPropertyAnimationState state;
    InitializePropertyAnimationState(timeline, state, 0.75);
    const auto value = [&]() {
        const auto result = EvaluatePropertyAnimation(timeline, state, WPDynamicValue(0.0), type);
        double sample = -1.0;
        check(result && result->tryGet(&sample), "calendar value missing");
        return sample;
    };
    check(state.frame == 18 && value() == 0.5, "clock did not wrap between evening and midnight");
    AdvancePropertyAnimationState(timeline, state, 120.0, 0.75);
    check(value() == 0.5 && state.playing, "elapsed play time changed a fixed clock");
    timeline.events = { { 0, "midnight" }, { 12, "noon" } };
    std::vector<WPPropertyAnimationTrigger> triggers;
    AdvancePropertyAnimationState(timeline, state, 0.01, 0.0, &triggers);
    check(value() == 0 && triggers.size() == 1 && triggers.front().event_index == 0,
          "crossing midnight ran the daytime markers");
    AdvancePropertyAnimationState(timeline, state, 0.01, 0.5);
    check(value() == 1 && state.playing, "noon sample did not follow the clock");
}

void TestTimelineMarkers() {
    WPPropertyAnimationDefinition timeline;
    timeline.channel_count = 1;
    timeline.channels[0].keyframes.push_back({});
    timeline.events = { { 0, "start" }, { 2, "first" }, { 7, "second" }, { 10, "end" } };
    timeline.fps = timeline.frame_count = 10;
    timeline.mode = WPPropertyAnimationMode::Loop;
    timeline.start_paused = true;
    WPPropertyAnimationState state { .animation_id = 13 };
    InitializePropertyAnimationState(timeline, state, 0.0);
    const auto advance = [&](double dt, std::vector<size_t> expected) {
        std::vector<WPPropertyAnimationTrigger> triggers;
        AdvancePropertyAnimationState(timeline, state, dt, 0.0, &triggers);
        std::vector<size_t> actual;
        for (const auto& trigger : triggers) {
            check(trigger.animation_id == 13, "event routed to a different timeline");
            actual.push_back(trigger.event_index);
        }
        check(actual == expected, "unexpected timeline event order or count");
    };
    advance(1, {});
    state.playing = true;
    advance(0.7, { 0, 1, 2 });
    advance(0.3, { 3, 0 });
    advance(0.2, { 1 });
    state.rate = -1.0;
    advance(0.2, { 0, 3 });
    advance(0.3, { 2 });
    advance(0.1, {});
    timeline.mode = WPPropertyAnimationMode::Mirror;
    InitializePropertyAnimationState(timeline, state, 0.0);
    state.playing = true;
    advance(1.2, { 0, 1, 2, 3 });
    advance(0.2, { 2 });
    advance(0.8, { 1, 0, 1 });
    check(state.frame == 2 && !state.reflected, "mirror did not resume forward motion");
    advance(0.8, { 2, 3 });
    check(state.frame == 10 && state.reflected, "mirror missed the exact upper endpoint");
    advance(1.0, { 2, 1, 0 });
    check(state.frame == 0 && !state.reflected, "mirror missed the exact lower endpoint");
    state.rate = -1.0;
    advance(0.3, { 1 });
    check(state.frame == 3 && state.reflected, "reverse playback at zero did not reflect");
    advance(0.7, { 2, 3 });
    state.rate = 1.0;
    advance(0.3, { 2 });
    check(state.frame == 7 && state.reflected, "rate change duplicated the turn marker");
    advance(3.0, { 1, 0, 1, 2, 3, 2, 1, 0, 1 });
    check(state.frame == 3 && !state.reflected, "skipped turns lost the final direction");

    timeline.mode = WPPropertyAnimationMode::Single;
    InitializePropertyAnimationState(timeline, state, 0.0);
    state.playing = true;
    advance(1.0, { 0, 1, 2, 3 });
    check(!state.playing && state.frame == 10, "single playback stopped one tick late");
    state.playing = true;
    state.rate = -1.0;
    advance(1.0, { 2, 1, 0 });
    check(!state.playing && state.frame == 0, "reverse playback stopped one tick late");
}

void TestPathTimeline() {
    SceneNode source, follower, child;
    source.ID() = 1;
    follower.ID() = 2;
    child.ID() = 3;
    source.SetTranslate({ 10, 20, 0 });
    child.SetTranslate({ 0, 1, 0 });
    ParseContext context {};
    context.scene = std::make_shared<Scene>();
    auto& scene = *context.scene;
    scene.SetLayerNode(1, &source);
    scene.SetLayerNode(2, &follower);
    scene.SetLayerNode(3, &child);
    scene.SetLayerParentBinding(3, 2, "");
    WPShaderValueUpdater updater(&scene);

    // A follower can precede its source. The two segments have different lengths
    // and meet at a right angle, so a midpoint based on segment index would fail.
    auto config = nlohmann::json::parse(R"json({
        "objects": [
            {"id":2, "name":"follower", "pathsource":1, "pathalign":true, "pathfollow":true,
             "pathprogress":{"value":0, "animation":{
                "c0":[{"frame":0,"value":0},{"frame":10,"value":1}],
                "options":{"name":"Run","fps":10,"length":10,"mode":"single","events":[
                    {"name":"middle","frame":5},{"name":"begin","frame":0},
                    {"name":"end","frame":10}]}}}},
            {"id":1, "name":"path", "path":{"points":[
                {"mode":3,"position":"0 0 0"}, {"mode":3,"position":"3 0 0"},
                {"mode":3,"position":"3 7 0"}]}}
        ]
    })json");
    config["objects"][0]["pathprogress"]["script"] = R"(
        export function animationEvent(event, value) {
            if (event.name === 'begin') thisLayer.origin = new Vec3(1, 0, 0);
            if (event.name === 'middle') thisLayer.origin = new Vec3(thisLayer.origin.x, 0, 2);
            if (event.name === 'end') {
                const clock = thisLayer.getAnimation('Run');
                if (clock.isPlaying()) return -1;
                clock.rate = -1;
                clock.play();
                return value * 0.25;
            }
        }
    )";
    LoadMotionPath(context, config["objects"][1]);
    RegisterSceneScripts(context, config);
    check(scene.scriptRegistrations.size() == 1 && scene.propertyAnimationRegistrations.size() == 1,
          "missing path timeline or script");
    WPSceneScriptHost host(&scene, 640, 360);
    check(host.RegisterPropertyAnimation(scene.propertyAnimationRegistrations.front()),
          "timeline registration failed");
    check(host.RegisterPropertyScript(scene.scriptRegistrations.front()), "script registration failed");
    host.Initialize();
    host.FrameBegin(0.5);
    const auto position = [&](SceneNode& node) -> Eigen::Vector3d {
        return updater.ResolveModelTransformForProjection(&node, nullptr, false).block<3, 1>(0, 3);
    };
    check(position(follower).isApprox(Eigen::Vector3d(13, 23, 2), 1e-6),
          "follower lost path distance, heading, or event-driven local offset");
    check(position(child).isApprox(Eigen::Vector3d(12, 23, 2), 1e-6),
          "child transform did not inherit the sampled path");
    check(follower.Translate() == Eigen::Vector3f(1, 0, 2), "path modified the authored transform");
    host.FrameBegin(0.5);
    check(scene.FindSceneObject(2)->Path().progress == 0.25f, "terminal event result was ignored");
    host.FrameBegin(0.25);
    check(scene.FindSceneObject(2)->Path().progress == 0.75f, "reversing reset the terminal pose");
    scene.SetLayerParentBinding(1, 2, "");
    check(position(follower).isApprox(Eigen::Vector3d(1, 0, 2)),
          "cyclic path binding changed the local transform");
}
} // namespace

int main() {
    TestCurve();
    TestDeformedSurface();
    TestStripIntervals();
    TestCalendarTimeline();
    TestTimelineMarkers();
    TestPathTimeline();
}
