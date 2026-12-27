#include "WPPuppet.hpp"

#include <array>
#include <cassert>

using namespace wallpaper;

int main() {
    auto puppet = std::make_shared<WPPuppet>();
    puppet->bones.resize(1);
    auto& clip = puppet->anims.emplace_back();
    clip.id     = 1;
    clip.mode   = WPPuppet::PlayMode::Single;
    clip.fps    = 2.0;
    clip.length = 3;
    auto& track = clip.bframes_array.emplace_back();
    for (float x : { 8.0f, 4.0f, 0.0f, 0.0f }) {
        auto& frame    = track.frames.emplace_back();
        frame.position = Eigen::Vector3f(x, 0.0f, 0.0f);
        frame.scale    = Eigen::Vector3f::Constant(1.0f - x / 32.0f);
        frame.angle.setZero();
    }
    puppet->prepared();

    WPPuppetLayer layer(puppet);
    std::array layers { WPPuppetLayer::AnimationLayer {
        .id = clip.id, .name = "Intro", .additive = true } };
    layer.prepared(layers);
    auto* state = layer.AnimationLayerState(0);
    assert(state && state->playing && state->name == "Intro");
    const auto pose = layer.genFrame(0.5).front();
    assert(pose.translation().x() == 4.0f);
    assert(pose.linear()(0, 0) == 0.875f);
    assert(layer.genFrame(2.0).front().matrix().isIdentity());
    assert(!state->playing && state->pending_ended_callback);
    state->pending_ended_callback = false;
    layer.updateInterpolation(1.0);
    assert(!state->pending_ended_callback);

    // Bounds sampling and script-driven poses can prepare a stopped layer at a specific time.
    layers[0].cur_time = 0.25;
    layers[0].playing  = false;
    layer.prepared(layers);
    assert(layer.genFrame(1.0).front().translation().x() == 6.0f);
    state = layer.AnimationLayerState(0);
    assert(!state->playing && state->cur_time == 0.25);
    state->playing = true;
    assert(layer.genFrame(0.25).front().translation().x() == 4.0f);
}
