#pragma once
// Internal surface shared between the WPSceneScriptHost translation units. The script host is
// being split into cohesive files, and everything here is the state those units exchange: the
// Opaque runtime-state struct and the record types it owns. This header is deliberately not
// part of the public include tree.

#include <array>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "Core/Literals.hpp"
#include "Scene/SceneTexture.h"
#include "Scene/SceneResidency.h"
#include "WPDynamicValue.hpp"
#include "WPPropertyAnimation.hpp"
#include "WPSceneScriptHost.hpp"
#include "WPSceneScriptMedia.hpp"
#include "WPUserProperties.hpp"

extern "C" {
#include "quickjs.h"
}

namespace wallpaper
{

class Scene;
class SceneNode;

struct SceneRegistrationRange {
    std::size_t binding_start { 0 };
    std::size_t binding_end { std::numeric_limits<std::size_t>::max() };
    std::size_t animation_start { 0 };
    std::size_t animation_end { std::numeric_limits<std::size_t>::max() };
    std::size_t script_start { 0 };
    std::size_t script_end { std::numeric_limits<std::size_t>::max() };
};

struct TextureAnimationState {
    std::shared_ptr<SpritePlayback> shared;
    std::shared_ptr<SpritePlayback> playback;

    // Mutation separates this owner from the shared texture clock at its current
    // phase. Keep the shared clock alive so join observes its live state, not the
    // initial metadata or the detached owner's stopped position.
    void Detach() {
        if (playback == shared) playback = std::make_shared<SpritePlayback>(*shared);
    }
};

struct AnimationLayerRuntimeState {
    double               last_time { 0.0 };
    bool                 seen { false };
    std::vector<JSValue> ended_callbacks;
};

struct VideoTextureCallback {
    JSValue callback { JS_UNDEFINED };
    // Registration starts at the currently published serial, excluding earlier completions.
    // Each listener retains its own cursor so adding one cannot replay an event to older listeners.
    std::unordered_map<std::string, uint64_t> completion_serials;
};

struct PropertyAnimationInstance {
    WPSceneScriptRegistration registration;
    uint32_t                  animation_id { 0 };
    WPPropertyAnimationState  state;
};

struct ScriptInstance {
    uint32_t                  instance_id { 0 };
    WPSceneScriptRegistration registration;
    WPDynamicValue            current_value;
    JSValue                   script_properties { JS_UNDEFINED };
    JSValue                   exports { JS_UNDEFINED };
    JSValue                   init_fn { JS_UNDEFINED };
    JSValue                   update_fn { JS_UNDEFINED };
    JSValue                   apply_user_properties_fn { JS_UNDEFINED };
    JSValue                   apply_general_settings_fn { JS_UNDEFINED };
    JSValue                   cursor_enter_fn { JS_UNDEFINED };
    JSValue                   cursor_leave_fn { JS_UNDEFINED };
    JSValue                   cursor_move_fn { JS_UNDEFINED };
    JSValue                   cursor_down_fn { JS_UNDEFINED };
    JSValue                   cursor_up_fn { JS_UNDEFINED };
    JSValue                   cursor_click_fn { JS_UNDEFINED };
    JSValue                   media_thumbnail_changed_fn { JS_UNDEFINED };
    JSValue                   media_properties_changed_fn { JS_UNDEFINED };
    JSValue                   media_playback_changed_fn { JS_UNDEFINED };
    JSValue                   destroy_fn { JS_UNDEFINED };
    JSValue                   resize_screen_fn { JS_UNDEFINED };
    bool                      initialized { false };
    std::unique_ptr<std::string> last_update_error;
};

struct ScriptTimer {
    uint64_t id { 0 };
    uint32_t owner_instance_id { 0 };
    double   remaining_ms { 0.0 };
    double   interval_ms { 0.0 };
    bool     repeat { false };
    JSValue  callback { JS_UNDEFINED };
};

struct AudioBufferBinding {
    uint32_t resolution { 0 };
    JSValue  object { JS_UNDEFINED };
    JSValue  left { JS_UNDEFINED };
    JSValue  right { JS_UNDEFINED };
    JSValue  average { JS_UNDEFINED };
};

constexpr size_t kExternalAudioSampleCount        = 128;
constexpr size_t kSceneAudioChannelBandCount      = 64;
constexpr size_t kSceneAudioEnvelopeGroupCount    = 16;
constexpr size_t kSceneAudioBandsPerEnvelope      = 8;
constexpr float  kSceneAudioSignalThreshold       = 0.0001f;
constexpr float  kSceneAudioEnvelopeFloor         = 0.001f;
constexpr float  kSceneAudioGlobalEnvelopeRatio   = 0.333f;
constexpr float  kSceneAudioEnvelopeAttackRate    = 1.0f;
constexpr float  kSceneAudioEnvelopeReleaseRate   = -0.5f;
constexpr float  kSceneAudioTemporalSmoothingRate = 20.0f;
constexpr float  kSceneAudioSlewRate              = 40.0f;

template<size_t Bands>
struct AudioSpectrumBands {
    std::array<float, Bands> left {};
    std::array<float, Bands> right {};
    std::array<float, Bands> average {};

    SceneAudioSpectrum view() const { return { left, right, average }; }
};

struct ExternalAudioSpectrumCache {
    AudioSpectrumBands<16> bands16;
    AudioSpectrumBands<32> bands32;
    AudioSpectrumBands<64> bands64;

    SceneAudioSpectrum get(uint32_t resolution) const {
        switch (resolution) {
        case 16: return bands16.view();
        case 32: return bands32.view();
        case 64: return bands64.view();
        default: return {};
        }
    }
};

struct ExternalSceneAudioState {
    bool has_snapshot { false };
    std::array<float, kExternalAudioSampleCount> latest_raw {};
    std::array<float, kSceneAudioEnvelopeGroupCount> envelope {};
    std::array<float, kExternalAudioSampleCount> smoothed {};
    std::array<float, kExternalAudioSampleCount> previous_output {};
    ExternalAudioSpectrumCache cache;
};

struct RuntimeState {
    JSRuntime* runtime { nullptr };
    JSContext* context { nullptr };
};

enum class SceneScriptExecutionPhase { Callback, GlobalEvaluation, Update };

struct WPSceneScriptHost::Opaque {
    Scene*                                       scene { nullptr };
    RuntimeState                                 runtime;
    JSValue                                      shared { JS_UNDEFINED };
    JSValue                                      engine_base { JS_UNDEFINED };
    JSValue                                      console { JS_UNDEFINED };
    JSValue                                      input { JS_UNDEFINED };
    JSValue                                      general_settings_object { JS_UNDEFINED };
    JSValue                                      scene_object { JS_UNDEFINED };
    JSValue                                      native_bridge { JS_UNDEFINED };
    JSValue                                      binding_factory { JS_UNDEFINED };
    JSValue                                      user_properties_object { JS_UNDEFINED };
    JSClassID                                    model_data_class { JS_INVALID_CLASS_ID };
    JSClassID                                    material_object_class { JS_INVALID_CLASS_ID };
    SceneScriptExecutionPhase                    execution_phase { SceneScriptExecutionPhase::Callback };
    uint32_t                                     next_instance_id { 1 };
    uint32_t                                     next_property_animation_id { 1 };
    uint64_t                                     next_timer_id { 1 };
    double                                       runtime_seconds { 0.0 };
    bool                                         initialized { false };
    bool                                         initializing { false };
    bool                                         applying_user_properties { false };
    std::vector<WPSceneScriptRegistration>       property_bindings;
    std::vector<PropertyAnimationInstance>       property_animations;
    // A callback may create more scripted owners while a host dispatch is traversing this
    // registry. Appending must preserve both the active iterator and every instance address;
    // owner destruction is drained separately before frame dispatch begins.
    std::list<std::unique_ptr<ScriptInstance>>   instances;
    // Bootstrap may instantiate the same authored source for many different owners.
    // Retain only compiled programs for that batch, never exports or mutable closures.
    // Initialize releases these references after property/media dispatch; live functions
    // keep their bytecode, and later dynamically created sources cannot grow this table.
    std::unordered_map<std::string, JSValue>     initial_script_programs;
    std::vector<ScriptTimer>                     timers;
    std::vector<AudioBufferBinding>              audio_buffers;
    ExternalSceneAudioState                      external_audio;
    std::vector<int32_t>                         pending_destroy_layer_ids;
    std::unordered_set<uint32_t>                 pending_model_refresh_tokens;
    UserPropertyMap                              user_properties;
    UserPropertyMap                              dispatched_user_properties;
    std::unordered_set<std::string>              user_property_names;
    std::unordered_map<std::string, std::string> general_settings;
    std::unordered_map<std::string, std::string> dispatched_general_settings;
    std::unordered_set<std::string>              general_setting_names;
    nlohmann::json                               local_storage_global { nlohmann::json::object() };
    nlohmann::json                               local_storage_screen { nlohmann::json::object() };
    std::unordered_map<SceneNode*, std::unordered_map<usize, TextureAnimationState>> texture_states;
    std::unordered_map<SceneNode*, std::unordered_map<usize, AnimationLayerRuntimeState>>
                                 animation_layer_states;
    std::unordered_map<SceneNode*, std::vector<VideoTextureCallback>> video_texture_callbacks;
    WPSceneScriptMediaState      media_state;
    WPSceneScriptMediaState      dispatched_media_state;
    std::unordered_set<uint32_t> hovered_instances;
    std::unordered_set<uint32_t> pressed_instances;
    // Layers whose script-driven color routing has already been reported. Animated colors change
    // every frame, so only the first application per layer is logged.
    std::unordered_set<int32_t>  color_apply_reported_layers;
    std::vector<SceneRegistrationRange> pending_scene_registration_ranges;
    // Physical output extent, supplied at host construction and updated by resize events.
    // Screen coordinates use this size; the authored canvas remains in scene-space units.
    std::array<int32_t, 2> screen_size { 0, 0 };
    // Diagnostic aid: instance id of the script update currently executing (0 outside updates).
    uint32_t current_running_instance { 0 };
};

// Layer creation can instantiate another script inside an executing callback. Restore the
// caller's phase on every return/exception instead of using the update diagnostic's instance id
// as an execution gate; global evaluation and nested init are distinct invocation contexts.
class ScopedSceneScriptPhase {
public:
    ScopedSceneScriptPhase(WPSceneScriptHost::Opaque& opaque, SceneScriptExecutionPhase phase)
        : m_opaque(opaque), m_previous(opaque.execution_phase) { opaque.execution_phase = phase; }
    ~ScopedSceneScriptPhase() { m_opaque.execution_phase = m_previous; }
    ScopedSceneScriptPhase(const ScopedSceneScriptPhase&) = delete;
    ScopedSceneScriptPhase& operator=(const ScopedSceneScriptPhase&) = delete;

private:
    WPSceneScriptHost::Opaque& m_opaque;
    SceneScriptExecutionPhase m_previous;
};

void RegisterSceneModelDataBindings(WPSceneScriptHost::Opaque& opaque);
void RegisterSceneMaterialObjectBindings(WPSceneScriptHost::Opaque& opaque);
void ProcessPendingSceneModelRefresh(WPSceneScriptHost::Opaque& opaque);
void FreeScriptInstance(JSContext* context, ScriptInstance& instance);
void ResortSceneLayerTree(const WPSceneScriptHost::Opaque& opaque);
std::optional<std::string> ResolveSceneScriptAssetFile(const Scene* scene, JSContext* context,
                                                       JSValueConst value);

// Dynamic layer retirement uses the Scene-owned reference census shared with texture selection.
void QueueLayerResourceRelease(Scene& scene, int32_t layer_id,
                               const LayerResidencyResources& resources,
                               const LayerResidencyResources& retained, const char* reason);

// Defined in WPSceneScriptHost.cpp: the registration and node-resolution helpers the
// residency unit calls back into.
SceneNode*             FindNodeById(WPSceneScriptHost::Opaque* opaque, int32_t node_id);
SceneRegistrationRange CaptureSceneRegistrationRange(WPSceneScriptHost::Opaque* opaque);
bool SceneRegistrationRangeHasNewEntries(WPSceneScriptHost::Opaque* opaque,
                                         const SceneRegistrationRange& range);
void RegisterSceneRegistrationRange(WPSceneScriptHost::Opaque* opaque,
                                    const SceneRegistrationRange& range);
void EnsureTextureAnimationStatesForNode(WPSceneScriptHost::Opaque* opaque, SceneNode* node);

} // namespace wallpaper
