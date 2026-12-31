#include "WPSceneScriptHost.hpp"
#include "WPSceneScriptHostShared.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <iomanip>
#include <memory>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_set>
#include <unordered_map>
#include <utility>

#include <nlohmann/json.hpp>

#include "Core/Determinism.hpp"
#include "Scene/Scene.h"
#include "Scene/include/Scene/SceneImageEffectLayer.h"
#include "Scene/include/Scene/ImageCard.hpp"
#include "Scene/include/Scene/SceneMaterial.h"
#include "Scene/include/Scene/SceneMesh.h"
#include "Scene/include/Scene/SceneNode.h"
#include "Scene/include/Scene/SceneTextPrimitive.h"
#include "Audio/SoundManager.h"
#include "Fs/VFS.h"
#include "Particle/ParticleSystem.h"
#include "SpecTexs.hpp"
#include "Utils/Logging.h"
#include "WPJson.hpp"
#include "WPDynamicValue.hpp"
#include "WPImageAlignment.hpp"
#include "WPSceneParser.hpp"
#include "WPSceneScriptMedia.hpp"
#include "WPScriptMat3.hpp"
#include "WPScriptMat4.hpp"
#include "WPScriptSource.hpp"
#include "WPScriptVectors.hpp"
#include "WPSyntheticImageParser.hpp"
#include "WPShaderValueUpdater.hpp"
#include "WPNodeTransformResolver.hpp"
#include "WPTextLayer.hpp"

extern "C" {
#include "quickjs.h"
}

namespace wallpaper
{


namespace
{


struct CursorPositionState {
    double screen_x { 0.0 };
    double screen_y { 0.0 };
    double world_x { 0.0 };
    double world_y { 0.0 };
    double world_z { 0.0 };
    // Clip-space cursor position for perspective scenes: layer hit tests project quad corners
    // through the shared view camera, so the cursor must be compared in the same space.
    double ndc_x { 0.0 };
    double ndc_y { 0.0 };
    bool   perspective { false };
};

template<size_t Bands>
void PoolAudioBands(const AudioSpectrumBands<2 * Bands>& source, AudioSpectrumBands<Bands>& dest) {
    for (size_t i = 0; i < Bands; ++i) {
        dest.left[i] = std::max(source.left[2 * i], source.left[2 * i + 1]);
        dest.right[i] = std::max(source.right[2 * i], source.right[2 * i + 1]);
        dest.average[i] = std::max(source.average[2 * i], source.average[2 * i + 1]);
    }
}

float SanitizeExternalSpectrumValue(float value) {
    if (! std::isfinite(value) || value <= 0.0f) return 0.0f;
    return value;
}

void UpdateAudioSpectrum(ExternalAudioSpectrumCache& cache,
                         const std::array<float, kExternalAudioSampleCount>& samples) {
    // Average before pooling. Peaks in different left and right bins
    // must not be combined into a single, stronger stereo peak.
    auto& full = cache.bands64;
    for (size_t i = 0; i < full.left.size(); ++i) {
        full.left[i] = samples[i];
        full.right[i] = samples[i + kSceneAudioChannelBandCount];
        full.average[i] = (full.left[i] + full.right[i]) * 0.5f;
    }
    PoolAudioBands(full, cache.bands32);
    PoolAudioBands(cache.bands32, cache.bands16);
}

void StoreExternalSceneAudioSnapshot(ExternalSceneAudioState* state,
                                     const std::vector<float>& samples) {
    if (state == nullptr) return;
    if (samples.size() != kExternalAudioSampleCount) {
        state->has_snapshot = false;
        state->cache        = {};
        return;
    }

    for (size_t index = 0; index < samples.size(); index++)
        state->latest_raw[index] = SanitizeExternalSpectrumValue(samples[index]);
    state->has_snapshot = true;
}

void AdvanceExternalSceneAudio(ExternalSceneAudioState* state, double frame_time) {
    if (state == nullptr || ! state->has_snapshot) return;

    /*
     * Scene audio has one source: the desktop capture snapshot. Wallpaper decoder PCM is never
     * mixed in. Once per render frame, before SceneScript buffers and shader uniforms are updated:
     *
     *   1. Find a peak for every contiguous group of eight bands across Left64 + Right64.
     *   2. Keep sixteen asymmetric attack/release envelopes, with one third of the frame-global
     *      peak acting as the minimum target for every group.
     *   3. Normalize each band by its group envelope, apply a 20 Hz temporal filter, then limit
     *      the published band's rise and fall to 40 units per second.
     *
     * The input snapshot is retained separately from the filtered state so a capture callback
     * can stay slower than the Scene render cadence.
     */
    std::array<float, kSceneAudioEnvelopeGroupCount> group_peak {};
    float                                             global_peak = 0.0f;
    for (size_t group = 0; group < group_peak.size(); group++) {
        const size_t begin = group * kSceneAudioBandsPerEnvelope;
        const size_t end   = begin + kSceneAudioBandsPerEnvelope;
        for (size_t index = begin; index < end; index++)
            group_peak[group] = std::max(group_peak[group], state->latest_raw[index]);
        global_peak = std::max(global_peak, group_peak[group]);
    }

    const float delta_time = static_cast<float>(std::max(0.0, frame_time));
    const bool  signal_active = global_peak >= kSceneAudioSignalThreshold;

    // Initialize all group envelopes together on the first audible frame. This avoids a
    // cold-start amplification spike before the asymmetric envelope tracker has settled.
    if (signal_active && state->envelope.front() <= kSceneAudioSignalThreshold)
        state->envelope.fill(1.0f);

    const float global_floor = global_peak * kSceneAudioGlobalEnvelopeRatio;
    const float envelope_step_time = std::min(1.0f, delta_time);
    for (size_t group = 0; group < group_peak.size(); group++) {
        const float target   = std::max(group_peak[group], global_floor);
        const float distance = target - state->envelope[group];
        if (std::abs(distance) <= kSceneAudioSignalThreshold) {
            state->envelope[group] = target;
            continue;
        }

        const float step = std::min(envelope_step_time, std::abs(distance));
        state->envelope[group] +=
            step * (distance > 0.0f ? kSceneAudioEnvelopeAttackRate
                                    : kSceneAudioEnvelopeReleaseRate);
    }

    if (! signal_active) {
        // Scene audio output becomes zero below the signal threshold without consuming the
        // temporal-filter or slew states; those states resume from their prior values when audio
        // becomes active again.
        state->cache = {};
        return;
    }

    std::array<float, kSceneAudioEnvelopeGroupCount> reciprocal_envelope {};
    for (size_t group = 0; group < reciprocal_envelope.size(); group++)
        reciprocal_envelope[group] =
            1.0f / std::max(state->envelope[group], kSceneAudioEnvelopeFloor);

    const float smoothing_factor =
        std::min(1.0f, delta_time * kSceneAudioTemporalSmoothingRate);
    const float positive_slew_limit = std::min(1.0f, delta_time * kSceneAudioSlewRate);
    const float negative_slew_limit = std::max(-1.0f, delta_time * -kSceneAudioSlewRate);

    std::array<float, kExternalAudioSampleCount> output {};
    for (size_t index = 0; index < output.size(); index++) {
        const size_t group      = index / kSceneAudioBandsPerEnvelope;
        const float  normalized = state->latest_raw[index] * reciprocal_envelope[group];
        state->smoothed[index] +=
            (normalized - state->smoothed[index]) * smoothing_factor;

        const float output_delta = state->smoothed[index] - state->previous_output[index];
        output[index] = state->previous_output[index] +
                        std::clamp(output_delta, negative_slew_limit, positive_slew_limit);
    }

    state->previous_output = output;
    UpdateAudioSpectrum(state->cache, output);
}


enum class LocalStorageLocation;

struct LayerValueHint {
    WPDynamicValue::Type type { WPDynamicValue::Type::Null };
    bool                 supported { false };
};


int32_t    FindNodeId(const WPSceneScriptHost::Opaque* opaque, const SceneNode* node);
bool       ApplyLayerPropertyValue(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                                   std::string_view property_name, const WPDynamicValue& value);
void       UpdateJSNumericArray(JSContext* context, JSValueConst target,
                                const std::vector<float>& values);
JSValue    CreateJSFloat32Array(JSContext* context, const std::vector<float>& values);
bool       UpdateJSFloat32Array(JSContext* context, JSValueConst target,
                                std::span<const float> values);
void       UpdateAudioBufferBindings(WPSceneScriptHost::Opaque* opaque);
void       UpdatePropertyAnimations(WPSceneScriptHost::Opaque* opaque, double frame_time,
                                    double time_of_day);
CursorPositionState ComputeCursorPositionState(const WPSceneScriptHost::Opaque* opaque);
nlohmann::json*     ResolveLocalStorageBucket(WPSceneScriptHost::Opaque* opaque,
                                              LocalStorageLocation       location);
void UpdateGeneralSettingsObject(JSContext* context, JSValueConst target,
                                 const std::unordered_map<std::string, std::string>& settings,
                                 std::unordered_set<std::string>&                    known_names);
void FreeJSValue(JSContext* context, JSValue& value);
bool ApplyPropertyAnimationInstance(WPSceneScriptHost::Opaque* opaque,
                                    PropertyAnimationInstance& animation);
bool ApplyRegistrationValue(WPSceneScriptHost::Opaque*       opaque,
                            const WPSceneScriptRegistration& registration,
                            const WPDynamicValue&            value);
bool RunScriptInstanceInit(WPSceneScriptHost::Opaque* opaque, ScriptInstance& instance);
void ResortLayerTree(SceneNode* parent, const WPSceneScriptHost::Opaque* opaque);
std::optional<Eigen::Matrix4d> GetAttachmentWorldTransform(const WPSceneScriptHost::Opaque* opaque,
                                                           SceneNode*                       node,
                                                           const WPPuppet::Attachment& attachment);
std::string DescribeScriptInstance(const WPSceneScriptHost::Opaque* opaque, uint32_t instance_id);
std::string NormalizeLocaleToWallpaperLanguage(std::string locale_name);

LayerValueHint LayerValueType(std::string_view property_name) {
    if (property_name == "pathprogress" || property_name == "pathdeformprogress" ||
        property_name == "pathdeformlength" || property_name == "pathdeformwidth")
        return { WPDynamicValue::Type::Float, true };
    if (property_name == "pathfollow" || property_name == "pathalign")
        return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "visible") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "perspective") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "origin") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "angles") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "scale") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "parallaxDepth") return { WPDynamicValue::Type::Float2, true };
    if (property_name == "size") return { WPDynamicValue::Type::Float2, true };
    if (property_name == "text") return { WPDynamicValue::Type::String, true };
    if (property_name == "font") return { WPDynamicValue::Type::String, true };
    if (property_name == "color") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "colorn") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "rate") return { WPDynamicValue::Type::Float, true };
    if (property_name == "alpha") return { WPDynamicValue::Type::Float, true };
    if (property_name == "brightness") return { WPDynamicValue::Type::Float, true };
    if (property_name == "intensity") return { WPDynamicValue::Type::Float, true };
    if (property_name == "radius") return { WPDynamicValue::Type::Float, true };
    if (property_name == "backgroundcolor") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "backgroundbrightness") return { WPDynamicValue::Type::Float, true };
    if (property_name == "opaquebackground") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "copybackground") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "pointsize") return { WPDynamicValue::Type::Float, true };
    // The registered runtime accessor copies two floats; scripts and property animations must
    // retain both axes and their precision through value conversion.
    if (property_name == "padding") return { WPDynamicValue::Type::Float2, true };
    if (property_name == "horizontalalign") return { WPDynamicValue::Type::String, true };
    if (property_name == "verticalalign") return { WPDynamicValue::Type::String, true };
    if (property_name == "anchor") return { WPDynamicValue::Type::String, true };
    if (property_name == "limitrows") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "maxrows") return { WPDynamicValue::Type::Int32, true };
    if (property_name == "limitwidth") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "maxwidth") return { WPDynamicValue::Type::Float, true };
    return {};
}

LayerValueHint CameraLayerValueType(std::string_view property_name) {
    if (property_name == "visible") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "origin") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "angles") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "zoom") return { WPDynamicValue::Type::Float, true };
    if (property_name == "fov") return { WPDynamicValue::Type::Float, true };
    return {};
}

LayerValueHint AnimationLayerValueType(std::string_view property_name) {
    if (property_name == "visible") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "rate") return { WPDynamicValue::Type::Float, true };
    if (property_name == "blend") return { WPDynamicValue::Type::Float, true };
    return {};
}

LayerValueHint EffectValueType(std::string_view property_name) {
    if (property_name == "visible") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "name") return { WPDynamicValue::Type::String, true };
    return {};
}

LayerValueHint SoundValueType(std::string_view property_name) {
    // Sound-layer user bindings currently expose only the stream gain. Playback commands remain
    // script methods because they mutate channel state rather than a scalar project property.
    if (property_name == "volume") return { WPDynamicValue::Type::Float, true };
    return {};
}

bool IsParticleColorProperty(std::string_view property_name) {
    return property_name == "colorn" || property_name == "color";
}

bool IsParticleAlphaProperty(std::string_view property_name) {
    return property_name == "alpha";
}

bool IsParticleSizeProperty(std::string_view property_name) {
    return property_name == "size";
}

bool IsParticleRateProperty(std::string_view property_name) {
    // Nested particle scripts are registered as layer targets with the authored override name.
    // Keeping the name plain `rate` lets the existing script/user-property dispatcher stay shared
    // while ApplyParticlePropertyValue() routes it to ParticleSubSystem instead of image layers.
    return property_name == "rate";
}

std::optional<std::array<float, 3>> NormalizeParticleColorValue(
    std::string_view property_name, const WPDynamicValue& value) {
    std::array<float, 3> color {};
    if (!value.tryGet(&color)) return std::nullopt;

    if (property_name == "color") {
        const bool authored_as_byte_color = std::any_of(
            color.begin(), color.end(), [](float channel) { return std::abs(channel) > 1.0f; });
        if (authored_as_byte_color) {
            // Wallpaper particle `instanceoverride.color` is the byte-color variant consumed by
            // genOverrideInitOp(), while `instanceoverride.colorn` is already normalized. User
            // color pickers usually send normalized values, so only scale the byte-style payloads.
            for (auto& channel : color) channel /= 255.0f;
        }
    }

    return color;
}

std::optional<float> NormalizeParticleSizeValue(const WPDynamicValue& value) {
    float size = 0.0f;
    if (!value.tryGet(&size) || !std::isfinite(size)) return std::nullopt;
    return size;
}

std::optional<float> NormalizeParticleAlphaValue(const WPDynamicValue& value) {
    float alpha = 0.0f;
    if (!value.tryGet(&alpha) || !std::isfinite(alpha)) return std::nullopt;
    return std::max(0.0f, alpha);
}

std::optional<float> NormalizeParticleRateValue(const WPDynamicValue& value) {
    float rate = 0.0f;
    if (!value.tryGet(&rate) || !std::isfinite(rate)) return std::nullopt;

    // Negative particle time would make lifetime decay and emitter timers run backward, which is
    // not a supported Wallpaper particle override. Clamp live script output to the same forward
    // clock domain used by property-animation rate setters elsewhere in the runtime.
    return std::max(0.0f, rate);
}

const char* TargetKindName(WPSceneScriptTargetKind target_kind) {
    switch (target_kind) {
    case WPSceneScriptTargetKind::Scene: return "scene";
    case WPSceneScriptTargetKind::Sound: return "sound";
    case WPSceneScriptTargetKind::Camera: return "camera";
    case WPSceneScriptTargetKind::Layer: return "layer";
    case WPSceneScriptTargetKind::AnimationLayer: return "animationLayer";
    case WPSceneScriptTargetKind::Effect: return "effect";
    case WPSceneScriptTargetKind::MaterialUniform: return "materialUniform";
    }
    return "layer";
}

LayerValueHint SceneValueType(std::string_view property_name) {
    if (property_name == "clearenabled") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "clearcolor") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "ambientcolor") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "skylightcolor") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "bloom") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "bloomstrength") return { WPDynamicValue::Type::Float, true };
    if (property_name == "bloomthreshold") return { WPDynamicValue::Type::Float, true };
    if (property_name == "bloomtint") return { WPDynamicValue::Type::Float3, true };
    if (property_name == "cameraparallax") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "cameraparallaxamount") return { WPDynamicValue::Type::Float, true };
    if (property_name == "cameraparallaxdelay") return { WPDynamicValue::Type::Float, true };
    if (property_name == "cameraparallaxmouseinfluence")
        return { WPDynamicValue::Type::Float, true };
    if (property_name == "camerashake") return { WPDynamicValue::Type::Boolean, true };
    if (property_name == "camerashakeamplitude") return { WPDynamicValue::Type::Float, true };
    if (property_name == "camerashakeroughness") return { WPDynamicValue::Type::Float, true };
    if (property_name == "camerashakespeed") return { WPDynamicValue::Type::Float, true };
    if (property_name == "zoom") return { WPDynamicValue::Type::Float, true };
    if (property_name == "fov") return { WPDynamicValue::Type::Float, true };
    if (property_name == "perspectiveoverridefov") return { WPDynamicValue::Type::Float, true };
    if (property_name == "nearz") return { WPDynamicValue::Type::Float, true };
    if (property_name == "farz") return { WPDynamicValue::Type::Float, true };
    return {};
}

std::string DescribeDynamicValueForLog(const WPDynamicValue& value) {
    std::ostringstream stream;
    switch (value.type()) {
    case WPDynamicValue::Type::Null: return "null";
    case WPDynamicValue::Type::Boolean: {
        bool boolean_value = false;
        value.tryGet(&boolean_value);
        return boolean_value ? "bool(true)" : "bool(false)";
    }
    case WPDynamicValue::Type::Int32: {
        int32_t int_value = 0;
        value.tryGet(&int_value);
        stream << "int(" << int_value << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::UInt32: {
        uint32_t uint_value = 0;
        value.tryGet(&uint_value);
        stream << "uint(" << uint_value << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::Float: {
        float float_value = 0.0f;
        value.tryGet(&float_value);
        stream << "float(" << float_value << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::Double: {
        double double_value = 0.0;
        value.tryGet(&double_value);
        stream << "double(" << double_value << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::String: {
        std::string string_value;
        value.tryGet(&string_value);
        stream << "string(\"" << string_value << "\")";
        return stream.str();
    }
    case WPDynamicValue::Type::FloatVector: {
        std::vector<float> vector_value;
        value.tryGet(&vector_value);
        stream << "floatvec(";
        for (size_t index = 0; index < vector_value.size(); index++) {
            if (index != 0) stream << ", ";
            stream << vector_value[index];
        }
        stream << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::Int3: {
        std::array<int32_t, 3> array_value {};
        value.tryGet(&array_value);
        stream << "int3(" << array_value[0] << ", " << array_value[1] << ", " << array_value[2]
               << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::Float2: {
        std::array<float, 2> array_value {};
        value.tryGet(&array_value);
        stream << "float2(" << array_value[0] << ", " << array_value[1] << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::Float3: {
        std::array<float, 3> array_value {};
        value.tryGet(&array_value);
        stream << "float3(" << array_value[0] << ", " << array_value[1] << ", " << array_value[2]
               << ")";
        return stream.str();
    }
    case WPDynamicValue::Type::Float4: {
        std::array<float, 4> array_value {};
        value.tryGet(&array_value);
        stream << "float4(" << array_value[0] << ", " << array_value[1] << ", " << array_value[2]
               << ", " << array_value[3] << ")";
        return stream.str();
    }
    }

    return "<unknown>";
}

std::string DescribeTrackedUserPropertyForLog(const UserPropertyMap& properties,
                                              std::string_view       name) {
    const auto* entry = FindUserPropertyEntry(&properties, name);
    if (entry == nullptr) return "<missing>";

    if (const auto* shader_value = std::get_if<ShaderValue>(&entry->value)) {
        std::ostringstream out;
        out << "shader(";
        for (size_t index = 0; index < shader_value->size(); index++) {
            if (index != 0) out << ' ';
            out << (*shader_value)[index];
        }
        out << ")";
        return out.str();
    }

    return std::string("string(\"") + std::get<std::string>(entry->value) + "\")";
}

std::string DescribeUserPropertyEntryForLog(const UserProperty* entry) {
    if (entry == nullptr) return "<missing>";

    std::ostringstream out;
    if (const auto* shader_value = std::get_if<ShaderValue>(&entry->value)) {
        out << "shader(";
        for (size_t index = 0; index < shader_value->size(); index++) {
            if (index != 0) out << ' ';
            out << (*shader_value)[index];
        }
        out << ")";
    } else {
        out << "string(\"" << std::get<std::string>(entry->value) << "\")";
    }

    out << " condition=\"" << entry->condition << "\""
        << " is-boolean=" << (entry->is_boolean ? "true" : "false");
    return out.str();
}

enum class LocalStorageLocation
{
    Screen,
    Global,
};

LocalStorageLocation ResolveLocalStorageLocation(std::string_view location_name) {
    return location_name == "global" ? LocalStorageLocation::Global : LocalStorageLocation::Screen;
}

std::string NormalizeLocaleToWallpaperLanguage(std::string locale_name) {
    if (locale_name.empty()) return "en-us";

    const auto dot_pos = locale_name.find('.');
    if (dot_pos != std::string::npos) locale_name.erase(dot_pos);
    const auto at_pos = locale_name.find('@');
    if (at_pos != std::string::npos) locale_name.erase(at_pos);

    for (char& ch : locale_name) {
        if (ch == '_') {
            ch = '-';
        } else {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
    }

    if (locale_name.empty() || locale_name == "c" || locale_name == "posix") {
        return "en-us";
    }

    if (locale_name == "zh" || locale_name == "zh-cn" || locale_name == "zh-sg") {
        return "zh-chs";
    }
    if (locale_name == "zh-tw" || locale_name == "zh-hk" || locale_name == "zh-mo") {
        return "zh-cht";
    }
    if (locale_name == "en") return "en-us";

    if (locale_name.find('-') == std::string::npos && locale_name.size() == 2) {
        return locale_name + "-" + locale_name;
    }

    return locale_name;
}

std::unordered_map<std::string, std::string> BuildInitialGeneralSettings() {
    const char* locale_name = std::getenv("LC_ALL");
    if (locale_name == nullptr || locale_name[0] == '\0') locale_name = std::getenv("LC_MESSAGES");
    if (locale_name == nullptr || locale_name[0] == '\0') locale_name = std::getenv("LANG");

    return {
        { "language",
          NormalizeLocaleToWallpaperLanguage(locale_name != nullptr ? locale_name : "") },
    };
}

std::string BuildPersistentScript(std::string_view script_source) {
    const std::string body = AdaptSceneScriptSource(script_source);

    std::ostringstream wrapper;
    wrapper
        << "(function(__env) {\n"
        << "  const __native = __env.native;\n"
        << "  const __instanceId = __env.instanceId;\n"
        << "  const __nodeId = __env.nodeId;\n"
        << "  const __objectKind = __env.objectKind;\n"
        << "  const __objectIndex = __env.objectIndex;\n"
        << "  const __propertyName = __env.propertyName;\n"
        << "  const __props = __env.scriptProperties;\n"
        << "  const __sharedTarget = (__env.shared && typeof __env.shared === 'object') ? "
           "__env.shared : {};\n"
        << "  Object.defineProperty(globalThis, 'shared', {\n"
        << "    configurable: true,\n"
        << "    enumerable: true,\n"
        << "    get() {\n"
        << "      return __sharedTarget;\n"
        << "    },\n"
        << "    set(value) {\n"
        << "      const nextValue = value && typeof value === 'object' ? value : {};\n"
        << "      for (const key of Object.keys(__sharedTarget)) {\n"
        << "        delete __sharedTarget[key];\n"
        << "      }\n"
        << "      Object.assign(__sharedTarget, nextValue);\n"
        << "    }\n"
        << "  });\n"
        << "  const console = __env.console;\n"
        << "  const input = __env.input;\n"
        << "  const generalSettings = __env.generalSettings;\n"
        << "  const engine = Object.create(__env.engineBase);\n"
        << "  engine.userProperties = __env.engineBase.userProperties;\n"
        << "  engine.canvasSize = __env.engineBase.canvasSize;\n"
        << "  engine.screenResolution = __env.engineBase.screenResolution;\n"
        << "  // Wallpaper Engine exposes media playback states as a global enum object. Define "
           "the\n"
        << "  // values inside every script wrapper as well so stripped module scripts can "
           "reference\n"
        << "  // MediaPlaybackEvent.PLAYBACK_* without depending on evaluation order between "
           "layers.\n"
        << "  const MediaPlaybackEvent = globalThis.MediaPlaybackEvent ?? "
           "(globalThis.MediaPlaybackEvent = Object.freeze({\n"
        << "    PLAYBACK_STOPPED: 0,\n"
        << "    PLAYBACK_PLAYING: 1,\n"
        << "    PLAYBACK_PAUSED: 2,\n"
        << "    PLAYBACK_OTHER: 3\n"
        << "  }));\n"
        << "  const __normalizeTimerHandle = (timer) => {\n"
        << "    if (typeof timer === 'function') return timer.__timerId ?? 0;\n"
        << "    return timer ?? 0;\n"
        << "  };\n"
        << "  const __makeTimerHandle = (timerId) => {\n"
        << "    const stop = () => __native.clearTimer(timerId);\n"
        << "    stop.__timerId = timerId;\n"
        << "    return stop;\n"
        << "  };\n"
        << "  engine.setTimeout = (callback, delay = 0) => {\n"
        << "    return __makeTimerHandle(__native.setTimer(__instanceId, callback, Number(delay) "
           "|| 0, false));\n"
        << "  };\n"
        << "  engine.setInterval = (callback, delay = 0) => {\n"
        << "    return __makeTimerHandle(__native.setTimer(__instanceId, callback, Number(delay) "
           "|| 0, true));\n"
        << "  };\n"
        << "  engine.clearTimeout = (timer) => {\n"
        << "    if (timer !== undefined && timer !== null) "
           "__native.clearTimer(__normalizeTimerHandle(timer));\n"
        << "  };\n"
        << "  engine.clearInterval = engine.clearTimeout;\n"
        << "  if (typeof engine.isDesktopDevice !== 'function') engine.isDesktopDevice = () => "
           "true;\n"
        << "  if (typeof engine.isMobileDevice !== 'function') engine.isMobileDevice = () => "
           "false;\n"
        << "  if (typeof engine.isWallpaper !== 'function') engine.isWallpaper = () => true;\n"
        << "  if (typeof engine.isScreensaver !== 'function') engine.isScreensaver = () => false;\n"
        << "  if (typeof engine.isPortrait !== 'function') engine.isPortrait = () => "
           "engine.screenResolution.y > engine.screenResolution.x;\n"
        << "  if (typeof engine.isLandscape !== 'function') engine.isLandscape = () => "
           "engine.screenResolution.x >= engine.screenResolution.y;\n"
        << "  if (typeof engine.isRunningInEditor !== 'function') engine.isRunningInEditor = () => "
           "false;\n"
        << "  if (typeof engine.openUserShortcut !== 'function') engine.openUserShortcut = () => "
           "false;\n"
        // Registered assets are path values shared by string properties and creation configs.
        // Preserve the primitive string so assigning an asset to a font property selects the
        // registered file instead of stringifying a wrapper object into an unrelated path.
        << "  if (typeof engine.registerAsset !== 'function') engine.registerAsset = (file) => "
           "String(file ?? '');\n"
        << "  if (typeof engine.registerAudioBuffers !== 'function') {\n"
        << "    engine.registerAudioBuffers = (resolution) => {\n"
        << "      const size = Math.max(0, Number(resolution) || 0);\n"
        << "      const build = () => Array.from({ length: size }, () => 0);\n"
        << "      return { left: build(), right: build(), average: build() };\n"
        << "    };\n"
        << "  }\n"
        << "  if (engine.AUDIO_RESOLUTION_16 === undefined) engine.AUDIO_RESOLUTION_16 = 16;\n"
        << "  if (engine.AUDIO_RESOLUTION_32 === undefined) engine.AUDIO_RESOLUTION_32 = 32;\n"
        << "  if (engine.AUDIO_RESOLUTION_64 === undefined) engine.AUDIO_RESOLUTION_64 = 64;\n"
        << "  const __toNumber = (value, fallback = 0) => {\n"
        << "    const num = Number(value);\n"
        << "    return Number.isFinite(num) ? num : fallback;\n"
        << "  };\n"
        << "  const __parseVectorString = (value, size) => {\n"
        << "    const matches = String(value ?? '').match(/[-+]?\\d*\\.?\\d+(?:[eE][-+]?\\d+)?/g) "
           "?? [];\n"
        << "    const out = [];\n"
        << "    for (let i = 0; i < size; i++) out.push(__toNumber(matches[i], 0));\n"
        << "    return out;\n"
        << "  };\n"
        << "  const __vecValues = (value, size) => {\n"
        << "    if (value === undefined || value === null) return Array.from({ length: size }, () "
           "=> 0);\n"
        << "    if (typeof value === 'number') return Array.from({ length: size }, () => "
           "__toNumber(value, 0));\n"
        << "    if (typeof value === 'string') return __parseVectorString(value, size);\n"
        << "    if (Array.isArray(value)) return Array.from({ length: size }, (_, i) => "
           "__toNumber(value[i], 0));\n"
        << "    return Array.from({ length: size }, (_, i) => __toNumber(value[['x', 'y', 'z', "
           "'w'][i]], 0));\n"
        << "  };\n"
        << "  const __mixScalar = (a, b, t) => __toNumber(a, 0) + (__toNumber(b, 0) - "
           "__toNumber(a, 0)) * __toNumber(t, 0);\n"
        << "  const { Vec2, Vec3, Vec4 } = globalThis;\n"
        << "  const WEMath = (globalThis.WEMath && typeof globalThis.WEMath === 'object')\n"
        << "    ? globalThis.WEMath\n"
        << "    : (globalThis.WEMath = {\n"
        << "        deg2rad: Math.PI / 180,\n"
        << "        rad2deg: 180 / Math.PI,\n"
        << "        mix(a, b, t) {\n"
        << "          const lerp = (x, y, alpha) => Number(x) + (Number(y) - Number(x)) * "
           "Number(alpha);\n"
        << "          if (Array.isArray(a) && Array.isArray(b)) return a.map((value, index) => "
           "lerp(value, b[index] ?? value, t));\n"
        << "          if (a && b && typeof a === 'object' && typeof b === 'object') {\n"
        << "            const out = Array.isArray(a) ? [] : {};\n"
        << "            for (const key of Object.keys(a)) out[key] = lerp(a[key], b[key] ?? "
           "a[key], t);\n"
        << "            return out;\n"
        << "          }\n"
        << "          return lerp(a, b, t);\n"
        << "        },\n"
        << "        smoothStep(minValue, maxValue, value) {\n"
        << "          const edge0 = __toNumber(minValue, 0);\n"
        << "          const edge1 = __toNumber(maxValue, 1);\n"
        << "          if (edge0 === edge1) return value < edge0 ? 0 : 1;\n"
        << "          const x = Math.min(Math.max((__toNumber(value, 0) - edge0) / (edge1 - "
           "edge0), 0), 1);\n"
        << "          return x * x * (3 - 2 * x);\n"
        << "        },\n"
        << "        clamp(value, minValue, maxValue) {\n"
        << "          return Math.min(Math.max(Number(value), Number(minValue)), "
           "Number(maxValue));\n"
        << "        }\n"
        << "      });\n"
        << "  const WEColor = (globalThis.WEColor && typeof globalThis.WEColor === 'object')\n"
        << "    ? globalThis.WEColor\n"
        << "    : (globalThis.WEColor = {\n"
        << "        rgb2hsv(rgb) {\n"
        << "          const [r, g, b] = __vecValues(rgb, 3);\n"
        << "          const max = Math.max(r, g, b);\n"
        << "          const min = Math.min(r, g, b);\n"
        << "          const delta = max - min;\n"
        << "          let h = 0;\n"
        << "          if (delta !== 0) {\n"
        << "            if (max === r) h = ((g - b) / delta) % 6;\n"
        << "            else if (max === g) h = (b - r) / delta + 2;\n"
        << "            else h = (r - g) / delta + 4;\n"
        << "            h /= 6;\n"
        << "            if (h < 0) h += 1;\n"
        << "          }\n"
        << "          const s = max === 0 ? 0 : delta / max;\n"
        << "          return new Vec3(h, s, max);\n"
        << "        },\n"
        << "        hsv2rgb(hsv) {\n"
        << "          let [h, s, v] = __vecValues(hsv, 3);\n"
        << "          h = ((h % 1) + 1) % 1;\n"
        << "          const i = Math.floor(h * 6);\n"
        << "          const f = h * 6 - i;\n"
        << "          const p = v * (1 - s);\n"
        << "          const q = v * (1 - f * s);\n"
        << "          const t = v * (1 - (1 - f) * s);\n"
        << "          switch (i % 6) {\n"
        << "            case 0: return new Vec3(v, t, p);\n"
        << "            case 1: return new Vec3(q, v, p);\n"
        << "            case 2: return new Vec3(p, v, t);\n"
        << "            case 3: return new Vec3(p, q, v);\n"
        << "            case 4: return new Vec3(t, p, v);\n"
        << "            default: return new Vec3(v, p, q);\n"
        << "          }\n"
        << "        },\n"
        << "        normalizeColor(rgb) { const [r, g, b] = __vecValues(rgb, 3); return new Vec3(r "
           "/ 255, g / 255, b / 255); },\n"
        << "        expandColor(rgb) { const [r, g, b] = __vecValues(rgb, 3); return new Vec3(r * "
           "255, g * 255, b * 255); }\n"
        << "      });\n"
        << "  const WEVector = (globalThis.WEVector && typeof globalThis.WEVector === 'object')\n"
        << "    ? globalThis.WEVector\n"
        << "    : (globalThis.WEVector = {\n"
        << "        angleVector2(angle) {\n"
        << "          const radians = __toNumber(angle, 0) * WEMath.deg2rad;\n"
        << "          return new Vec2(Math.cos(radians), Math.sin(radians));\n"
        << "        },\n"
        << "        vectorAngle2(direction) {\n"
        << "          const [x, y] = __vecValues(direction, 2);\n"
        << "          return Math.atan2(y, x) * WEMath.rad2deg;\n"
        << "        }\n"
        << "      });\n"
        << "  const localStorage = {\n"
        << "    LOCATION_GLOBAL: 'global',\n"
        << "    LOCATION_SCREEN: 'screen',\n"
        << "    get(key, location = 'screen') { return __native.localStorageGet(String(key), "
           "String(location)); },\n"
        << "    set(key, value, location = 'screen') { __native.localStorageSet(String(key), "
           "value, String(location)); },\n"
        << "    clear(location = 'screen') { __native.localStorageClear(String(location)); },\n"
        << "    delete(key, location = 'screen') { return "
           "!!__native.localStorageDelete(String(key), String(location)); },\n"
        << "    // Wallpaper Engine scene scripts use remove() as a single-key delete alias.\n"
        << "    remove(key, location = 'screen') { return this.delete(key, location); }\n"
        << "  };\n"
        << "  globalThis.localStorage = localStorage;\n"
        // An integral saved value can belong to a continuous slider. Keep each
        // control's declaration private to this script, including controls for
        // which the scene already supplied a value before the builder ran.
        << "  const __optionKinds = Object.create(null);\n"
        << "  function __setOption(name, value) {\n"
        << "    switch (__optionKinds[name]) {\n"
        << "      case 'integer': value = Math.trunc(value); break;\n"
        << "      case 'addSlider': value = Number(value); break;\n"
        << "      case 'addCheckbox':\n"
        << "        value = typeof value === 'string' "
           "? !/^(?:0|false)?$/i.test(value.trim()) : !!value;\n"
        << "        break;\n"
        << "      case 'addText': value = String(value); break;\n"
        << "      case 'addColor':\n"
        << "        if (typeof value === 'string') value = value.trim().replace(/\\s+/g, ' ');\n"
        << "        if (!(value instanceof Vec3)) value = new Vec3(value);\n"
        << "        break;\n"
        << "    }\n"
        << "    __props[name] = value;\n"
        << "  }\n"
        << "  function createScriptProperties() {\n"
        << "    const applyOption = function(method, opts) {\n"
        << "      if (!opts || opts.name === undefined) return builder;\n"
        << "      const name = opts.name;\n"
        << "      __optionKinds[name] = method === 'addSlider' && opts.integer === true "
           "? 'integer' : method;\n"
        << "      if (Object.prototype.hasOwnProperty.call(__props, name)) {\n"
        << "        if (method === 'addColor') __setOption(name, __props[name]);\n"
        << "      } else {\n"
        << "        let value = opts.value;\n"
        << "        if (value === undefined && Array.isArray(opts.options) && opts.options.length "
           "> 0) {\n"
        << "          const first = opts.options[0] ?? {};\n"
        << "          value = first.value !== undefined ? first.value : first.label;\n"
        << "        }\n"
        << "        __props[name] = value;\n"
        << "      }\n"
        << "      return builder;\n"
        << "    };\n"
        << "    const target = { finish() { return __props; } };\n"
        << "    const builder = new Proxy(target, {\n"
        << "      get(obj, prop, receiver) {\n"
        << "        if (prop in obj) return Reflect.get(obj, prop, receiver);\n"
        << "        if (typeof prop === 'string' && prop.startsWith('add')) "
           "return opts => applyOption(prop, opts);\n"
        << "        return undefined;\n"
        << "      }\n"
        << "    });\n"
        << "    return builder;\n"
        << "  }\n"
        << "  function createTextureAnimation(slot = 0, nodeId = __nodeId) {\n"
        << "    if (!__native.hasTextureAnimation(nodeId, slot)) return null;\n"
        << "    return {\n"
        << "      get frameCount() { return __native.textureAnimationGet(nodeId, slot, "
           "'frameCount'); },\n"
        << "      get duration() { return __native.textureAnimationGet(nodeId, slot, 'duration'); "
           "},\n"
        << "      get rate() { return __native.textureAnimationGet(nodeId, slot, 'rate'); },\n"
        << "      set rate(value) { __native.textureAnimationSet(nodeId, slot, 'rate', value); },\n"
        << "      play() { __native.textureAnimationCall(nodeId, slot, 'play'); },\n"
        << "      stop() { __native.textureAnimationCall(nodeId, slot, 'stop'); },\n"
        << "      pause() { __native.textureAnimationCall(nodeId, slot, 'pause'); },\n"
        << "      isPlaying() { return __native.textureAnimationCall(nodeId, slot, 'isPlaying'); "
           "},\n"
        << "      getFrame() { return __native.textureAnimationCall(nodeId, slot, 'getFrame'); },\n"
        << "      setFrame(frame) { __native.textureAnimationCall(nodeId, slot, 'setFrame', "
           "frame); },\n"
        << "      join() { __native.textureAnimationCall(nodeId, slot, 'join'); }\n"
        << "    };\n"
        << "  }\n"
        << "  function createVideoTexture(nodeId = __nodeId) {\n"
        << "    if (!__native.hasVideoTexture(nodeId)) return null;\n"
        << "    return {\n"
        << "      get duration() { return Number(__native.videoTextureCall(nodeId, 'duration')) || 0; },\n"
        << "      get rate() { return Number(__native.videoTextureCall(nodeId, 'rate')) || 0; },\n"
        << "      set rate(value) { __native.videoTextureCall(nodeId, 'rate', value); },\n"
        << "      get loop() { return !!__native.videoTextureCall(nodeId, 'loop'); },\n"
        << "      set loop(value) { __native.videoTextureCall(nodeId, 'loop', value); },\n"
        << "      addEndedCallback(callback) { __native.videoTextureCall(nodeId, 'addEndedCallback', callback); },\n"
        << "      play() { __native.videoTextureCall(nodeId, 'play'); },\n"
        << "      pause() { __native.videoTextureCall(nodeId, 'pause'); },\n"
        << "      stop() { __native.videoTextureCall(nodeId, 'stop'); },\n"
        << "      setCurrentTime(value) { __native.videoTextureCall(nodeId, 'setCurrentTime', "
           "value); },\n"
        << "      getCurrentTime() { return Number(__native.videoTextureCall(nodeId, 'getCurrentTime')) || 0; },\n"
        << "      isPlaying() { return !!__native.videoTextureCall(nodeId, 'isPlaying'); }\n"
        << "    };\n"
        << "  }\n"
        << "  function createTimelineAnimation(animationId) {\n"
        << "    if (!(animationId > 0)) return undefined;\n"
        << "    return {\n"
        << "      get fps() { return __native.getPropertyAnimationProperty(animationId, 'fps'); "
           "},\n"
        << "      get frameCount() { return __native.getPropertyAnimationProperty(animationId, "
           "'frameCount'); },\n"
        << "      get duration() { return __native.getPropertyAnimationProperty(animationId, "
           "'duration'); },\n"
        << "      get name() { return __native.getPropertyAnimationProperty(animationId, 'name'); "
           "},\n"
        << "      get rate() { return __native.getPropertyAnimationProperty(animationId, 'rate'); "
           "},\n"
        << "      set rate(value) { __native.setPropertyAnimationProperty(animationId, 'rate', "
           "value); },\n"
        << "      play() { __native.propertyAnimationCall(animationId, 'play'); },\n"
        << "      stop() { __native.propertyAnimationCall(animationId, 'stop'); },\n"
        << "      pause() { __native.propertyAnimationCall(animationId, 'pause'); },\n"
        << "      isPlaying() { return __native.propertyAnimationCall(animationId, 'isPlaying'); "
           "},\n"
        << "      getFrame() { return __native.propertyAnimationCall(animationId, 'getFrame'); },\n"
        << "      setFrame(frame) { __native.propertyAnimationCall(animationId, 'setFrame', "
           "frame); }\n"
        << "    };\n"
        << "  }\n"
        << "  function createAnimationLayer(layerIndex, nodeId = __nodeId, instanceId = 0) {\n"
        << "    if (!__native.hasAnimationLayer(nodeId, layerIndex)) return null;\n"
        << "    return new Proxy({}, {\n"
        << "      get(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return undefined;\n"
        << "        if (prop === 'getAnimation') return (name) => {\n"
        << "          const animationId = instanceId > 0\n"
        << "            ? __native.resolvePropertyAnimation(instanceId, name)\n"
        << "            : __native.resolveLayerAnimation(nodeId, name, layerIndex);\n"
        << "          return animationId > 0 ? createTimelineAnimation(animationId) : null;\n"
        << "        };\n"
        << "        if (prop === 'play') return () => __native.animationLayerCall(nodeId, "
           "layerIndex, 'play');\n"
        << "        if (prop === 'stop') return () => __native.animationLayerCall(nodeId, "
           "layerIndex, 'stop');\n"
        << "        if (prop === 'pause') return () => __native.animationLayerCall(nodeId, "
           "layerIndex, 'pause');\n"
        << "        if (prop === 'isPlaying') return () => __native.animationLayerCall(nodeId, "
           "layerIndex, 'isPlaying');\n"
        << "        if (prop === 'getFrame') return () => __native.animationLayerCall(nodeId, "
           "layerIndex, 'getFrame');\n"
        << "        if (prop === 'setFrame') return (frame) => __native.animationLayerCall(nodeId, "
           "layerIndex, 'setFrame', frame);\n"
        << "        if (prop === 'addEndedCallback') return (callback) => "
           "__native.addAnimationLayerEndedCallback(nodeId, layerIndex, callback);\n"
        << "        return __native.getAnimationLayerProperty(nodeId, layerIndex, prop);\n"
        << "      },\n"
        << "      set(_target, prop, value) {\n"
        << "        if (typeof prop !== 'string') return false;\n"
        << "        return !!__native.setAnimationLayerProperty(nodeId, layerIndex, prop, value);\n"
        << "      },\n"
        << "      has(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return false;\n"
        << "        if (prop === 'getAnimation') return true;\n"
        << "        return !!__native.hasAnimationLayerMember(nodeId, layerIndex, prop);\n"
        << "      }\n"
        << "    });\n"
        << "  }\n"
        << "  function createEffectMaterialObject(nodeId, effectIndex, materialIndex = 0) {\n"
        << "    if (!__native.hasEffectMaterial(nodeId, effectIndex, materialIndex)) return "
           "undefined;\n"
        << "    // Install material callbacks independently of ordinary object properties. "
           "Deleting or replacing an alias changes this object's dispatch, while another "
           "material handle can still read and update the underlying pass.\n"
        << "    const names = __native.getEffectMaterialPropertyNames(nodeId, effectIndex, "
           "materialIndex);\n"
        << "    return __native.createMaterialObject(names,\n"
        << "      prop => __native.getEffectMaterialProperty(nodeId, effectIndex, "
           "materialIndex, prop),\n"
        << "      (prop, value) => __native.setEffectMaterialProperty(nodeId, effectIndex, "
           "materialIndex, prop, value));\n"
        << "  }\n"
        << "  function createEffectProxy(nodeId, effectIndex, instanceId = 0) {\n"
        << "    if (!__native.hasEffect(nodeId, effectIndex)) return undefined;\n"
        << "    return new Proxy({}, {\n"
        << "      get(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return undefined;\n"
        << "        if (prop === 'getAnimation') return (name) => {\n"
        << "          const animationId = instanceId > 0 ? "
           "__native.resolvePropertyAnimation(instanceId, name) : 0;\n"
        << "          return animationId > 0 ? createTimelineAnimation(animationId) : undefined;\n"
        << "        };\n"
        << "        if (prop === 'getMaterialCount') return () => "
           "__native.effectCall(nodeId, effectIndex, 'getMaterialCount');\n"
        << "        if (prop === 'setMaterialProperty') return (name, value) => "
           "__native.effectCall(nodeId, effectIndex, 'setMaterialProperty', name, value);\n"
        << "        if (prop === 'executeMaterialFunction') return (name) => "
           "__native.effectCall(nodeId, effectIndex, 'executeMaterialFunction', name);\n"
        << "        if (prop === 'getMaterial') return (nameOrIndex) => {\n"
        << "          const index = __native.effectCall(nodeId, effectIndex, 'getMaterial', "
           "nameOrIndex);\n"
        << "          return index >= 0 ? createEffectMaterialObject(nodeId, effectIndex, index) "
           ": null;\n"
        << "        };\n"
        << "        return __native.getEffectProperty(nodeId, effectIndex, prop);\n"
        << "      },\n"
        << "      set(_target, prop, value) {\n"
        << "        if (typeof prop !== 'string') return false;\n"
        << "        return !!__native.setEffectProperty(nodeId, effectIndex, prop, value);\n"
        << "      },\n"
        << "      has(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return false;\n"
        << "        if (prop === 'getAnimation' || prop === 'getMaterial' || "
           "prop === 'getMaterialCount' || prop === 'setMaterialProperty' || "
           "prop === 'executeMaterialFunction') return true;\n"
        << "        return !!__native.hasEffectMember(nodeId, effectIndex, prop);\n"
        << "      }\n"
        << "    });\n"
        << "  }\n"
        // Some imported particle scripts use getParticleSystem().rate. Keep that
        // spelling and layer.instance on the same live modifiers, even when the
        // script holds on to the result of the lookup across frames.
        << "  function createParticleInstance(nodeId) {\n"
        << "    const instance = {};\n"
        << "    for (const prop of ['rate', 'alpha', 'size', 'colorn']) {\n"
        << "      Object.defineProperty(instance, prop, {\n"
        << "        enumerable: true,\n"
        << "        get: () => __native.getLayerPropertyById(nodeId, prop),\n"
        << "        set: value => __native.setLayerPropertyById(nodeId, prop, value)\n"
        << "      });\n"
        << "    }\n"
        << "    return instance;\n"
        << "  }\n"
        << "  function createLayerProxy(nodeId, instanceId = 0) {\n"
        << "    let particleInstance;\n"
        << "    return new Proxy({}, {\n"
        << "      get(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return undefined;\n"
        << "        if (prop === '__nodeId') return nodeId;\n"
        << "        if (prop === 'instance' || prop === 'getParticleSystem') {\n"
        << "          if (!__native.hasLayerMember(nodeId, prop)) return undefined;\n"
        << "          if (!particleInstance) particleInstance = createParticleInstance(nodeId);\n"
        << "          return prop === 'instance' ? particleInstance : () => particleInstance;\n"
        << "        }\n"
        << "        if (prop === 'emitParticles') return __native.hasLayerMember(nodeId, prop)\n"
        << "          ? (count = 1) => __native.layerCall(nodeId, prop, count) : undefined;\n"
        << "        if (prop === 'getTextureAnimation') return (slot = 0) => "
           "createTextureAnimation(slot, nodeId);\n"
        << "        if (prop === 'getVideoTexture') return () => createVideoTexture(nodeId);\n"
        << "        if (prop === 'getAnimation') return (name) => {\n"
        << "          const animationId = instanceId > 0\n"
        << "            ? __native.resolvePropertyAnimation(instanceId, name)\n"
        << "            : __native.resolveLayerAnimation(nodeId, name);\n"
        << "          return animationId > 0 ? createTimelineAnimation(animationId) : null;\n"
        << "        };\n"
        << "        if (prop === 'getAnimationLayerCount') return () => "
           "__native.getAnimationLayerCount(nodeId);\n"
        << "        if (prop === 'getAnimationLayer') return (nameOrIndex) => {\n"
        << "          const index = __native.resolveAnimationLayer(nodeId, nameOrIndex);\n"
        << "          return index >= 0 ? createAnimationLayer(index, nodeId) : null;\n"
        << "        };\n"
        << "        if (prop === 'getEffect' || prop === 'getEffectCount') {\n"
        << "          if (!__native.hasLayerMember(nodeId, prop)) return undefined;\n"
        << "          if (prop === 'getEffectCount') return () => "
           "__native.layerCall(nodeId, 'getEffectCount');\n"
        << "          return (nameOrIndex) => {\n"
        << "            const index = __native.layerCall(nodeId, 'getEffect', nameOrIndex);\n"
        << "            // The effect handle resolves its live owner for every operation. "
           "Animation context belongs to the effect's own script instance.\n"
        << "            return index >= 0 ? createEffectProxy(nodeId, index) : null;\n"
        << "          };\n"
        << "        }\n"
        << "        if (prop === 'getParent') return () => {\n"
        << "          const parentId = __native.getLayerRelation(nodeId, 'parent');\n"
        << "          return parentId > 0 ? createLayerProxy(parentId) : null;\n"
        << "        };\n"
        << "        if (prop === 'getChildren') return () => {\n"
        << "          const ids = __native.getLayerChildren(nodeId);\n"
        << "          return Array.isArray(ids) ? ids.map((id) => createLayerProxy(id)) : [];\n"
        << "        };\n"
        << "        if (prop === 'setParent') return (parent, attachmentOrAdjust, "
           "adjustTransforms) => __native.layerCall(nodeId, 'setParent', parent, "
           "attachmentOrAdjust, adjustTransforms);\n"
        << "        if (prop === 'getAttachmentIndex') return (name) => __native.layerCall(nodeId, "
           "'getAttachmentIndex', name);\n"
        << "        if (prop === 'getAttachmentMatrix') return (attachment) => "
           "__native.layerCall(nodeId, 'getAttachmentMatrix', attachment);\n"
        << "        if (prop === 'transformAttachmentToTexture') return (layer, attachment) => "
           "__native.layerCall(nodeId, 'transformAttachmentToTexture', layer, attachment);\n"
        << "        if (prop === 'getTransformMatrix') return () => __native.layerCall(nodeId, "
           "'getTransformMatrix');\n"
        << "        if (prop === 'getAttachmentOrigin') return (attachment) => "
           "__native.layerCall(nodeId, 'getAttachmentOrigin', attachment);\n"
        << "        if (prop === 'getAttachmentAngles') return (attachment) => "
           "__native.layerCall(nodeId, 'getAttachmentAngles', attachment);\n"
        << "        if (prop === 'getBoneCount') return () => __native.layerCall(nodeId, "
           "'getBoneCount');\n"
        << "        if (prop === 'getBoneIndex') return (name) => __native.layerCall(nodeId, "
           "'getBoneIndex', name);\n"
        << "        if (prop === 'getBoneParentIndex') return (bone) => __native.layerCall(nodeId, "
           "'getBoneParentIndex', bone);\n"
        << "        if (prop === 'getBoneTransform') return (bone) => "
           "__native.layerCall(nodeId, 'getBoneTransform', bone);\n"
        << "        if (prop === 'getLocalBoneTransform') return (bone) => "
           "__native.layerCall(nodeId, 'getLocalBoneTransform', bone);\n"
        << "        if (prop === 'getLocalBoneAngles') return (bone) => __native.layerCall(nodeId, "
           "'getLocalBoneAngles', bone);\n"
        << "        if (prop === 'getLocalBoneOrigin') return (bone) => __native.layerCall(nodeId, "
           "'getLocalBoneOrigin', bone);\n"
        << "        if (prop === 'setBoneTransform') return (bone, transform) => "
           "__native.layerCall(nodeId, 'setBoneTransform', bone, transform);\n"
        << "        if (prop === 'setLocalBoneTransform') return (bone, transform) => "
           "__native.layerCall(nodeId, 'setLocalBoneTransform', bone, transform);\n"
        << "        if (prop === 'setLocalBoneAngles') return (bone, angles) => "
           "__native.layerCall(nodeId, 'setLocalBoneAngles', bone, angles);\n"
        << "        if (prop === 'setLocalBoneOrigin') return (bone, origin) => "
           "__native.layerCall(nodeId, 'setLocalBoneOrigin', bone, origin);\n"
        << "        if (prop === 'applyBonePhysicsImpulse') return (bone, impulse, angular) => "
           "__native.layerCall(nodeId, 'applyBonePhysicsImpulse', bone, impulse, angular);\n"
        << "        if (prop === 'resetBonePhysicsSimulation') return (bone) => "
           "__native.layerCall(nodeId, 'resetBonePhysicsSimulation', bone);\n"
        << "        if (prop === 'rotateObjectSpace') return (angles) => "
           "__native.rotateLayerObjectSpace(nodeId, angles);\n"
        << "        if (prop === 'play') return __native.hasLayerMember(nodeId, 'play') ? () => "
           "__native.layerCall(nodeId, 'play') : undefined;\n"
        << "        if (prop === 'stop') return __native.hasLayerMember(nodeId, 'stop') ? () => "
           "__native.layerCall(nodeId, 'stop') : undefined;\n"
        << "        if (prop === 'pause') return __native.hasLayerMember(nodeId, 'pause') ? () => "
           "__native.layerCall(nodeId, 'pause') : undefined;\n"
        << "        if (prop === 'isPlaying') return __native.hasLayerMember(nodeId, 'isPlaying') "
           "? () => __native.layerCall(nodeId, 'isPlaying') : undefined;\n"
        << "        return __native.getLayerPropertyById(nodeId, prop);\n"
        << "      },\n"
        << "      set(_target, prop, value) {\n"
        << "        if (typeof prop !== 'string') return false;\n"
        << "        return !!__native.setLayerPropertyById(nodeId, prop, value);\n"
        << "      },\n"
        << "      has(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return false;\n"
        << "        return !!__native.hasLayerMember(nodeId, prop);\n"
        << "      }\n"
        << "    });\n"
        << "  }\n"
        << "  function createScriptMaterialObject(instanceId) {\n"
        << "    const names = __native.getScriptMaterialPropertyNames(instanceId);\n"
        << "    return __native.createMaterialObject(names,\n"
        << "      prop => __native.getScriptMaterialProperty(instanceId, prop),\n"
        << "      (prop, value) => __native.setScriptMaterialProperty(instanceId, prop, value));\n"
        << "  }\n"
        << "  function createThisObjectProxy() {\n"
        << "    const animationObject = __objectKind === 'animationLayer'\n"
        << "      ? (createAnimationLayer(__objectIndex, __nodeId, __instanceId) ?? undefined)\n"
        << "      : undefined;\n"
        << "    const effectObject = __objectKind === 'effect'\n"
        << "      ? (createEffectProxy(__nodeId, __objectIndex, __instanceId) ?? undefined)\n"
        << "      : undefined;\n"
        // General scripts carry the scene as their real property owner. Keep the common timeline
        // facade, but resolve ordinary owner properties through scene storage instead of
        // manufacturing a layer proxy for object id zero.
        << "    const baseObject = __objectKind === 'scene' ? __sceneProxy\n"
        << "      : __objectKind === 'materialUniform' ? createScriptMaterialObject(__instanceId)\n"
        << "      : (effectObject ?? animationObject ?? createLayerProxy(__nodeId, "
           "__instanceId));\n"
        << "    return new Proxy({}, {\n"
        << "      get(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return undefined;\n"
        << "        if (prop === 'getAnimation') {\n"
        << "          const baseMember = baseObject ? baseObject[prop] : undefined;\n"
        // A scene property script can still look up its own timeline without a name.
        // Only explicit calls through thisScene search all owners.
        << "          if (__objectKind !== 'scene' && typeof baseMember === 'function') "
           "return baseMember.bind(baseObject);\n"
        << "          return (name) => {\n"
        << "            const animationId = __instanceId > 0\n"
        << "              ? __native.resolvePropertyAnimation(__instanceId, name)\n"
        << "              : __native.resolveLayerAnimation(__nodeId, name);\n"
        << "            return animationId > 0 ? createTimelineAnimation(animationId) : "
           "undefined;\n"
        << "          };\n"
        << "        }\n"
        << "        if (prop === 'addEndedCallback' && __objectKind === 'animationLayer') {\n"
        << "          const baseMember = animationObject ? animationObject[prop] : undefined;\n"
        << "          if (typeof baseMember === 'function') return "
           "baseMember.bind(animationObject);\n"
        << "          return (callback) => __native.addAnimationLayerEndedCallback(__nodeId, "
           "__objectIndex, callback);\n"
        << "        }\n"
        << "        const value = baseObject ? baseObject[prop] : undefined;\n"
        << "        return typeof value === 'function' ? value.bind(baseObject) : value;\n"
        << "      },\n"
        << "      set(_target, prop, value) {\n"
        << "        if (baseObject == null || typeof prop !== 'string') return false;\n"
        << "        baseObject[prop] = value;\n"
        << "        return true;\n"
        << "      },\n"
        << "      has(_target, prop) {\n"
        << "        if (typeof prop !== 'string') return false;\n"
        << "        if (prop === 'getAnimation') return true;\n"
        << "        if (prop === 'addEndedCallback' && __objectKind === 'animationLayer') return "
           "true;\n"
        << "        return baseObject != null ? (prop in baseObject) : false;\n"
        << "      }\n"
        << "    });\n"
        << "  }\n"
        << "  function createLayerAssetHandle(file) {\n"
        << "    const handle = { file };\n"
        << "    // Imported workshop scene scripts keep their namespace in __workshopId while "
           "their\n"
        << "    // runtime createLayer() calls often use compact asset paths. Carry that "
           "namespace to\n"
        << "    // native code so the VFS-backed resolver can choose between the project-local "
           "asset and\n"
        << "    // the imported workshop asset without embedding resource-type knowledge in the "
           "JS shim.\n"
        << "    if (typeof __workshopId === 'string' && __workshopId.length > 0) {\n"
        << "      handle.workshopId = __workshopId;\n"
        << "    }\n"
        << "    return handle;\n"
        << "  }\n"
        // Keep value prototypes alive until JSON serialization consumes their conversion hooks.
        // JSON.stringify calls toJSON before the replacer, which then invokes toConfigString on
        // that result with its original receiver. Copying enumerable fields first discards
        // inherited hooks and turns vector or material values into unrelated JSON objects.
        // The native materializer owns nested asset handles; the outer handle still carries
        // this script's workshop context when it names an imported asset.
        // Configuration conversion owns exceptions from its getters and hooks. A failed
        // conversion must not enter native materialization or interrupt the calling script's
        // subsequent work. Keep that outcome distinct from a successful undefined result,
        // whose text still belongs to the native string-configuration dispatch. Other
        // non-object results likewise retain their serialized text, including JSON quotes.
        << "  function normalizeCreateLayerConfig(value) {\n"
        << "    if (typeof value === 'string') return value;\n"
        << "    if (value === null || typeof value !== 'object') return undefined;\n"
        << "    let serialized;\n"
        << "    try {\n"
        << "      serialized = JSON.stringify(value, (_key, entry) => {\n"
        << "        if (entry && entry.toConfigString) return entry.toConfigString();\n"
        << "        return entry;\n"
        << "      });\n"
        << "    } catch {\n"
        << "      return undefined;\n"
        << "    }\n"
        << "    if (serialized === undefined) return String(serialized);\n"
        << "    const normalized = JSON.parse(serialized);\n"
        << "    if (normalized === null || typeof normalized !== 'object' || "
           "Array.isArray(normalized)) return serialized;\n"
        << "    const keys = Object.keys(normalized);\n"
        << "    if (keys.length === 1 && keys[0] === 'file' && "
           "typeof normalized.file === 'string') return createLayerAssetHandle(normalized.file);\n"
        << "    return normalized;\n"
        << "  }\n"
        << "  const __sceneUpdateCallbacks = [];\n"
        << "  const __sceneMethods = {\n"
        << "    getAnimation(name) {\n"
        << "      const id = __native.resolveSceneAnimation(name);\n"
        << "      return id > 0 ? createTimelineAnimation(id) : null;\n"
        << "    },\n"
        << "    on(eventName, callback) {\n"
        << "      // Wallpaper Engine scene.on('update', fn) handlers are dispatched from the "
           "same\n"
        << "      // per-frame bridge as exported update() functions so global scene scripts can "
           "drive\n"
        << "      // layer visibility without registering a separate native callback type.\n"
        << "      if (String(eventName).toLowerCase() === 'update' && typeof callback === "
           "'function') {\n"
        << "        __sceneUpdateCallbacks.push(callback);\n"
        << "        return callback;\n"
        << "      }\n"
        << "      return undefined;\n"
        << "    },\n"
        << "    getLayerCount() { return __native.getSceneLayerCount(); },\n"
        << "    enumerateLayers() {\n"
        << "      const ids = __native.enumerateSceneLayers();\n"
        << "      return Array.isArray(ids) ? ids.map((id) => createLayerProxy(id)) : [];\n"
        << "    },\n"
        << "    getLayer(nameOrIndex) {\n"
        << "      if (!arguments.length) return undefined;\n"
        << "      const id = __native.getSceneLayer(nameOrIndex);\n"
        << "      return id > 0 ? createLayerProxy(id) : null;\n"
        << "    },\n"
        << "    destroyLayer(layer) {\n"
        << "      return !!__native.destroySceneLayer(layer);\n"
        << "    },\n"
        << "    createLayer(configuration) {\n"
        << "      const normalized = normalizeCreateLayerConfig(configuration);\n"
        << "      if (normalized === undefined) return null;\n"
        << "      const workshopId = typeof __workshopId === 'string' ? __workshopId : '';\n"
        << "      const layerId = "
           "__native.createSceneLayer(normalized, workshopId);\n"
        << "      return layerId > 0 ? createLayerProxy(layerId) : null;\n"
        << "    },\n"
        << "    createModelData(configuration) { return __native.createModelData(configuration); },\n"
        << "    destroyModelData(model) { return __native.destroyModelData(model); },\n"
        << "    sortLayer(layer, index) {\n"
        << "      return !!__native.sortSceneLayer(layer, index);\n"
        << "    },\n"
        << "    getLayerIndex(layer) {\n"
        << "      return __native.getSceneLayerIndex(layer);\n"
        << "    },\n"
        << "    getInitialLayerConfig(layer) {\n"
        << "      return __native.getInitialSceneLayerConfig(layer);\n"
        << "    }\n"
        << "  };\n"
        << "  const __sceneProxy = new Proxy(__sceneMethods, {\n"
        << "    get(target, prop, receiver) {\n"
        << "      if (typeof prop === 'string' && __native.hasSceneMember(prop)) {\n"
        << "        return __native.getSceneProperty(prop);\n"
        << "      }\n"
        << "      return Reflect.get(target, prop, receiver);\n"
        << "    },\n"
        << "    set(target, prop, value, receiver) {\n"
        << "      if (typeof prop === 'string' && __native.hasSceneMember(prop)) {\n"
        << "        return !!__native.setSceneProperty(prop, value);\n"
        << "      }\n"
        << "      return Reflect.set(target, prop, value, receiver);\n"
        << "    },\n"
        << "    has(target, prop) {\n"
        << "      return (typeof prop === 'string' && __native.hasSceneMember(prop)) || "
           "Reflect.has(target, prop);\n"
        << "    }\n"
        << "  });\n"
        // General script registration also passes the scene as the initial layer context. Build
        // this facade after __sceneProxy so both thisLayer and thisObject can read/write scene
        // properties and resolve scene-owned timelines through their persistent instance.
        << "  const __layerProxy = __objectKind === 'scene'\n"
        << "    ? createThisObjectProxy() : createLayerProxy(__nodeId, 0);\n"
        << "  // Wallpaper Engine does not make thisLayer immutable; a few authored scene scripts "
           "rebind\n"
        << "  // it to another layer inside their module scope. Keep a separate __layerProxy for "
           "native\n"
        << "  // bookkeeping, but expose thisLayer as a let binding so those scripts instantiate "
           "cleanly.\n"
        << "  let thisLayer = __layerProxy;\n"
        << "  const thisObject = createThisObjectProxy();\n"
        << "  const thisScene = __sceneProxy;\n"
        << "  const scene = __sceneProxy;\n"
        << body << "\n"
        << "  const __exportedUpdate = typeof update === 'function' ? update : undefined;\n"
        << "  const __dispatchUpdate = (...args) => {\n"
        << "    // Property update hooks may be ticked by scene events without an explicit value. "
           "Reuse\n"
        << "    // the current native property so scripts that mutate value.x/value.y still "
           "receive the\n"
        << "    // mutable vector object Wallpaper Engine would normally pass.\n"
        << "    const updateArgs = args.length > 0 ? args : ((typeof __propertyName === 'string' "
           "&& __propertyName.length > 0)\n"
        << "      ? [__layerProxy[__propertyName]]\n"
        << "      : args);\n"
        << "    let result = undefined;\n"
        << "    for (const callback of __sceneUpdateCallbacks) {\n"
        << "      const callbackResult = callback(...updateArgs);\n"
        << "      if (callbackResult !== undefined) result = callbackResult;\n"
        << "    }\n"
        << "    if (__exportedUpdate) {\n"
        << "      const updateResult = __exportedUpdate(...updateArgs);\n"
        << "      if (updateResult !== undefined) result = updateResult;\n"
        << "    }\n"
        << "    return result;\n"
        << "  };\n"
        << "  return {\n"
        << "    setScriptProperties(values) {\n"
        << "      for (const key of Object.keys(values)) __setOption(key, values[key]);\n"
        << "    },\n"
        << "    init: typeof init === 'function' ? init : undefined,\n"
        << "    animationEvent: typeof animationEvent === 'function' ? animationEvent : undefined,\n"
        << "    update: (__exportedUpdate || __sceneUpdateCallbacks.length > 0) ? __dispatchUpdate "
           ": undefined,\n"
        << "    applyUserProperties: typeof applyUserProperties === 'function' ? "
           "applyUserProperties : undefined,\n"
        << "    applyGeneralSettings: typeof applyGeneralSettings === 'function' ? "
           "applyGeneralSettings : undefined,\n"
        << "    cursorEnter: typeof cursorEnter === 'function' ? cursorEnter : undefined,\n"
        << "    cursorLeave: typeof cursorLeave === 'function' ? cursorLeave : undefined,\n"
        << "    cursorMove: typeof cursorMove === 'function' ? cursorMove : undefined,\n"
        << "    cursorDown: typeof cursorDown === 'function' ? cursorDown : undefined,\n"
        << "    cursorUp: typeof cursorUp === 'function' ? cursorUp : undefined,\n"
        << "    cursorClick: typeof cursorClick === 'function' ? cursorClick : undefined,\n"
        << "    mediaThumbnailChanged: typeof mediaThumbnailChanged === 'function' ? "
           "mediaThumbnailChanged : undefined,\n"
        << "    mediaPropertiesChanged: typeof mediaPropertiesChanged === 'function' ? "
           "mediaPropertiesChanged : undefined,\n"
        << "    // The native media dispatcher looks up this exact export name when playback "
           "changes.\n"
        << "    // Keeping it in the returned table lets MediaPlaybackEvent users run inside the "
           "same\n"
        << "    // closure where the compatibility enum above is defined.\n"
        << "    mediaPlaybackChanged: typeof mediaPlaybackChanged === 'function' ? "
           "mediaPlaybackChanged : undefined,\n"
        << "    destroy: typeof destroy === 'function' ? destroy : undefined,\n"
        << "    resizeScreen: typeof resizeScreen === 'function' ? resizeScreen : undefined,\n";
    if constexpr (diagnostics::Enabled) {
        wrapper
            << "    __debugInspect: () => JSON.stringify({\n"
            << "      objectKind: __objectKind,\n"
            << "      hasAddEndedCallback: ('addEndedCallback' in thisObject),\n"
            << "      addEndedCallbackType: typeof thisObject.addEndedCallback,\n"
            << "      getAnimationType: typeof thisObject.getAnimation,\n"
            << "      playType: typeof thisObject.play,\n"
            << "      setFrameType: typeof thisObject.setFrame,\n"
            << "      frameCountType: typeof thisObject.frameCount,\n"
            << "      sharedOffsetedStartAniType: typeof shared.offsetedStartAni\n"
            << "    })\n";
    }
    wrapper << "  };\n" << "})";
    return wrapper.str();
}

std::string TakeQuickJSException(JSContext* context) {
    JSValue exception = JS_GetException(context);

    std::string message = "<unknown>";
    if (const char* text = JS_ToCString(context, exception)) {
        message = text;
        JS_FreeCString(context, text);
    }

    JSValue stack_value = JS_GetPropertyStr(context, exception, "stack");
    if (! JS_IsException(stack_value) && ! JS_IsUndefined(stack_value)) {
        if (const char* text = JS_ToCString(context, stack_value)) {
            if (*text) message.append("\n").append(text);
            JS_FreeCString(context, text);
        }
    }
    JS_FreeValue(context, stack_value);
    JS_FreeValue(context, exception);
    return message;
}

void LogQuickJSException(JSContext* context, const char* stage) {
    const auto message = TakeQuickJSException(context);
    LOG_ERROR("QuickJS %s failed: %s", stage, message.c_str());
}

bool ReadJSNumber(JSContext* context, JSValueConst value, double* out_value) {
    if (out_value == nullptr) return false;
    if (JS_IsException(value) || JS_IsUndefined(value) || JS_IsNull(value)) return false;
    if (JS_ToFloat64(context, out_value, value) != 0) return false;
    return std::isfinite(*out_value);
}

bool ReadJSString(JSContext* context, JSValueConst value, std::string* out_value) {
    if (out_value == nullptr) return false;
    const char* text = JS_ToCString(context, value);
    if (text == nullptr) return false;
    *out_value = text;
    JS_FreeCString(context, text);
    return true;
}

bool ReadJSScalarString(JSContext* context, JSValueConst value, std::string* out_value) {
    // Explicit ToString uses the string hint and preserves the original exception from user
    // hooks. The property transport is a terminated Unicode scalar string: QuickJS may encode
    // an isolated UTF-16 surrogate in its UTF-8 output, so replace that one code unit without
    // disturbing valid surrogate pairs, ordinary UTF-8, or the first-NUL boundary.
    JSValue string_value = JS_ToString(context, value);
    if (JS_IsException(string_value)) return false;
    const bool converted = ReadJSString(context, string_value, out_value);
    JS_FreeValue(context, string_value);
    if (!converted) return false;

    for (std::size_t index = 0; index + 2 < out_value->size(); ++index) {
        const auto first = static_cast<unsigned char>((*out_value)[index]);
        const auto second = static_cast<unsigned char>((*out_value)[index + 1]);
        const auto third = static_cast<unsigned char>((*out_value)[index + 2]);
        if (first == 0xed && second >= 0xa0 && second <= 0xbf &&
            third >= 0x80 && third <= 0xbf) {
            out_value->replace(index, 3, "\xef\xbf\xbd");
            index += 2;
        }
    }
    return true;
}

JSValue NumericVectorToJS(JSContext* context, const std::vector<double>& values) {
    static constexpr const char* names[] = { "x", "y", "z", "w" };

    if (values.size() <= 1) {
        return JS_NewFloat64(context, values.empty() ? 0.0 : values.front());
    }

    // Numeric vector reads are detached script values, including four-component material
    // uniforms. Use the realm's vector class for every supported width so readbacks retain
    // their value methods without sharing component storage with the material.
    if (values.size() <= 4) {
        static constexpr const char* classes[] = { "Vec2", "Vec3", "Vec4" };
        JSValue global = JS_GetGlobalObject(context);
        JSValue ctor   = JS_GetPropertyStr(context, global, classes[values.size() - 2]);
        if (! JS_IsException(ctor) && JS_IsFunction(context, ctor)) {
            std::array<JSValue, 4> args {};
            for (size_t index = 0; index < values.size(); index++) {
                args[index] = JS_NewFloat64(context, values[index]);
            }
            JSValue result =
                JS_CallConstructor(context, ctor, static_cast<int>(values.size()), args.data());
            for (size_t index = 0; index < values.size(); index++) {
                JS_FreeValue(context, args[index]);
            }
            JS_FreeValue(context, ctor);
            JS_FreeValue(context, global);
            if (! JS_IsException(result)) {
                return result;
            }
            JS_FreeValue(context, result);
            JS_FreeValue(context, JS_GetException(context));
        } else {
            JS_FreeValue(context, ctor);
            JS_FreeValue(context, global);
        }
    }

    if (values.size() <= 4) {
        JSValue object = JS_NewObject(context);
        for (size_t index = 0; index < values.size(); index++) {
            JS_SetPropertyStr(context, object, names[index], JS_NewFloat64(context, values[index]));
        }
        return object;
    }

    JSValue array = JS_NewArray(context);
    for (uint32_t index = 0; index < values.size(); index++) {
        JS_SetPropertyUint32(
            context, array, index, JS_NewFloat64(context, values[static_cast<size_t>(index)]));
    }
    return array;
}

template<int Dimension>
JSValue MatrixToJS(JSContext* context, const Eigen::Matrix<double, Dimension, Dimension>& matrix,
                   const char* class_name) {
    // Native matrices and authored scripts share a constructor in this JavaScript realm.
    // Serialize columns explicitly so .m and point/translation accessors agree independently
    // of Eigen's storage configuration and of the matrix's dimension.
    JSValue  array = JS_NewArray(context);
    uint32_t index = 0;
    for (int col = 0; col < Dimension; col++) {
        for (int row = 0; row < Dimension; row++) {
            JS_SetPropertyUint32(context, array, index++, JS_NewFloat64(context, matrix(row, col)));
        }
    }

    JSValue global = JS_GetGlobalObject(context);
    JSValue ctor = JS_GetPropertyStr(context, global, class_name);
    JSValue result = JS_CallConstructor(context, ctor, 1, &array);
    JS_FreeValue(context, ctor);
    JS_FreeValue(context, global);
    JS_FreeValue(context, array);
    return result;
}

JSValue Matrix4ToJS(JSContext* context, const Eigen::Matrix4d& matrix) {
    return MatrixToJS(context, matrix, "Mat4");
}

JSValue Vec3ToJS(JSContext* context, const std::array<double, 3>& value) {
    return NumericVectorToJS(context, { value[0], value[1], value[2] });
}

JSValue ParseJsonToJS(JSContext* context, const std::string& json) {
    return JS_ParseJSON(context, json.c_str(), json.size(), "<scene-layer-config>");
}

std::optional<nlohmann::json> JsonFromJS(JSContext* context, JSValueConst value) {
    JSValue global    = JS_GetGlobalObject(context);
    JSValue json      = JS_GetPropertyStr(context, global, "JSON");
    JSValue stringify = JS_GetPropertyStr(context, json, "stringify");

    JSValue result = JS_UNDEFINED;
    if (! JS_IsException(stringify) && JS_IsFunction(context, stringify)) {
        JSValue argument = JS_DupValue(context, value);
        result           = JS_Call(context, stringify, json, 1, &argument);
        JS_FreeValue(context, argument);
    }

    JS_FreeValue(context, stringify);
    JS_FreeValue(context, json);
    JS_FreeValue(context, global);

    if (JS_IsException(result) || JS_IsUndefined(result)) {
        JS_FreeValue(context, result);
        return std::nullopt;
    }

    std::string json_text;
    const bool  ok = ReadJSString(context, result, &json_text);
    JS_FreeValue(context, result);
    if (! ok) return std::nullopt;

    try {
        return nlohmann::json::parse(json_text);
    } catch (const std::exception& e) {
        LOG_ERROR("failed to parse createLayer configuration JSON: %s", e.what());
        return std::nullopt;
    }
}

bool IsAssetHandleJson(const nlohmann::json& json) {
    if (! json.is_object() || ! json.contains("file") || ! json.at("file").is_string()) {
        return false;
    }

    // Script-side createLayer() may attach the stripped module's __workshopId to a file handle.
    // Keep the accepted shape intentionally tiny so arbitrary layer configuration objects cannot
    // be mistaken for asset handles just because they happen to contain a "file" property.
    for (const auto& [key, value] : json.items()) {
        (void)value;
        if (key != "file" && key != "workshopId") return false;
    }
    return true;
}

struct ScriptAssetHandle {
    std::string file;
    std::string workshop_id;
};

struct AssetPathParts {
    std::string_view root;
    std::string_view relative_path;
};

constexpr std::string_view kAssetMountPrefix { "/assets/" };
constexpr std::string_view kWorkshopNamespaceSegment { "workshop" };

std::optional<ScriptAssetHandle> ReadScriptAssetHandle(const nlohmann::json& json) {
    if (json.is_string()) {
        return ScriptAssetHandle {
            .file = json.get<std::string>(),
        };
    }

    if (! IsAssetHandleJson(json)) return std::nullopt;

    ScriptAssetHandle handle {
        .file = json.at("file").get<std::string>(),
    };
    if (const auto workshop_it = json.find("workshopId");
        workshop_it != json.end() && workshop_it->is_string()) {
        handle.workshop_id = workshop_it->get<std::string>();
    }
    return handle;
}

std::string AssetVfsPath(std::string_view file) {
    std::string path;
    path.reserve(kAssetMountPrefix.size() + file.size());
    path.append(kAssetMountPrefix);
    path.append(file);
    return path;
}

std::optional<AssetPathParts> SplitAssetPath(std::string_view file) {
    const auto separator = file.find('/');
    if (separator == std::string_view::npos || separator == 0 || separator + 1 >= file.size()) {
        return std::nullopt;
    }

    return AssetPathParts {
        .root          = file.substr(0, separator),
        .relative_path = file.substr(separator + 1),
    };
}

bool IsWorkshopScopedAssetPath(const AssetPathParts& parts) {
    return parts.relative_path == kWorkshopNamespaceSegment ||
           (parts.relative_path.starts_with(kWorkshopNamespaceSegment) &&
            parts.relative_path.size() > kWorkshopNamespaceSegment.size() &&
            parts.relative_path[kWorkshopNamespaceSegment.size()] == '/');
}

std::optional<std::string> BuildWorkshopScopedAssetFile(const ScriptAssetHandle& handle) {
    const auto parts = SplitAssetPath(handle.file);
    if (! parts.has_value() || IsWorkshopScopedAssetPath(*parts) || handle.workshop_id.empty()) {
        return std::nullopt;
    }

    // Imported Wallpaper Engine scripts commonly preserve only the first asset directory and the
    // leaf path. Rebuilding `<root>/workshop/<id>/<relative>` from path structure keeps the rule
    // open to new asset roots while VFS validation remains the authority for whether it is real.
    std::string resolved;
    resolved.reserve(parts->root.size() + 1 + kWorkshopNamespaceSegment.size() + 1 +
                     handle.workshop_id.size() + 1 + parts->relative_path.size());
    resolved.append(parts->root);
    resolved.push_back('/');
    resolved.append(kWorkshopNamespaceSegment);
    resolved.push_back('/');
    resolved.append(handle.workshop_id);
    resolved.push_back('/');
    resolved.append(parts->relative_path);
    return resolved;
}

std::string ResolveWorkshopRelativeAssetFile(const Scene* scene, const ScriptAssetHandle& handle) {
    if (handle.file.empty() || scene == nullptr || scene->vfs == nullptr) {
        return handle.file;
    }

    const auto path = AssetVfsPath(handle.file);
    const auto& vfs = *scene->vfs;
    if (vfs.ContainsBeforeMount(path, "assets")) return handle.file;
    const auto scoped_file = BuildWorkshopScopedAssetFile(handle);
    if (! scoped_file) return handle.file;

    // Both spellings can refer to packaged content. Resolve them together
    // before looking at defaults, so adding a shared library cannot replace
    // an imported layer with an unrelated asset of the same name.
    const auto scoped_path = AssetVfsPath(*scoped_file);
    if (!vfs.ContainsBeforeMount(scoped_path, "assets")) {
        if (vfs.Contains(path)) return handle.file;
        if (vfs.Contains(scoped_path)) return *scoped_file;
        LOG_INFO("SceneScriptCreateLayer: no workshop asset fallback found file='%s' "
                 "workshop-id='%s'",
                 handle.file.c_str(),
                 handle.workshop_id.c_str());
        return handle.file;
    }

    LOG_INFO("SceneScriptCreateLayer: resolved workshop asset file='%s' workshop-id='%s' "
             "resolved='%s'",
             handle.file.c_str(),
             handle.workshop_id.c_str(),
             scoped_file->c_str());
    return *scoped_file;
}

bool IsWorkshopFallbackEligible(const ScriptAssetHandle& handle) {
    const std::string_view file { handle.file };
    // Keep path-shape screening separate from VFS lookup. The resolver should only rewrite
    // ordinary relative asset paths; malformed or absolute strings stay untouched so the existing
    // materializer reports the same unsupported-asset diagnostics it would have reported before.
    const bool malformed_asset_path = file.starts_with('/') ||
                                      file.find('\\') != std::string_view::npos ||
                                      file.find("//") != std::string_view::npos ||
                                      file.find("..") != std::string_view::npos;
    return ! handle.workshop_id.empty() && SplitAssetPath(file).has_value() &&
           ! malformed_asset_path;
}

std::string ResolveScriptAssetFile(const Scene* scene, const ScriptAssetHandle& handle) {
    // Asset resolution is intentionally isolated from dynamic layer materialization: this helper
    // only decides which registered asset path exists, while the caller remains responsible for
    // inferring whether that asset is an image, particle, sound, or unsupported dynamic layer.
    return IsWorkshopFallbackEligible(handle) ? ResolveWorkshopRelativeAssetFile(scene, handle)
                                              : handle.file;
}

nlohmann::json NormalizeCreateLayerJson(const Scene* scene, const nlohmann::json& json,
                                        std::string_view workshop_id) {
    if (json.is_array()) {
        nlohmann::json array = nlohmann::json::array();
        for (const auto& item : json) {
            array.push_back(NormalizeCreateLayerJson(scene, item, workshop_id));
        }
        return array;
    }

    if (! json.is_object()) return json;
    if (auto handle = ReadScriptAssetHandle(json)) {
        if (!json.contains("workshopId")) handle->workshop_id = workshop_id;
        return ResolveScriptAssetFile(scene, *handle);
    }

    nlohmann::json object = nlohmann::json::object();
    for (const auto& [key, value] : json.items()) {
        object[key] = NormalizeCreateLayerJson(scene, value, workshop_id);
    }
    return object;
}

std::optional<nlohmann::json> MaterializeAssetHandleConfig(const Scene*          scene,
                                                           const nlohmann::json& json) {
    const auto asset_handle = ReadScriptAssetHandle(json);
    if (! asset_handle.has_value()) return std::nullopt;

    std::string file = ResolveScriptAssetFile(scene, *asset_handle);
    if (file.empty()) return std::nullopt;

    // Sound assets identify their layer through the asset root. Preserve the scalar path
    // and let the shared sound parser own playback defaults and decoder selection; adding
    // a filename-derived name here would change the retained initial configuration.
    if (file.starts_with("sounds/")) return nlohmann::json { { "sound", file } };

    if (file.ends_with(".png") || file.ends_with(".jpg") || file.ends_with(".jpeg") ||
        file.ends_with(".webp")) {
        LOG_ERROR("dynamic image layers require the registered image model JSON, not a raw texture "
                  "file: %s",
                  file.c_str());
        return std::nullopt;
    }

    nlohmann::json config = nlohmann::json::object();
    if (IsSupportedFontAssetPath(file)) {
        LOG_ERROR("dynamic text layers backed by font assets are not supported yet: %s",
                  file.c_str());
        return std::nullopt;
    }
    bool inferred = false;
    if (file.starts_with("models/")) {
        config["image"] = file;
        inferred        = true;
    } else if (file.starts_with("particles/")) {
        config["particle"] = file;
        inferred           = true;
    } else if (file.ends_with(".json") && scene != nullptr && scene->vfs != nullptr) {
        nlohmann::json asset_json;
        if (PARSE_JSON(fs::GetFileContent(*scene->vfs, "/assets/" + file), asset_json)) {
            if (asset_json.contains("material")) {
                config["image"] = file;
                inferred        = true;
            } else if (asset_json.contains("emitter")) {
                config["particle"] = file;
                inferred           = true;
            }
        }
    }

    if (! inferred) {
        LOG_ERROR("unable to infer dynamic layer type from registered asset: %s", file.c_str());
        return std::nullopt;
    }

    if (! config.contains("name")) {
        const auto slash = file.find_last_of('/');
        const auto start = slash == std::string::npos ? 0 : slash + 1;
        config["name"]   = file.substr(start);
    }
    return config;
}

std::optional<nlohmann::json> ParseCreateLayerStringConfig(const Scene* scene,
                                                           const std::string& text,
                                                           const std::string& workshop_id) {
    // A primitive string contains either a complete JSON object or an asset path. Decode it
    // before JavaScript object serialization can invoke inherited conversion hooks. A parsed
    // object already contains authored configuration and goes directly to the shared layer
    // factory, which owns effect and script registration. Asset paths retain the caller's
    // workshop namespace and use the same materializer as explicit asset handles.
    auto config = nlohmann::json::parse(text, nullptr, false);
    if (config.is_object()) return config;

    nlohmann::json asset_handle { { "file", text } };
    if (! workshop_id.empty()) asset_handle["workshopId"] = workshop_id;
    return MaterializeAssetHandleConfig(scene, asset_handle);
}

JSValue ScriptValueToJS(JSContext* context, const WPScriptValue& value) {
    switch (value.shape) {
    case WPScriptValueShape::Number:
        return JS_NewFloat64(context,
                             value.numeric_values.empty() ? 0.0 : value.numeric_values.front());
    case WPScriptValueShape::Boolean: return JS_NewBool(context, value.boolean_value);
    case WPScriptValueShape::String:
        return JS_NewStringLen(context, value.string_value.c_str(), value.string_value.size());
    case WPScriptValueShape::NumberArray:
    case WPScriptValueShape::VectorString: return NumericVectorToJS(context, value.numeric_values);
    }

    return JS_UNDEFINED;
}

std::optional<WPScriptValue> ScriptValueFromJS(JSContext* context, JSValueConst value,
                                               WPDynamicValue::Type hint) {
    if (hint == WPDynamicValue::Type::String) {
        std::string text;
        if (! ReadJSString(context, value, &text)) return std::nullopt;
        return WPScriptValue::String(std::move(text));
    }

    if (hint == WPDynamicValue::Type::Boolean) {
        const int result = JS_ToBool(context, value);
        if (result < 0) return std::nullopt;
        return WPScriptValue::Boolean(result != 0);
    }

    const auto expected_size = [&]() -> size_t {
        switch (hint) {
        case WPDynamicValue::Type::Float2: return 2;
        case WPDynamicValue::Type::Float3:
        case WPDynamicValue::Type::Int3: return 3;
        case WPDynamicValue::Type::Float4: return 4;
        default: return 1;
        }
    }();

    std::vector<double> values;
    values.reserve(expected_size);

    if (expected_size == 1) {
        double number = 0.0;
        if (! ReadJSNumber(context, value, &number)) return std::nullopt;
        values.push_back(number);
    } else if (JS_IsObject(value) && ! JS_IsArray(value)) {
        static constexpr const char* names[] = { "x", "y", "z", "w" };
        for (size_t i = 0; i < expected_size; i++) {
            JSValue    property = JS_GetPropertyStr(context, value, names[i]);
            double     number   = 0.0;
            const bool ok = ! JS_IsException(property) && ReadJSNumber(context, property, &number);
            JS_FreeValue(context, property);
            if (! ok) return std::nullopt;
            values.push_back(number);
        }
    } else if (JS_IsArray(value)) {
        for (uint32_t i = 0; i < expected_size; i++) {
            JSValue    item = JS_GetPropertyUint32(context, value, i);
            double     number { 0.0 };
            const bool ok = ! JS_IsException(item) && ReadJSNumber(context, item, &number);
            JS_FreeValue(context, item);
            if (! ok) return std::nullopt;
            values.push_back(number);
        }
    } else {
        double scalar = 0.0;
        if (! ReadJSNumber(context, value, &scalar)) return std::nullopt;
        values.assign(expected_size, scalar);
    }

    if (expected_size <= 1) return WPScriptValue::Number(values.front());
    return WPScriptValue::NumberArray(std::move(values));
}

WPScriptValue UserPropertyToScriptValue(const UserProperty& property) {
    // The project loader stores both booleans and numeric components in ShaderValue.
    // Preserve the complete value for script options, engine.userProperties and the
    // change callback. In particular, a color needs all three components and text
    // containing space-separated numbers is still text.
    if (const auto* text = std::get_if<std::string>(&property.value))
        return WPScriptValue::String(*text);
    if (property.is_boolean) return WPScriptValue::Boolean(IsUserPropertyTruthy(property.value));
    const auto& numbers = std::get<ShaderValue>(property.value);
    if (numbers.size() <= 1) return WPScriptValue::Number(numbers.size() ? numbers[0] : 0.0);
    return WPScriptValue::NumberArray(
        std::vector<double>(numbers.data(), numbers.data() + numbers.size()));
}

// Calendar clock behind engine.timeOfDay. `scene_runtime_seconds` is the scene clock; under a
// fixed epoch (lockstep capture) the calendar clock is that epoch advanced by the scene clock,
// so day/night bindings still move but identically on every run.
std::time_t CalendarNow(double scene_runtime_seconds) {
    if (const auto epoch = determinism::FixedEpoch()) {
        return static_cast<std::time_t>(std::floor(*epoch + std::max(0.0, scene_runtime_seconds)));
    }
    using clock = std::chrono::system_clock;
    return clock::to_time_t(clock::now());
}

double ComputeTimeOfDay(double scene_runtime_seconds) {
    const std::time_t now_time = CalendarNow(scene_runtime_seconds);
    std::tm           local {};
    if (localtime_r(&now_time, &local) == nullptr) return 0.0;

    const auto seconds = ((local.tm_hour * 60) + local.tm_min) * 60 + local.tm_sec;
    return static_cast<double>(seconds) / (24.0 * 60.0 * 60.0);
}

// Global-scope script installed before any wallpaper script when a fixed epoch or a random seed
// is configured. It replaces the three built-ins whose values come from the process clock or the
// hardware entropy source with versions fed by the scene clock and a seeded generator:
//   Date / Date.now      -> fixed epoch + scene clock (milliseconds, from __wesceneClockMs)
//   performance.now      -> scene clock in milliseconds
//   Math.random          -> mulberry32 sequence from the configured seed
// The host refreshes __wesceneClockMs on the global object every frame.
std::string BuildDeterministicPrelude(std::optional<double> epoch_seconds,
                                      std::optional<uint64_t> seed) {
    std::ostringstream script;
    script << "(function() {\n";
    script << "  globalThis.__wesceneClockMs = 0;\n";
    if (epoch_seconds) {
        script << "  const __epochMs = " << std::fixed << std::setprecision(3)
               << (*epoch_seconds * 1000.0) << ";\n"
               << "  const __now = () => __epochMs + (globalThis.__wesceneClockMs || 0);\n"
               << "  const __RealDate = Date;\n"
               << "  function __SceneDate(...args) {\n"
               << "    if (!new.target) return new __RealDate(__now()).toString();\n"
               << "    if (args.length === 0) return new __RealDate(__now());\n"
               << "    return new __RealDate(...args);\n"
               << "  }\n"
               << "  __SceneDate.prototype = __RealDate.prototype;\n"
               << "  Object.setPrototypeOf(__SceneDate, __RealDate);\n"
               << "  __SceneDate.now = __now;\n"
               << "  __SceneDate.parse = __RealDate.parse;\n"
               << "  __SceneDate.UTC = __RealDate.UTC;\n"
               << "  globalThis.Date = __SceneDate;\n"
               // performance.now is installed non-writable; the performance global itself is
               // replaceable, so swap the whole object.
               << "  globalThis.performance = {\n"
               << "    now: () => (globalThis.__wesceneClockMs || 0),\n"
               << "    timeOrigin: __epochMs\n"
               << "  };\n";
    }
    if (seed) {
        script << "  let __rng = " << static_cast<uint32_t>(*seed & 0xffffffffu) << " >>> 0;\n"
               << "  Math.random = function() {\n"
               << "    __rng = (__rng + 0x6D2B79F5) >>> 0;\n"
               << "    let t = __rng;\n"
               << "    t = Math.imul(t ^ (t >>> 15), t | 1);\n"
               << "    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);\n"
               << "    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;\n"
               << "  };\n";
    }
    script << "})();\n";
    return script.str();
}

} // namespace


std::optional<WPDynamicValue> ReadOriginalLayerPropertyValue(
    const WPSceneScriptHost::Opaque* opaque, int32_t layer_id, std::string_view property_name) {
    if (property_name != "originalOrigin" || opaque == nullptr || opaque->scene == nullptr)
        return std::nullopt;

    const auto* initial_config = opaque->scene->GetLayerInitialConfigJson(layer_id);
    if (initial_config == nullptr) return std::nullopt;

    nlohmann::json layer_config;
    try {
        layer_config = nlohmann::json::parse(*initial_config);
    } catch (const std::exception& e) {
        LOG_ERROR("failed to parse initial layer configuration JSON for layer %d: %s",
                  layer_id,
                  e.what());
        return std::nullopt;
    }

    if (! layer_config.is_object()) return std::nullopt;
    auto property_it = layer_config.find("origin");
    if (property_it == layer_config.end()) return std::nullopt;

    const nlohmann::json* value_node = &(*property_it);
    if (value_node->is_object()) {
        const auto nested_value = value_node->find("value");
        if (nested_value != value_node->end()) value_node = &(*nested_value);
    }

    // Wallpaper Engine exposes originalOrigin as the authored base layer origin, not the
    // script-updated runtime origin. Dynamic origin properties are stored as objects with a "value"
    // field, so unwrap that field before converting it to the script-facing Vec3.
    return WPDynamicValue::FromJsonLiteral(*value_node, WPDynamicValue::Type::Float3);
}

std::optional<WPDynamicValue> ReadParticlePropertyValue(const WPSceneScriptHost::Opaque* opaque,
                                                        int32_t layer_id,
                                                        std::string_view property_name) {
    if ((!IsParticleColorProperty(property_name) && !IsParticleAlphaProperty(property_name) &&
         !IsParticleSizeProperty(property_name) && !IsParticleRateProperty(property_name)) ||
        opaque == nullptr || opaque->scene == nullptr || layer_id == 0) {
        return std::nullopt;
    }

    for (const auto* subsystem : opaque->scene->GetLayerRuntimeParticleSubsystems(layer_id)) {
        if (subsystem == nullptr) continue;
        if (IsParticleColorProperty(property_name)) {
            if (auto color = subsystem->RuntimeColorOverride(); color.has_value()) {
                return WPDynamicValue(*color);
            }
        }
        if (IsParticleAlphaProperty(property_name)) {
            if (auto alpha = subsystem->RuntimeAlphaOverride(); alpha.has_value()) {
                return WPDynamicValue(*alpha);
            }
        }
        if (IsParticleSizeProperty(property_name)) {
            if (auto size = subsystem->RuntimeSizeOverride(); size.has_value()) {
                return WPDynamicValue(*size);
            }
        }
        if (IsParticleRateProperty(property_name)) {
            if (auto rate = subsystem->RuntimeRateOverride(); rate.has_value()) {
                return WPDynamicValue(*rate);
            }
        }
    }
    return std::nullopt;
}

void LogInvalidParticlePropertyValue(const char* property_kind, int32_t layer_id,
                                     std::string_view property_name,
                                     const WPDynamicValue& value) {
    LOG_ERROR("SceneParticle%sApply: layer=%d property='%.*s' invalid-value=%s",
              property_kind,
              layer_id,
              static_cast<int>(property_name.size()),
              property_name.data(),
              value.describe().c_str());
}

template<typename Apply>
bool ApplyParticleSubsystemValue(Scene& scene, int32_t layer_id, Apply&& apply) {
    const auto& subsystems = scene.GetLayerRuntimeParticleSubsystems(layer_id);
    if (subsystems.empty()) return false;

    bool applied = false;
    for (auto* subsystem : subsystems) {
        if (subsystem == nullptr) continue;
        apply(*subsystem);
        applied = true;
    }
    return applied;
}

bool ApplyParticlePropertyValue(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                                std::string_view property_name, const WPDynamicValue& value) {
    if ((!IsParticleColorProperty(property_name) && !IsParticleAlphaProperty(property_name) &&
         !IsParticleSizeProperty(property_name) && !IsParticleRateProperty(property_name)) ||
        opaque == nullptr || opaque->scene == nullptr || layer_id == 0) {
        return false;
    }

    auto& scene = *opaque->scene;

    // Shared property names do not imply a particle owner. Establish subsystem membership
    // before decoding their values: an image's float2 size is valid image input, not an
    // invalid scalar particle override. Actual particle owners still use the validators below.
    if (scene.GetLayerRuntimeParticleSubsystems(layer_id).empty()) return false;

    if (IsParticleColorProperty(property_name)) {
        const auto color = NormalizeParticleColorValue(property_name, value);
        if (! color.has_value()) {
            LogInvalidParticlePropertyValue("Color", layer_id, property_name, value);
            return false;
        }
        return ApplyParticleSubsystemValue(scene, layer_id, [&](ParticleSubSystem& subsystem) {
            subsystem.SetRuntimeColorOverride(*color);
        });
    }

    if (IsParticleAlphaProperty(property_name)) {
        const auto alpha = NormalizeParticleAlphaValue(value);
        if (! alpha.has_value()) {
            LogInvalidParticlePropertyValue("Alpha", layer_id, property_name, value);
            return false;
        }
        return ApplyParticleSubsystemValue(scene, layer_id, [&](ParticleSubSystem& subsystem) {
            subsystem.SetRuntimeAlphaOverride(*alpha);
        });
    }

    if (IsParticleRateProperty(property_name)) {
        const auto rate = NormalizeParticleRateValue(value);
        if (! rate.has_value()) {
            LogInvalidParticlePropertyValue("Rate", layer_id, property_name, value);
            return false;
        }
        return ApplyParticleSubsystemValue(scene, layer_id, [&](ParticleSubSystem& subsystem) {
            subsystem.SetRuntimeRateOverride(*rate);
        });
    }

    const auto size = NormalizeParticleSizeValue(value);
    if (! size.has_value()) {
        LogInvalidParticlePropertyValue("Size", layer_id, property_name, value);
        return false;
    }
    return ApplyParticleSubsystemValue(scene, layer_id, [&](ParticleSubSystem& subsystem) {
        subsystem.SetRuntimeSizeOverride(*size);
    });
}

std::string LocalStoragePath(const WPSceneScriptHost::Opaque* opaque) {
    const auto scene_id =
        opaque != nullptr && opaque->scene != nullptr && ! opaque->scene->scene_id.empty()
            ? opaque->scene->scene_id
            : std::string("unknown_id");
    return "/cache/scenescript-localstorage/" + scene_id + ".json";
}

void LoadLocalStorage(WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->scene == nullptr || opaque->scene->vfs == nullptr) return;

    auto&      vfs  = *opaque->scene->vfs;
    const auto path = LocalStoragePath(opaque);
    if (! vfs.Contains(path)) return;

    nlohmann::json root;
    if (! PARSE_JSON(fs::GetFileContent(vfs, path), root)) return;
    if (root.contains("global") && root.at("global").is_object()) {
        opaque->local_storage_global = root.at("global");
    }
    if (root.contains("screen") && root.at("screen").is_object()) {
        opaque->local_storage_screen = root.at("screen");
    }
}

void SaveLocalStorage(const WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->scene == nullptr || opaque->scene->vfs == nullptr) return;

    auto stream = opaque->scene->vfs->OpenW(LocalStoragePath(opaque));
    if (! stream) return;

    nlohmann::json root = {
        { "global", opaque->local_storage_global },
        { "screen", opaque->local_storage_screen },
    };
    const std::string payload = root.dump();
    stream->Write(payload.data(), payload.size());
}

bool EnsureLocalStorageBucketObject(nlohmann::json* bucket, std::string_view location_name) {
    if (bucket == nullptr) return false;
    if (bucket->is_object()) return true;

    // Corrupted or legacy localStorage content is recoverable because WE scripts expect the
    // bucket to be recreated on demand. Log it as informational cleanup instead of an engine
    // error so expected self-healing does not pollute run.log.
    LOG_INFO("scene localStorage bucket '%.*s' is not an object, resetting",
             static_cast<int>(location_name.size()),
             location_name.data());
    *bucket = nlohmann::json::object();
    return true;
}

namespace
{

TextLayerRuntimeState*       FindTextLayerById(WPSceneScriptHost::Opaque* opaque, int32_t layer_id);
const TextLayerRuntimeState* FindTextLayerById(const WPSceneScriptHost::Opaque* opaque,
                                               int32_t                          layer_id);

WPSceneScriptHost::Opaque* GetOpaque(JSContext* context) {
    return static_cast<WPSceneScriptHost::Opaque*>(JS_GetContextOpaque(context));
}

ScriptInstance* FindInstance(WPSceneScriptHost::Opaque* opaque, uint32_t instance_id) {
    for (const auto& instance : opaque->instances) {
        if (instance->instance_id == instance_id) return instance.get();
    }
    return nullptr;
}

std::string DescribeScriptInstance(const WPSceneScriptHost::Opaque* opaque, uint32_t instance_id) {
    std::ostringstream description;
    description << "instance=" << instance_id;
    if (opaque == nullptr) return description.str();

    const auto* instance =
        FindInstance(const_cast<WPSceneScriptHost::Opaque*>(opaque), instance_id);
    if (instance == nullptr) return description.str();

    const auto& registration = instance->registration;
    description << ", target=" << TargetKindName(registration.target_kind)
                << ", objectId=" << registration.object_id;
    if (! registration.property_name.empty()) {
        description << ", property=" << registration.property_name;
    }
    if (registration.target_kind == WPSceneScriptTargetKind::AnimationLayer ||
        registration.target_kind == WPSceneScriptTargetKind::Effect) {
        description << ", targetIndex=" << registration.target_index;
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Effect) {
        description << ", targetId=" << registration.target_id;
    }

    if (auto* node =
            FindNodeById(const_cast<WPSceneScriptHost::Opaque*>(opaque), registration.object_id);
        node != nullptr && ! node->Name().empty()) {
        description << ", layer=" << node->Name();
    }

    return description.str();
}

PropertyAnimationInstance* FindPropertyAnimation(WPSceneScriptHost::Opaque* opaque,
                                                 uint32_t                   animation_id) {
    if (opaque == nullptr) return nullptr;
    for (auto& animation : opaque->property_animations) {
        if (animation.animation_id == animation_id) return &animation;
    }
    return nullptr;
}

const PropertyAnimationInstance* FindPropertyAnimation(const WPSceneScriptHost::Opaque* opaque,
                                                       uint32_t animation_id) {
    if (opaque == nullptr) return nullptr;
    for (const auto& animation : opaque->property_animations) {
        if (animation.animation_id == animation_id) return &animation;
    }
    return nullptr;
}

bool MatchesAnimationName(const WPSceneScriptRegistration& registration, std::string_view name) {
    return registration.property_name == name ||
           (registration.animation != nullptr && registration.animation->name == name);
}

PropertyAnimationInstance* FindPropertyAnimation(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                                                 std::string_view animation_name) {
    if (opaque == nullptr || layer_id == 0) return nullptr;
    for (auto& animation : opaque->property_animations) {
        // Layer wrappers retain the authored owner identity across visual, camera and sound
        // property dispatchers. A sound volume timeline needs no drawing node, but remains
        // addressable through that owner's property name or authored animation name.
        if (animation.registration.object_id != layer_id ||
            (animation.registration.target_kind != WPSceneScriptTargetKind::Layer &&
             animation.registration.target_kind != WPSceneScriptTargetKind::Camera &&
             animation.registration.target_kind != WPSceneScriptTargetKind::Sound)) {
            continue;
        }

        // Wallpaper Engine accepts both the owning property name and the authored timeline name
        // here. The latter is required by click scripts such as getAnimation("LogoShake") where the
        // animated property is "alpha" but the editor-visible animation name is "LogoShake".
        if (MatchesAnimationName(animation.registration, animation_name)) {
            return &animation;
        }
    }
    return nullptr;
}

const PropertyAnimationInstance* FindPropertyAnimation(const WPSceneScriptHost::Opaque* opaque,
                                                       int32_t                          layer_id,
                                                       std::string_view property_name) {
    if (opaque == nullptr || layer_id == 0) return nullptr;
    for (const auto& animation : opaque->property_animations) {
        // Reading a property's timeline uses the same owner-target membership as the mutable
        // lookup, including audio owners whose values are stored in mounted streams.
        if (animation.registration.object_id == layer_id &&
            animation.registration.property_name == property_name &&
            (animation.registration.target_kind == WPSceneScriptTargetKind::Layer ||
             animation.registration.target_kind == WPSceneScriptTargetKind::Camera ||
             animation.registration.target_kind == WPSceneScriptTargetKind::Sound)) {
            return &animation;
        }
    }
    return nullptr;
}

bool SameRegistrationTarget(const WPSceneScriptRegistration& lhs,
                            const WPSceneScriptRegistration& rhs) {
    if (lhs.target_kind != rhs.target_kind || lhs.object_id != rhs.object_id) return false;

    if (lhs.target_kind == WPSceneScriptTargetKind::Effect) {
        // Authored effect ids stay stable across parse failures and synthetic entries, while array
        // positions do not. Prefer ids when both sides have one; registrations without authored ids
        // are compared by their materialized effect index.
        if (lhs.target_id != 0 && rhs.target_id != 0) return lhs.target_id == rhs.target_id;
        return lhs.target_index == rhs.target_index;
    }

    if (lhs.target_kind == WPSceneScriptTargetKind::AnimationLayer) {
        return lhs.target_index == rhs.target_index;
    }

    // Different effect/model materials on one object may expose the same property name. Their
    // material resource is the target; ordinary layer targets are completely identified by id.
    return lhs.target_kind != WPSceneScriptTargetKind::MaterialUniform ||
           lhs.material == rhs.material;
}

PropertyAnimationInstance* FindPropertyAnimation(WPSceneScriptHost::Opaque*        opaque,
                                                 uint32_t                          instance_id,
                                                 const std::optional<std::string>& property_name) {
    if (opaque == nullptr) return nullptr;

    const auto* instance = FindInstance(opaque, instance_id);
    if (instance == nullptr) return nullptr;

    const bool named = property_name.has_value() && !property_name->empty();
    for (auto& animation : opaque->property_animations) {
        // An implicit lookup is tied to this property. A different property's
        // authored timeline can have the same name.
        const auto& registration = animation.registration;
        const bool match = named ? MatchesAnimationName(registration, *property_name)
                                 : registration.property_name == instance->registration.property_name;
        if (match && SameRegistrationTarget(registration, instance->registration)) return &animation;
    }
    return nullptr;
}

WPShaderValueUpdater* GetShaderUpdater(const WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->scene == nullptr || ! opaque->scene->shaderValueUpdater)
        return nullptr;
    return dynamic_cast<WPShaderValueUpdater*>(opaque->scene->shaderValueUpdater.get());
}

Eigen::Matrix4d ResolveLayerModelTransform(const WPSceneScriptHost::Opaque* opaque,
                                           SceneNode* node) {
    // Matrix reads use the same authored parent/bone evaluation as drawing. The query has fresh
    // caches so a script's preceding TRS or parent write is visible before the next GPU pass;
    // querying a matrix never rewrites the layer properties.
    return opaque->scene->shaderValueUpdater->ResolveModelTransformForProjection(
        node, nullptr, false);
}

const WPShaderValueData* GetNodeData(const WPSceneScriptHost::Opaque* opaque, SceneNode* node) {
    auto* updater = GetShaderUpdater(opaque);
    return updater != nullptr && node != nullptr ? updater->GetNodeData(node) : nullptr;
}

WPShaderValueData* GetNodeData(WPSceneScriptHost::Opaque* opaque, SceneNode* node) {
    auto* updater = GetShaderUpdater(opaque);
    return updater != nullptr && node != nullptr ? updater->GetNodeData(node) : nullptr;
}

// Shared with WPSceneScriptHostResidency.cpp (declared in the shared header).
} // namespace

SceneNode* FindNodeById(WPSceneScriptHost::Opaque* opaque, int32_t node_id) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    return opaque->scene->GetLayerNode(node_id);
}

SceneRegistrationRange CaptureSceneRegistrationRange(WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->scene == nullptr) {
        return SceneRegistrationRange {};
    }

    return SceneRegistrationRange {
        .binding_start = opaque->scene->bindingRegistrations.size(),
        .animation_start = opaque->scene->propertyAnimationRegistrations.size(),
        .script_start = opaque->scene->scriptRegistrations.size(),
    };
}

bool SceneRegistrationRangeHasNewEntries(WPSceneScriptHost::Opaque* opaque,
                                         const SceneRegistrationRange& range) {
    if (opaque == nullptr || opaque->scene == nullptr) return false;
    return range.binding_start < range.binding_end ||
           range.animation_start < range.animation_end ||
           range.script_start < range.script_end;
}

void RegisterSceneRegistrationRange(WPSceneScriptHost::Opaque* opaque,
                                    const SceneRegistrationRange& range) {
    if (opaque == nullptr || opaque->scene == nullptr) return;

    auto resolved_range = range;
    if (resolved_range.binding_end == std::numeric_limits<std::size_t>::max()) {
        resolved_range.binding_end = opaque->scene->bindingRegistrations.size();
    }
    if (resolved_range.animation_end == std::numeric_limits<std::size_t>::max()) {
        resolved_range.animation_end = opaque->scene->propertyAnimationRegistrations.size();
    }
    if (resolved_range.script_end == std::numeric_limits<std::size_t>::max()) {
        resolved_range.script_end = opaque->scene->scriptRegistrations.size();
    }
    resolved_range.binding_end = std::max(
        resolved_range.binding_start,
        std::min(resolved_range.binding_end, opaque->scene->bindingRegistrations.size()));
    resolved_range.animation_end = std::max(
        resolved_range.animation_start,
        std::min(resolved_range.animation_end,
                 opaque->scene->propertyAnimationRegistrations.size()));
    resolved_range.script_end = std::max(
        resolved_range.script_start,
        std::min(resolved_range.script_end, opaque->scene->scriptRegistrations.size()));
    if (! SceneRegistrationRangeHasNewEntries(opaque, resolved_range)) return;

    if (opaque->applying_user_properties) {
        // A property callback can create a dynamic layer while ApplyUserProperties() is iterating
        // the current binding vector. Queue its newly parsed registrations until that pass ends so
        // vector growth cannot invalidate the active dispatch entry, while the same property payload
        // still reaches bindings installed by the callback.
        opaque->pending_scene_registration_ranges.push_back(std::move(resolved_range));
        return;
    }

    if (! opaque->scene->scriptHost) return;

    auto* host = opaque->scene->scriptHost.get();

    for (std::size_t i = resolved_range.binding_start; i < resolved_range.binding_end; ++i) {
        host->RegisterPropertyBinding(opaque->scene->bindingRegistrations[i]);
    }
    for (std::size_t i = resolved_range.animation_start; i < resolved_range.animation_end; ++i) {
        host->RegisterPropertyAnimation(opaque->scene->propertyAnimationRegistrations[i]);
    }
    for (std::size_t i = resolved_range.script_start; i < resolved_range.script_end; ++i) {
        host->RegisterPropertyScript(opaque->scene->scriptRegistrations[i]);
    }
}

namespace
{

void FlushPendingSceneRegistrationRanges(WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr) return;

    while (! opaque->pending_scene_registration_ranges.empty()) {
        std::vector<SceneRegistrationRange> pending;
        pending.swap(opaque->pending_scene_registration_ranges);
        for (const auto& range : pending) {
            RegisterSceneRegistrationRange(opaque, range);
        }
    }
}

std::optional<uint32_t> FindSoundHandleByLayerId(const WPSceneScriptHost::Opaque* opaque,
                                                 int32_t                          layer_id) {
    if (opaque == nullptr || opaque->scene == nullptr) return std::nullopt;
    return opaque->scene->GetLayerSoundHandle(layer_id);
}

std::optional<WPDynamicValue> ReadSoundPropertyValue(const WPSceneScriptHost::Opaque* opaque,
                                                     int32_t                          layer_id,
                                                     std::string_view property_name) {
    if (property_name != "volume") return std::nullopt;
    if (opaque == nullptr || opaque->scene == nullptr || opaque->scene->soundManager == nullptr) {
        return std::nullopt;
    }

    const auto sound_handle = FindSoundHandleByLayerId(opaque, layer_id);
    if (! sound_handle.has_value()) return std::nullopt;
    return WPDynamicValue(opaque->scene->soundManager->StreamVolume(*sound_handle));
}

bool ApplySoundPropertyValue(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                             std::string_view property_name, const WPDynamicValue& value) {
    if (property_name != "volume") return false;
    if (opaque == nullptr || opaque->scene == nullptr || opaque->scene->soundManager == nullptr) {
        return false;
    }

    const auto sound_handle = FindSoundHandleByLayerId(opaque, layer_id);
    if (! sound_handle.has_value()) return false;

    float volume = 0.0f;
    if (! value.tryGet(&volume)) return false;

    // Sound objects are not represented by SceneNode materials, so the live user-property path must
    // write straight into the mounted stream channel. This mirrors a cold parse where WPSoundParser
    // passes the resolved `volume` value directly to SoundManager::MountStream().
    const bool applied = opaque->scene->soundManager->SetStreamVolume(*sound_handle, volume);
    if (applied) {
        LOG_INFO("SceneSoundApply: layer=%d property='volume' value=%.3f handle=%u",
                 layer_id,
                 volume,
                 *sound_handle);
    }
    return applied;
}

TextLayerRuntimeState* FindTextLayerById(WPSceneScriptHost::Opaque* opaque, int32_t layer_id) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    return opaque->scene->FindTextLayerState(layer_id);
}

const TextLayerRuntimeState* FindTextLayerById(const WPSceneScriptHost::Opaque* opaque,
                                               int32_t                          layer_id) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    return static_cast<const Scene*>(opaque->scene)->FindTextLayerState(layer_id);
}

std::optional<WPDynamicValue> ReadTextLayerPropertyValue(const WPSceneScriptHost::Opaque* opaque,
                                                         int32_t                          layer_id,
                                                         std::string_view property_name) {
    const auto* state = FindTextLayerById(opaque, layer_id);
    if (state == nullptr) return std::nullopt;
    if (property_name == "size" && !EnsureTextLayerLayout(*opaque->scene, layer_id))
        return std::nullopt;
    const auto result = ReadTextLayerProperty(*state, property_name);
    // Runtime property reads happen before every registered script update. They are intentionally
    // silent unless a later mutation occurs, because per-frame "read current value" diagnostics
    // were producing more work than the text update itself during Clock minute rollovers.
    return result;
}

bool ApplyTextLayerPropertyValue(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                                 std::string_view property_name, const WPDynamicValue& value) {
    if (opaque == nullptr || opaque->scene == nullptr) return false;

    auto* state = FindTextLayerById(opaque, layer_id);
    if (state == nullptr) return false;

    if (property_name == "size") {
        std::array<float, 2> display_size {};
        if (! value.tryGet(&display_size)) return false;
        if (! wallpaper::ApplyTextLayerDisplaySize(*state, display_size)) {
            return false;
        }
    } else if (! wallpaper::ApplyTextLayerPropertyValue(*state, property_name, value)) {
        return false;
    }

    if (property_name == "name") {
        for (auto it = opaque->scene->layerNameToId.begin();
             it != opaque->scene->layerNameToId.end();) {
            if (it->second == layer_id) {
                it = opaque->scene->layerNameToId.erase(it);
            } else {
                ++it;
            }
        }
        opaque->scene->layerNameToId[state->object.name] = layer_id;
        if (auto* node = FindNodeById(opaque, layer_id)) node->SetName(state->object.name);
        return true;
    }

    const auto update_strategy =
        wallpaper::ResolveTextLayerPropertyUpdateStrategy(*state, property_name);
    if (update_strategy == TextLayerPropertyUpdateStrategy::MaterialOnly) {
        if (auto* node = FindNodeById(opaque, layer_id); node != nullptr) {
            return SyncTextLayerSceneMaterials(*opaque->scene, layer_id);
        }
        return true;
    }

    if (update_strategy == TextLayerPropertyUpdateStrategy::RasterStateOnly) {
        // Text-owner depth selects immutable state on the selected final effect draw. Publish
        // the new owner value before rebuilding invocation descriptions so their pipeline
        // residency comparison sees the effective change. Glyph metrics, atlas pages and the
        // retained effect material's own testing/writing selections remain untouched.
        if (! SyncTextLayerSceneMaterials(*opaque->scene, layer_id)) return false;
        opaque->scene->MarkRenderGraphTopologyDirty();
        return true;
    }

    if (update_strategy == TextLayerPropertyUpdateStrategy::TransformOnly) {
        if (! UpdateTextLayerSceneTransform(*opaque->scene, layer_id)) return false;
    } else if (update_strategy == TextLayerPropertyUpdateStrategy::BridgeResourceResize) {
        if (! UpdateTextLayerSceneBridgeResources(*opaque->scene, layer_id)) return false;
    } else if (! RebuildTextLayerSceneLayout(*opaque->scene, layer_id)) {
        return false;
    }

    // The dedicated text runtime actions now own the render-graph resource decision for text. They
    // distinguish cheap camera/mesh adjustments from the rare cases where an effect render target
    // truly needs more GPU capacity. Re-marking the graph dirty here would bring back the old
    // minute-boundary hitch by forcing every size change through the resource rebuild path.
    return true;
}

int32_t FindNodeId(const WPSceneScriptHost::Opaque* opaque, const SceneNode* node) {
    if (opaque == nullptr || opaque->scene == nullptr) return 0;
    return opaque->scene->FindLayerIdByNode(node);
}

int32_t FindOwningLayerId(const WPSceneScriptHost::Opaque* opaque, const SceneNode* node) {
    if (opaque == nullptr || opaque->scene == nullptr) return 0;
    return opaque->scene->LayerIdForNode(node);
}

// Shared with WPSceneScriptHostResidency.cpp (declared in the shared header).
} // namespace

void EnsureTextureAnimationStatesForNode(WPSceneScriptHost::Opaque* opaque, SceneNode* node) {
    if (opaque == nullptr || opaque->scene == nullptr || node == nullptr ||
        node->Mesh() == nullptr || node->Mesh()->Material() == nullptr) {
        return;
    }

    auto&       states   = opaque->texture_states[node];
    const auto& textures = opaque->scene->textures;
    const auto& material = *node->Mesh()->Material();
    for (usize slot = 0; slot < material.textures.size(); slot++) {
        const auto& name = material.Texture(slot);
        const auto it = name.empty() ? textures.end() : textures.find(name);
        if (it == textures.end() || !it->second.isSprite) {
            states.erase(slot);
            continue;
        }
        const auto& texture = it->second;
        const auto previous = states.find(slot);
        if (previous != states.end() && previous->second.shared == texture.spritePlayback) continue;
        states[slot] = TextureAnimationState {
            .shared = texture.spritePlayback,
            .playback = texture.spritePlayback,
        };
    }

    if (states.empty()) {
        opaque->texture_states.erase(node);
    }
}

namespace
{

SceneNode* ResolveTextureAnimationNode(WPSceneScriptHost::Opaque* opaque, SceneNode* node,
                                       usize slot) {
    if (opaque == nullptr || node == nullptr) return nullptr;

    EnsureTextureAnimationStatesForNode(opaque, node);
    const auto direct_it = opaque->texture_states.find(node);
    if (direct_it != opaque->texture_states.end() && direct_it->second.count(slot) != 0) {
        return node;
    }

    const int32_t layer_id = FindOwningLayerId(opaque, node);
    if (layer_id == 0 || opaque->scene == nullptr) return nullptr;

    for (auto* runtime_node : opaque->scene->GetLayerRuntimeNodes(layer_id)) {
        if (runtime_node == nullptr) continue;
        EnsureTextureAnimationStatesForNode(opaque, runtime_node);
        const auto state_it = opaque->texture_states.find(runtime_node);
        if (state_it != opaque->texture_states.end() && state_it->second.count(slot) != 0) {
            return runtime_node;
        }
    }

    return nullptr;
}

void CollectVideoTextureKeysForNode(const WPSceneScriptHost::Opaque* opaque, SceneNode* node,
                                    std::vector<std::string>*        out_keys,
                                    std::unordered_set<std::string>* seen_keys) {
    if (opaque == nullptr || opaque->scene == nullptr || node == nullptr || out_keys == nullptr ||
        seen_keys == nullptr || node->Mesh() == nullptr || node->Mesh()->Material() == nullptr) {
        return;
    }

    const auto& material = *node->Mesh()->Material();
    for (usize slot = 0; slot < material.textures.size(); ++slot) {
        const auto& key = material.Texture(slot);
        if (key.empty() || seen_keys->count(key) != 0) continue;
        const auto texture_it = opaque->scene->textures.find(key);
        if (texture_it == opaque->scene->textures.end() || ! texture_it->second.isVideo) continue;
        seen_keys->insert(key);
        out_keys->push_back(key);
    }
}

std::vector<std::string> ResolveVideoTextureKeysForNode(WPSceneScriptHost::Opaque* opaque,
                                                        SceneNode*                 node) {
    std::vector<std::string> keys;
    if (opaque == nullptr || opaque->scene == nullptr || node == nullptr) return keys;

    std::unordered_set<std::string> seen_keys;
    CollectVideoTextureKeysForNode(opaque, node, &keys, &seen_keys);

    int32_t layer_id = FindOwningLayerId(opaque, node);
    if (layer_id == 0) layer_id = FindNodeId(opaque, node);
    if (layer_id == 0) return keys;

    // Video layers can render through runtime child/source nodes instead of the authored layer
    // proxy node. Walk the whole runtime-node set so getVideoTexture() controls the decoder that
    // actually feeds the prepared custom-shader pass.
    for (auto* runtime_node : opaque->scene->GetLayerRuntimeNodes(layer_id)) {
        CollectVideoTextureKeysForNode(opaque, runtime_node, &keys, &seen_keys);
    }

    return keys;
}

SceneNode* ResolvePuppetLayerNode(const WPSceneScriptHost::Opaque* opaque, SceneNode* node) {
    if (opaque == nullptr || node == nullptr) return nullptr;

    if (const auto* data = GetNodeData(opaque, node);
        data != nullptr && data->puppet_layer.hasPuppet()) {
        return node;
    }

    const int32_t layer_id = FindOwningLayerId(opaque, node);
    if (layer_id == 0 || opaque->scene == nullptr) return nullptr;

    for (auto* runtime_node : opaque->scene->GetLayerRuntimeNodes(layer_id)) {
        if (runtime_node == nullptr) continue;
        if (const auto* data = GetNodeData(opaque, runtime_node);
            data != nullptr && data->puppet_layer.hasPuppet()) {
            return runtime_node;
        }
    }

    return nullptr;
}

std::vector<SceneNode*> CollectPuppetLayerNodes(const WPSceneScriptHost::Opaque* opaque,
                                                SceneNode*                       node) {
    std::vector<SceneNode*> result;
    if (opaque == nullptr || node == nullptr || opaque->scene == nullptr) return result;

    std::unordered_set<const void*> seen_runtimes;
    auto                            add_if_puppet = [&](SceneNode* candidate) {
        if (candidate == nullptr) return;
        if (const auto* data = GetNodeData(opaque, candidate);
            data != nullptr && data->puppet_layer.hasPuppet()) {
            if (!seen_runtimes.insert(data->puppet_layer.RuntimeIdentity()).second) return;
            result.push_back(candidate);
        }
    };

    // Effect-backed puppet layers are represented by several runtime nodes, but those consumers now
    // share one WPPuppetLayer pose owner. Return one representative node per runtime identity so a
    // script mutation is applied once and every pass observes the same revision/snapshot.
    add_if_puppet(node);

    int32_t layer_id = FindOwningLayerId(opaque, node);
    if (layer_id == 0) layer_id = FindNodeId(opaque, node);
    if (layer_id == 0) return result;

    for (auto* runtime_node : opaque->scene->GetLayerRuntimeNodes(layer_id)) {
        add_if_puppet(runtime_node);
    }

    if (auto* effect_layer = opaque->scene->FindImageEffectLayer(layer_id);
        effect_layer != nullptr) {
        for (std::size_t effect_index = 0; effect_index < effect_layer->EffectCount();
             effect_index++) {
            auto& effect = effect_layer->GetEffect(effect_index);
            for (auto& effect_node : effect->nodes) {
                add_if_puppet(effect_node.sceneNode.get());
            }
        }
    }

    return result;
}

std::optional<int32_t> ResolveLayerReference(JSContext* context, WPSceneScriptHost::Opaque* opaque,
                                             JSValueConst value) {
    if (opaque == nullptr || opaque->scene == nullptr) return std::nullopt;

    int32_t layer_id = 0;
    if (JS_ToInt32(context, &layer_id, value) == 0) {
        if (opaque->scene->HasLayerNodeSlot(layer_id)) return layer_id;
    }

    std::string layer_name;
    if (ReadJSString(context, value, &layer_name)) {
        auto it = opaque->scene->layerNameToId.find(layer_name);
        if (it != opaque->scene->layerNameToId.end()) return it->second;
    }

    if (JS_IsObject(value)) {
        JSValue node_id_value = JS_GetPropertyStr(context, value, "__nodeId");
        if (! JS_IsException(node_id_value)) {
            int32_t node_id = 0;
            if (JS_ToInt32(context, &node_id, node_id_value) == 0 &&
                opaque->scene->HasLayerNodeSlot(node_id)) {
                JS_FreeValue(context, node_id_value);
                return node_id;
            }
        }
        JS_FreeValue(context, node_id_value);
    }

    return std::nullopt;
}

std::shared_ptr<SceneNode> ExtractChildNode(SceneNode* parent, SceneNode* child) {
    if (parent == nullptr || child == nullptr) return nullptr;
    auto& children = parent->GetChildren();
    for (auto it = children.begin(); it != children.end(); ++it) {
        if (it->get() != child) continue;
        auto extracted = *it;
        children.erase(it);
        return extracted;
    }
    return nullptr;
}

SceneNode* GetLogicalParentNode(const WPSceneScriptHost::Opaque* opaque, SceneNode* node) {
    if (opaque == nullptr || opaque->scene == nullptr || node == nullptr) return nullptr;
    const int32_t layer_id = FindNodeId(opaque, node);
    if (layer_id == 0) return nullptr;
    const auto binding = opaque->scene->GetLayerParentBinding(layer_id);
    if (binding.parent_id == 0) return nullptr;
    return FindNodeById(const_cast<WPSceneScriptHost::Opaque*>(opaque), binding.parent_id);
}

std::shared_ptr<SceneNode> ExtractNodeFromSceneGraph(WPSceneScriptHost::Opaque* opaque,
                                                     SceneNode*                 node) {
    if (opaque == nullptr || opaque->scene == nullptr || opaque->scene->sceneGraph == nullptr ||
        node == nullptr) {
        return nullptr;
    }

    if (auto* parent = node->Parent(); parent != nullptr) {
        return ExtractChildNode(parent, node);
    }
    return ExtractChildNode(opaque->scene->sceneGraph.get(), node);
}

bool IsLogicalAncestor(const WPSceneScriptHost::Opaque* opaque, SceneNode* node,
                       SceneNode* ancestor) {
    if (opaque == nullptr || opaque->scene == nullptr || node == nullptr || ancestor == nullptr)
        return false;
    const int32_t ancestor_id = FindNodeId(opaque, ancestor);
    int32_t       current_id  = FindNodeId(opaque, node);
    while (current_id != 0) {
        const auto binding = opaque->scene->GetLayerParentBinding(current_id);
        current_id         = binding.parent_id;
        if (current_id == ancestor_id) return true;
    }
    return false;
}

struct ScriptAttachmentBinding {
    uint32_t        bone_index { 0xFFFFFFFFu };
    Eigen::Affine3f bind_transform { Eigen::Affine3f::Identity() };
    std::string     attachment_name;
};

std::optional<ScriptAttachmentBinding>
ResolveAttachmentBindingForScript(JSContext* context, JSValueConst value, const WPPuppet& puppet) {
    if (JS_IsUndefined(value) || JS_IsNull(value)) return std::nullopt;

    if (JS_IsNumber(value)) {
        int32_t numeric = -1;
        if (JS_ToInt32(context, &numeric, value) != 0 || numeric < 0) return std::nullopt;
        const auto index = static_cast<size_t>(numeric);
        if (index < puppet.attachments.size()) {
            return ScriptAttachmentBinding {
                .bone_index       = puppet.attachments[index].bone_index,
                .bind_transform   = puppet.attachments[index].bind_transform,
                .attachment_name  = std::to_string(numeric),
            };
        }
        if (index < puppet.bones.size()) {
            return ScriptAttachmentBinding {
                .bone_index      = static_cast<uint32_t>(numeric),
                .attachment_name = std::to_string(numeric),
            };
        }
        return std::nullopt;
    }

    std::string name;
    if (! ReadJSString(context, value, &name)) return std::nullopt;
    if (const auto* attachment = puppet.FindAttachment(name)) {
        return ScriptAttachmentBinding {
            .bone_index       = attachment->bone_index,
            .bind_transform   = attachment->bind_transform,
            .attachment_name  = name,
        };
    }
    const auto bone_index = puppet.FindBoneIndex(name);
    if (bone_index == 0xFFFFFFFFu) return std::nullopt;
    return ScriptAttachmentBinding {
        .bone_index      = bone_index,
        .attachment_name = name,
    };
}

bool AttachNodeSharedPtrToParent(WPSceneScriptHost::Opaque*        opaque,
                                 const std::shared_ptr<SceneNode>& node, SceneNode* parent) {
    if (opaque == nullptr || opaque->scene == nullptr || opaque->scene->sceneGraph == nullptr ||
        ! node) {
        return false;
    }
    if (parent != nullptr) {
        parent->AppendChild(node);
    } else {
        opaque->scene->sceneGraph->AppendChild(node);
    }
    return true;
}

bool RebindLayerParent(WPSceneScriptHost::Opaque* opaque, SceneNode* node, SceneNode* new_parent,
                       std::optional<ScriptAttachmentBinding> attachment_binding,
                       bool                                   adjust_transforms) {
    if (opaque == nullptr || opaque->scene == nullptr || node == nullptr) return false;
    const int32_t layer_id = FindNodeId(opaque, node);
    if (layer_id == 0) return false;

    auto*           data          = GetNodeData(opaque, node);
    Eigen::Affine3f current_world = Eigen::Affine3f::Identity();
    current_world.matrix() = ResolveLayerModelTransform(opaque, node).cast<float>();

    const Eigen::Affine3f          local_before(node->GetLocalTrans().cast<float>());
    std::optional<Eigen::Matrix4d> attachment_world;
    if (attachment_binding.has_value()) {
        if (new_parent == nullptr || data == nullptr) return false;
        attachment_world =
            GetAttachmentWorldTransform(opaque,
                                        new_parent,
                                        WPPuppet::Attachment {
                                            .bone_index = attachment_binding->bone_index,
                                            .bind_transform = attachment_binding->bind_transform,
                                        });
        if (! attachment_world.has_value()) return false;
    }

    auto detached_node = ExtractNodeFromSceneGraph(opaque, node);
    if (! detached_node) return false;

    if (data != nullptr) {
        data->transform_binding = {};
    }

    Eigen::Affine3f updated_local = local_before;
    SceneNode*      scene_parent  = nullptr;

    if (attachment_binding.has_value()) {
        if (adjust_transforms) {
            updated_local = Eigen::Affine3f(
                (attachment_world->inverse() * current_world.matrix().cast<double>())
                    .cast<float>());
        }

        data->AttachToBone(new_parent,
                           attachment_binding->bone_index,
                           attachment_binding->bind_transform);
        scene_parent = nullptr;
    } else if (new_parent != nullptr) {
        if (data != nullptr) {
            if (adjust_transforms) {
                const Eigen::Matrix4d parent_model = RemoveImageAlignmentOffsetFromModel(
                    ResolveLayerModelTransform(opaque, new_parent), new_parent->AlignmentOffset());
                updated_local = Eigen::Affine3f(
                    (parent_model.inverse() * current_world.matrix().cast<double>()).cast<float>());
            }
            data->InheritParentTransform(new_parent);
            scene_parent = nullptr;
        } else {
            if (adjust_transforms) {
                const Eigen::Matrix4d parent_model = RemoveImageAlignmentOffsetFromModel(
                    ResolveLayerModelTransform(opaque, new_parent), new_parent->AlignmentOffset());
                updated_local = Eigen::Affine3f(
                    (parent_model.inverse() * current_world.matrix().cast<double>()).cast<float>());
            }
            scene_parent = new_parent;
        }
    } else {
        if (adjust_transforms) {
            updated_local = current_world;
        }
        scene_parent = nullptr;
    }

    node->SetLocalAffine(updated_local);
    if (! AttachNodeSharedPtrToParent(opaque, detached_node, scene_parent)) return false;
    const int32_t parent_layer_id = new_parent != nullptr ? FindNodeId(opaque, new_parent) : 0;
    opaque->scene->SetLayerParentBinding(
        layer_id,
        parent_layer_id,
        attachment_binding.has_value() ? attachment_binding->attachment_name : std::string {});
    opaque->scene->ApplyLayerVisibility(layer_id);
    opaque->scene->MarkRenderGraphTopologyDirty();
    ResortLayerTree(opaque->scene->sceneGraph.get(), opaque);
    return true;
}

void CollectLayerNodesForDestroy(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                                 SceneNode* node, std::unordered_set<SceneNode*>& out_nodes) {
    if (node == nullptr || out_nodes.contains(node)) return;
    out_nodes.insert(node);
    auto& children = node->GetChildren();
    for (auto it = children.begin(); it != children.end();) {
        auto child = *it++;
        const auto child_owner = opaque->scene->LayerIdForNode(child.get());
        if (child_owner != 0 && child_owner != layer_id) {
            // A physical render subtree can cross authored ownership boundaries. Keep the other
            // owner's entire subtree alive and change only its physical attachment. Detaching
            // preserves its existing local TRS; decomposing a world matrix here would change
            // those authored properties.
            node->RemoveChild(child.get());
            opaque->scene->sceneGraph->AppendChild(child);
            LOG_INFO("SceneLayerDestroyPreserve: layer=%d child-owner=%d node='%s'",
                     layer_id, child_owner, child->Name().c_str());
            continue;
        }
        CollectLayerNodesForDestroy(opaque, layer_id, child.get(), out_nodes);
    }
}

void ClearDestroyedParentTransformBindings(WPSceneScriptHost::Opaque* opaque, int32_t layer_id) {
    for (const auto child_id : opaque->scene->GetLayerChildren(layer_id)) {
        size_t cleared_bindings = 0;
        for (auto* node : opaque->scene->GetLayerRuntimeNodes(child_id)) {
            auto* data = GetNodeData(opaque, node);
            if (data != nullptr &&
                opaque->scene->LayerIdForNode(data->TransformParent()) == layer_id) {
                data->transform_binding = {};
                ++cleared_bindings;
            }
        }
        // Routed children already reside at the graph root, so physical subtree evacuation
        // alone does not clear their inherited or bone-attached parent handle. The canonical
        // parent id and attachment are cleared together by Scene::DestroySceneObject below.
        LOG_INFO("SceneLayerDestroyDetach: layer=%d child=%d transform-bindings=%zu "
                 "adjust-transforms=0",
                 layer_id, child_id, cleared_bindings);
    }
}

} // namespace

void FreeScriptInstance(JSContext* context, ScriptInstance& instance) {
    if (context == nullptr) return;
    if (instance.initialized && ! JS_IsUndefined(instance.destroy_fn)) {
        JSValue result = JS_Call(context, instance.destroy_fn, JS_UNDEFINED, 0, nullptr);
        if (JS_IsException(result)) {
            LogQuickJSException(context, "destroy");
        }
        JS_FreeValue(context, result);
    }

    FreeJSValue(context, instance.script_properties);
    FreeJSValue(context, instance.exports);
    FreeJSValue(context, instance.init_fn);
    FreeJSValue(context, instance.update_fn);
    FreeJSValue(context, instance.apply_user_properties_fn);
    FreeJSValue(context, instance.apply_general_settings_fn);
    FreeJSValue(context, instance.cursor_enter_fn);
    FreeJSValue(context, instance.cursor_leave_fn);
    FreeJSValue(context, instance.cursor_move_fn);
    FreeJSValue(context, instance.cursor_down_fn);
    FreeJSValue(context, instance.cursor_up_fn);
    FreeJSValue(context, instance.cursor_click_fn);
    FreeJSValue(context, instance.media_thumbnail_changed_fn);
    FreeJSValue(context, instance.media_properties_changed_fn);
    FreeJSValue(context, instance.media_playback_changed_fn);
    FreeJSValue(context, instance.destroy_fn);
    FreeJSValue(context, instance.resize_screen_fn);
}

void ResortSceneLayerTree(const WPSceneScriptHost::Opaque& opaque) {
    ResortLayerTree(opaque.scene->sceneGraph.get(), &opaque);
}

namespace
{

void ResortChildLayers(SceneNode* parent, const WPSceneScriptHost::Opaque* opaque) {
    if (parent == nullptr || opaque == nullptr || opaque->scene == nullptr) return;

    auto& children = parent->GetChildren();
    if (children.size() < 2) return;

    std::unordered_map<int32_t, size_t> order_index;
    for (size_t index = 0; index < opaque->scene->layerOrder.size(); index++) {
        order_index[opaque->scene->layerOrder[index]] = index;
    }

    std::vector<std::shared_ptr<SceneNode>> original_children(children.begin(), children.end());
    std::vector<bool>                       orderable_slots;
    std::vector<std::shared_ptr<SceneNode>> orderable_children;
    orderable_slots.reserve(original_children.size());
    for (const auto& child : original_children) {
        const auto owner_id  = FindOwningLayerId(opaque, child.get());
        const bool orderable = owner_id > 0 && order_index.contains(owner_id);
        orderable_slots.push_back(orderable);
        if (orderable) orderable_children.push_back(child);
    }

    if (orderable_children.size() < 2) return;

    std::stable_sort(orderable_children.begin(),
                     orderable_children.end(),
                     [&order_index, &opaque](const auto& lhs, const auto& rhs) {
                         const auto lhs_owner = FindOwningLayerId(opaque, lhs.get());
                         const auto rhs_owner = FindOwningLayerId(opaque, rhs.get());
                         const auto lhs_it    = order_index.find(lhs_owner);
                         const auto rhs_it    = order_index.find(rhs_owner);
                         const auto lhs_order = lhs_it == order_index.end()
                                                    ? std::numeric_limits<size_t>::max()
                                                    : lhs_it->second;
                         const auto rhs_order = rhs_it == order_index.end()
                                                    ? std::numeric_limits<size_t>::max()
                                                    : rhs_it->second;
                         return lhs_order < rhs_order;
                     });

    std::list<std::shared_ptr<SceneNode>> reordered;
    size_t                                orderable_index = 0;
    for (size_t index = 0; index < original_children.size(); index++) {
        if (orderable_slots[index]) {
            reordered.push_back(orderable_children[orderable_index++]);
        } else {
            reordered.push_back(original_children[index]);
        }
    }
    children = std::move(reordered);
}

void ResortLayerTree(SceneNode* parent, const WPSceneScriptHost::Opaque* opaque) {
    if (parent == nullptr) return;
    ResortChildLayers(parent, opaque);
    for (const auto& child : parent->GetChildren()) {
        ResortLayerTree(child.get(), opaque);
    }
}

void ProcessPendingSceneLayerDestroy(WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->scene == nullptr || opaque->runtime.context == nullptr ||
        opaque->pending_destroy_layer_ids.empty()) {
        return;
    }

    JSContext*           context = opaque->runtime.context;
    std::vector<int32_t> pending = std::move(opaque->pending_destroy_layer_ids);
    opaque->pending_destroy_layer_ids.clear();

    std::vector<std::pair<int32_t, LayerResidencyResources>> retired_resources;
    std::unordered_set<std::string> retired_render_targets;

    for (const int32_t layer_id : pending) {
        // Capture this owner's resources before its descriptors disappear. A surviving parent's
        // last-child callback can select different shared targets later in this same batch;
        // release decisions therefore use the final surviving owners after the loop.
        retired_resources.emplace_back(
            layer_id, CollectLayerResidencyResources(*opaque->scene, layer_id));
        ClearDestroyedParentTransformBindings(opaque, layer_id);

        std::unordered_set<SceneNode*>          destroyed_nodes;
        std::vector<std::shared_ptr<SceneNode>> detached_roots;
        for (SceneNode* runtime_node : opaque->scene->GetLayerRuntimeNodes(layer_id)) {
            if (runtime_node == nullptr || destroyed_nodes.contains(runtime_node)) continue;
            CollectLayerNodesForDestroy(opaque, layer_id, runtime_node, destroyed_nodes);
            if (auto* parent = runtime_node->Parent()) {
                if (auto detached = ExtractChildNode(parent, runtime_node)) {
                    detached_roots.push_back(std::move(detached));
                }
            }
        }

        // Effect nodes are owned by the bridge rather than the physical graph. Their animation
        // and shader records have the same owner lifetime and must be included in retirement.
        if (auto* bridge = opaque->scene->FindImageEffectLayer(layer_id)) {
            for (size_t index = 0; index < bridge->EffectCount(); ++index) {
                for (const auto& effect_node : bridge->GetEffect(index)->nodes) {
                    destroyed_nodes.insert(effect_node.sceneNode.get());
                }
            }
        }

        // Script destruction queues one authored owner. Children keep their own script instances,
        // timers and property animations even if they used to share a physical tree.
        std::unordered_set<uint32_t> removed_instance_ids;
        auto&                        instances = opaque->instances;
        // Destroy callbacks can create scripted layers and synchronously dispatch properties.
        // Erase list nodes without moving surviving unique_ptrs: sequence compaction would leave
        // null entries visible to that nested dispatch when a layer's refreshed material scripts
        // follow other owners in the registry. The selected instance stays discoverable until its
        // own callback returns; previously retired instances have already left the live registry.
        instances.remove_if([&](const std::unique_ptr<ScriptInstance>& instance) {
            if (instance->registration.object_id != layer_id) return false;
            removed_instance_ids.insert(instance->instance_id);
            FreeScriptInstance(context, *instance);
            return true;
        });

        auto& timers = opaque->timers;
        timers.erase(
            std::remove_if(timers.begin(),
                           timers.end(),
                           [&](ScriptTimer& timer) {
                               if (! removed_instance_ids.contains(timer.owner_instance_id))
                                   return false;
                               FreeJSValue(context, timer.callback);
                               return true;
                           }),
            timers.end());

        opaque->property_animations.erase(
            std::remove_if(opaque->property_animations.begin(),
                           opaque->property_animations.end(),
                           [&](const PropertyAnimationInstance& animation) {
                               return animation.registration.object_id == layer_id;
                           }),
            opaque->property_animations.end());

        for (SceneNode* node : destroyed_nodes) {
            if (auto* updater = GetShaderUpdater(opaque)) {
                updater->RemoveDrawData(node);
                // A text source initializer is owned by its retained bridge, not the node tree.
                // Retire its uniform record while the primitive still owns that draw identity.
                if (auto* text = node->Text(); text != nullptr && text->bridge.framebuffer_source) {
                    updater->RemoveDrawData(*text->bridge.framebuffer_source);
                }
            }
            opaque->texture_states.erase(node);
            if (auto it = opaque->video_texture_callbacks.find(node);
                it != opaque->video_texture_callbacks.end()) {
                for (auto& binding : it->second) FreeJSValue(context, binding.callback);
                opaque->video_texture_callbacks.erase(it);
            }
            auto animation_state_it = opaque->animation_layer_states.find(node);
            if (animation_state_it != opaque->animation_layer_states.end()) {
                for (auto& [index, state] : animation_state_it->second) {
                    (void)index;
                    for (auto& callback : state.ended_callbacks) {
                        FreeJSValue(context, callback);
                    }
                }
                opaque->animation_layer_states.erase(animation_state_it);
            }
        }

        // The layer's nodes were just detached above and are freed when detached_roots goes out
        // of scope, so drop the object's draw-handle records at the same point the former
        // Scene-level map entry was erased.
        opaque->scene->ClearLayerRuntimeNodes(layer_id);
        // The mounted sound stream must be stopped while the SceneObject that records its handle
        // still exists, so unmount before the identity is destroyed below.
        if (const auto sound_handle = opaque->scene->GetLayerSoundHandle(layer_id);
            sound_handle.has_value() && opaque->scene->soundManager != nullptr) {
            opaque->scene->soundManager->UnmountStream(*sound_handle);
        }
        // The bridge's runtime cameras and render targets are resolved through the SceneObject,
        // which owns the bridge, so clean them up before DestroySceneObject below releases that
        // owning reference. The local strong reference keeps the name lists readable through the
        // loop regardless of destruction order.
        if (const auto* destroyed_object = opaque->scene->FindSceneObject(layer_id)) {
            if (const auto effect_layer = destroyed_object->ImageEffectLayer()) {
                if (auto* updater = GetShaderUpdater(opaque)) {
                    updater->RemoveDrawData(effect_layer->FinalCompositeDraw());
                }
                for (const auto& render_target : effect_layer->RuntimeRenderTargetNames()) {
                    retired_render_targets.insert(render_target);
                }
                for (const auto& camera_name : effect_layer->RuntimeCameraNames()) {
                    for (auto& [linked_name, linked_cameras] : opaque->scene->linkedCameras) {
                        linked_cameras.erase(
                            std::remove(linked_cameras.begin(), linked_cameras.end(), camera_name),
                            linked_cameras.end());
                    }
                    opaque->scene->cameras.erase(camera_name);
                }
            }
        }
        // The layer's mounted lights and particle subsystems are recorded on the SceneObject, so
        // remove them from the Scene-level pools before the identity is destroyed below.
        if (const auto& owned_lights = opaque->scene->GetLayerRuntimeLights(layer_id);
            ! owned_lights.empty()) {
            auto& lights = opaque->scene->lights;
            lights.erase(std::remove_if(lights.begin(),
                                        lights.end(),
                                        [&](const std::unique_ptr<SceneLight>& light) {
                                            return light != nullptr &&
                                                   std::find(owned_lights.begin(),
                                                             owned_lights.end(),
                                                             light.get()) != owned_lights.end();
                                        }),
                         lights.end());
        }
        if (const auto& owned_subsystems =
                opaque->scene->GetLayerRuntimeParticleSubsystems(layer_id);
            ! owned_subsystems.empty()) {
            auto& subsystems = opaque->scene->paritileSys->subsystems;
            subsystems.erase(
                std::remove_if(subsystems.begin(),
                               subsystems.end(),
                               [&](const std::unique_ptr<ParticleSubSystem>& subsystem) {
                                   return subsystem != nullptr &&
                                          std::find(owned_subsystems.begin(),
                                                    owned_subsystems.end(),
                                                    subsystem.get()) != owned_subsystems.end();
                               }),
                subsystems.end());
        }
        // Base hierarchy cleanup clears surviving children's parent/attachment ids without
        // running live setup on this dying owner, then notifies its own still-live parent.
        // That notification can reselect shared render targets, so it precedes final retention.
        opaque->scene->DestroySceneObject(layer_id);
        // The layer-node slot and text runtime state live on the SceneObject, so
        // DestroySceneObject above already dropped them together with the rest of the identity; a
        // later dynamic layer that reuses this authored id starts from a fresh object. First-class
        // text primitives own their atlas pages directly, so dropping the text record needs no
        // separate image unregistration.
        opaque->scene->scriptRegistrations.erase(
            std::remove_if(opaque->scene->scriptRegistrations.begin(),
                           opaque->scene->scriptRegistrations.end(),
                           [layer_id](const WPSceneScriptRegistration& registration) {
                               return registration.object_id == layer_id;
                           }),
            opaque->scene->scriptRegistrations.end());
        opaque->scene->propertyAnimationRegistrations.erase(
            std::remove_if(opaque->scene->propertyAnimationRegistrations.begin(),
                           opaque->scene->propertyAnimationRegistrations.end(),
                           [layer_id](const WPSceneScriptRegistration& registration) {
                               return registration.object_id == layer_id;
                           }),
            opaque->scene->propertyAnimationRegistrations.end());
        opaque->scene->bindingRegistrations.erase(
            std::remove_if(opaque->scene->bindingRegistrations.begin(),
                           opaque->scene->bindingRegistrations.end(),
                           [layer_id](const WPSceneScriptRegistration& registration) {
                               return registration.object_id == layer_id;
                           }),
            opaque->scene->bindingRegistrations.end());
        opaque->property_bindings.erase(
            std::remove_if(opaque->property_bindings.begin(),
                           opaque->property_bindings.end(),
                           [layer_id](const WPSceneScriptRegistration& registration) {
                               return registration.object_id == layer_id;
                           }),
            opaque->property_bindings.end());
        opaque->scene->layerOrder.erase(std::remove(opaque->scene->layerOrder.begin(),
                                                    opaque->scene->layerOrder.end(),
                                                    layer_id),
                                        opaque->scene->layerOrder.end());
        for (auto it = opaque->scene->layerNameToId.begin();
             it != opaque->scene->layerNameToId.end();) {
            if (it->second == layer_id) {
                it = opaque->scene->layerNameToId.erase(it);
            } else {
                ++it;
            }
        }
        opaque->scene->MarkRenderGraphTopologyDirty();
        LOG_INFO("SceneLayerDestroy: layer=%d retired-nodes=%zu removed-scripts=%zu",
                 layer_id, destroyed_nodes.size(), removed_instance_ids.size());
    }

    const auto retained_resources = CollectRetainedResidencyResources(*opaque->scene, {});
    for (const auto& [layer_id, resources] : retired_resources) {
        QueueLayerResourceRelease(*opaque->scene, layer_id, resources, retained_resources, "destroy");
    }
    for (const auto& render_target : retired_render_targets) {
        if (!retained_resources.render_targets.contains(render_target)) {
            opaque->scene->renderTargets.erase(render_target);
        }
    }

    ResortLayerTree(opaque->scene->sceneGraph.get(), opaque);
}

void TraverseSceneNodes(SceneNode* node, const std::function<void(SceneNode*)>& visitor) {
    if (node == nullptr) return;
    visitor(node);
    for (const auto& child : node->GetChildren()) {
        TraverseSceneNodes(child.get(), visitor);
    }
}

void UpdateSceneLightingUniforms(WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->scene == nullptr || opaque->scene->sceneGraph == nullptr)
        return;

    const auto ambient  = opaque->scene->ambientColor;
    const auto skylight = opaque->scene->skylightColor;
    const auto apply_to_node = [&](SceneNode* node) {
        if (node == nullptr || node->Mesh() == nullptr || node->Mesh()->Material() == nullptr)
            return;
        auto& const_values                   = node->Mesh()->Material()->customShader.constValues;
        const_values["g_LightAmbientColor"]  = ambient;
        const_values["g_LightSkylightColor"] = skylight;
    };
    TraverseSceneNodes(opaque->scene->sceneGraph.get(), apply_to_node);
    // Detached effect-source nodes are bridge-owned and no longer live in the scene tree, but
    // they carry the layer's actual image material and must keep receiving ambient updates. The
    // per-layer runtime-node lists cover them; re-writing tree-owned nodes is an idempotent
    // assignment.
    for (const auto& [layer_id, object] : opaque->scene->sceneObjects) {
        (void)layer_id;
        if (object == nullptr) continue;
        for (auto* node : object->RuntimeNodes()) apply_to_node(node);
    }
}

void ApplySceneCameraParallax(WPSceneScriptHost::Opaque* opaque) {
    auto* updater = GetShaderUpdater(opaque);
    if (opaque == nullptr || opaque->scene == nullptr || updater == nullptr) return;

    updater->SetCameraParallax(WPCameraParallax {
        .enable         = opaque->scene->cameraParallax,
        .amount         = opaque->scene->cameraParallaxAmount,
        .delay          = opaque->scene->cameraParallaxDelay,
        .mouseinfluence = opaque->scene->cameraParallaxMouseInfluence,
    });
}

const Scene::ImageLayerRuntimeState* FindImageLayerById(const WPSceneScriptHost::Opaque* opaque,
                                                        int32_t                          layer_id) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    const auto* object = opaque->scene->FindSceneObject(layer_id);
    return object == nullptr ? nullptr : object->ImageRuntimeState();
}

Scene::ImageLayerRuntimeState* FindImageLayerById(WPSceneScriptHost::Opaque* opaque,
                                                  int32_t                    layer_id) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    auto* object = opaque->scene->FindSceneObject(layer_id);
    return object == nullptr ? nullptr : object->ImageRuntimeState();
}

const WPPuppetLayer::AnimationLayer*
FindAnimationLayerState(const WPSceneScriptHost::Opaque* opaque, SceneNode* node, usize index) {
    node = ResolvePuppetLayerNode(opaque, node);
    if (node == nullptr) return nullptr;
    const auto* data = GetNodeData(opaque, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return nullptr;
    return data->puppet_layer.AnimationLayerState(index);
}

WPPuppetLayer::AnimationLayer* FindAnimationLayerState(WPSceneScriptHost::Opaque* opaque,
                                                       SceneNode* node, usize index) {
    node = ResolvePuppetLayerNode(opaque, node);
    if (node == nullptr) return nullptr;
    auto* data = GetNodeData(opaque, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return nullptr;
    return data->puppet_layer.AnimationLayerState(index);
}

const WPPuppet::Animation* FindAnimationDefinition(const WPSceneScriptHost::Opaque* opaque,
                                                   SceneNode* node, usize index) {
    node = ResolvePuppetLayerNode(opaque, node);
    if (node == nullptr) return nullptr;
    const auto* data = GetNodeData(opaque, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return nullptr;
    return data->puppet_layer.AnimationDefinition(index);
}

WPShaderValueData* GetMutableNodeData(const WPSceneScriptHost::Opaque* opaque, SceneNode* node) {
    return GetNodeData(const_cast<WPSceneScriptHost::Opaque*>(opaque), node);
}

const WPPuppet* AdvanceNodePuppetForScriptQuery(const WPSceneScriptHost::Opaque* opaque,
                                                SceneNode*                       node) {
    auto* data = GetMutableNodeData(opaque, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return nullptr;

    const auto next_serial = [&]() -> uint64_t {
        auto* updater = GetShaderUpdater(opaque);
        return updater != nullptr ? updater->NextPuppetFrameSerial() : 1u;
    }();
    const double frame_time =
        opaque != nullptr && opaque->scene != nullptr ? opaque->scene->frameTime : 0.0;
    const Eigen::Affine3f world_from_model(ResolveLayerModelTransform(opaque, node).cast<float>());
    data->puppet_layer.AdvanceIfNeeded(frame_time, next_serial, world_from_model);
    return data->puppet_layer.Puppet();
}

struct AttachmentReference {
    uint32_t                    index { 0xFFFFFFFFu };
    const WPPuppet::Attachment* attachment { nullptr };
};

std::optional<AttachmentReference>
ResolveAttachmentReference(JSContext* context, JSValueConst value, const WPPuppet& puppet) {
    if (JS_IsNumber(value)) {
        int32_t attachment_index = -1;
        if (JS_ToInt32(context, &attachment_index, value) == 0 && attachment_index >= 0 &&
            static_cast<size_t>(attachment_index) < puppet.attachments.size()) {
            return AttachmentReference {
                .index      = static_cast<uint32_t>(attachment_index),
                .attachment = &puppet.attachments[static_cast<size_t>(attachment_index)],
            };
        }
    }

    std::string name;
    if (! ReadJSString(context, value, &name)) return std::nullopt;
    for (uint32_t index = 0; index < puppet.attachments.size(); index++) {
        if (puppet.attachments[index].name == name) {
            return AttachmentReference {
                .index      = index,
                .attachment = &puppet.attachments[index],
            };
        }
    }
    return std::nullopt;
}

std::optional<uint32_t> ResolveBoneReference(JSContext* context, JSValueConst value,
                                             const WPPuppet& puppet) {
    if (JS_IsNumber(value)) {
        int32_t bone_index = -1;
        if (JS_ToInt32(context, &bone_index, value) == 0 && bone_index >= 0 &&
            static_cast<size_t>(bone_index) < puppet.bones.size()) {
            return static_cast<uint32_t>(bone_index);
        }
    }

    std::string name;
    if (! ReadJSString(context, value, &name)) return std::nullopt;
    const auto bone_index = puppet.FindBoneIndex(name);
    return bone_index == 0xFFFFFFFFu ? std::nullopt : std::optional<uint32_t>(bone_index);
}

std::array<double, 3> AffineTranslation(const Eigen::Affine3f& affine) {
    const auto translation = affine.translation();
    return {
        static_cast<double>(translation.x()),
        static_cast<double>(translation.y()),
        static_cast<double>(translation.z()),
    };
}

std::array<double, 3> AffineEulerAngles(const Eigen::Affine3f& affine) {
    Eigen::Matrix3f linear = affine.linear();
    for (int axis = 0; axis < 3; axis++) {
        const float length = linear.col(axis).norm();
        if (length > 1e-6f) {
            linear.col(axis) /= length;
        } else {
            linear.col(axis).setZero();
            linear(axis, axis) = 1.0f;
        }
    }

    const auto zyx = linear.eulerAngles(2, 1, 0);
    return {
        static_cast<double>(zyx[2]),
        static_cast<double>(zyx[1]),
        static_cast<double>(zyx[0]),
    };
}

Eigen::Affine3f ComposeAffine(const Eigen::Vector3f& translation, const Eigen::Vector3f& rotation,
                              const Eigen::Vector3f& scale) {
    Eigen::Affine3f affine = Eigen::Affine3f::Identity();
    affine.prescale(scale);
    affine.prerotate(Eigen::AngleAxisf(rotation.x(), Eigen::Vector3f::UnitX()));
    affine.prerotate(Eigen::AngleAxisf(rotation.y(), Eigen::Vector3f::UnitY()));
    affine.prerotate(Eigen::AngleAxisf(rotation.z(), Eigen::Vector3f::UnitZ()));
    affine.pretranslate(translation);
    return affine;
}

std::array<double, 3> LocalBoneEulerAngles(const Eigen::Affine3f& affine) {
    // Local bone queries expose radians from the retained basis itself. Select the Z
    // angle first, then recover Y and X from that orientation; normalizing columns or
    // selecting another equivalent Euler branch changes the observable script values.
    // In particular, a negative Z rotation must remain negative on ordinary readback.
    const Eigen::Matrix3f linear = affine.linear();
    const float z = std::atan2(linear(1, 0), linear(0, 0));
    const float y = std::atan2(-linear(2, 0),
                              std::sqrt(linear(2, 1) * linear(2, 1) +
                                        linear(2, 2) * linear(2, 2)));
    const float sine = std::sin(z);
    const float cosine = std::cos(z);
    const float x = std::atan2(sine * linear(0, 2) - cosine * linear(1, 2),
                              cosine * linear(1, 1) - sine * linear(0, 1));
    return { static_cast<double>(x), static_cast<double>(y), static_cast<double>(z) };
}

void DecomposeAffine(const Eigen::Affine3f& affine, Eigen::Vector3f& translation,
                     Eigen::Vector3f& rotation, Eigen::Vector3f& scale) {
    Eigen::Matrix3f linear = affine.linear();
    scale = Eigen::Vector3f(linear.col(0).norm(), linear.col(1).norm(), linear.col(2).norm());
    for (int axis = 0; axis < 3; axis++) {
        if (scale[axis] > 1e-6f) {
            linear.col(axis) /= scale[axis];
        } else {
            linear.col(axis).setZero();
            linear(axis, axis) = 1.0f;
            scale[axis]        = 1.0f;
        }
    }

    const auto zyx = linear.eulerAngles(2, 1, 0);
    translation    = affine.translation();
    rotation       = Eigen::Vector3f(zyx[2], zyx[1], zyx[0]);
}



std::optional<Eigen::Matrix4d> ReadMatrix4FromJS(JSContext* context, JSValueConst value) {
    if (JS_IsException(value) || JS_IsUndefined(value) || JS_IsNull(value)) return std::nullopt;

    JSValue components = JS_GetPropertyStr(context, value, "m");
    if (JS_IsException(components) || JS_IsUndefined(components) || JS_IsNull(components)) {
        JS_FreeValue(context, components);
        return std::nullopt;
    }
    Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
    for (uint32_t index = 0; index < 16; index++) {
        JSValue    item   = JS_GetPropertyUint32(context, components, index);
        double     number = 0.0;
        const bool ok     = ! JS_IsException(item) && ReadJSNumber(context, item, &number);
        JS_FreeValue(context, item);
        if (! ok) {
            JS_FreeValue(context, components);
            return std::nullopt;
        }
        matrix(static_cast<int>(index % 4), static_cast<int>(index / 4)) = number;
    }
    JS_FreeValue(context, components);
    return matrix;
}

std::optional<Eigen::Affine3f> GetBoneModelTransform(const WPSceneScriptHost::Opaque* opaque,
                                                     SceneNode* node, uint32_t bone_index) {
    const auto* puppet = AdvanceNodePuppetForScriptQuery(opaque, node);
    if (puppet == nullptr || bone_index >= puppet->bones.size()) return std::nullopt;
    return puppet->BoneModelTransform(bone_index);
}

std::optional<Eigen::Affine3f> GetBoneLocalTransform(const WPSceneScriptHost::Opaque* opaque,
                                                     SceneNode* node, uint32_t bone_index) {
    const auto* puppet = AdvanceNodePuppetForScriptQuery(opaque, node);
    if (puppet == nullptr || bone_index >= puppet->bones.size()) return std::nullopt;
    return puppet->BoneLocalTransform(bone_index);
}

bool SetBoneLocalTransform(const WPSceneScriptHost::Opaque* opaque, SceneNode* node,
                           uint32_t bone_index, const Eigen::Affine3f& transform) {
    auto* data = GetMutableNodeData(opaque, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return false;
    return data->puppet_layer.SetLocalBoneTransform(bone_index, transform);
}

std::optional<Eigen::Matrix4d> GetAttachmentWorldTransform(const WPSceneScriptHost::Opaque* opaque,
                                                           SceneNode*                       node,
                                                           const WPPuppet::Attachment& attachment) {
    const auto bone_model = GetBoneModelTransform(opaque, node, attachment.bone_index);
    if (! bone_model.has_value()) return std::nullopt;

    return RemoveImageAlignmentOffsetFromModel(
               ResolveLayerModelTransform(opaque, node), node->AlignmentOffset()) *
        ((*bone_model) * attachment.bind_transform).matrix().cast<double>();
}

template<typename Visitor>
void ForEachBaseLayerMaterial(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                              Visitor&& visitor) {
    if (opaque == nullptr || opaque->scene == nullptr) return;

    for (auto* node : opaque->scene->GetLayerRuntimeNodes(layer_id)) {
        if (node == nullptr || node->Mesh() == nullptr || node->Mesh()->Material() == nullptr)
            continue;
        visitor(*node->Mesh()->Material(), node);
    }
}

template<typename Visitor>
void ForEachEffectLayerMaterial(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                                Visitor&& visitor) {
    if (opaque == nullptr || opaque->scene == nullptr) return;

    auto* effect_layer = opaque->scene->FindImageEffectLayer(layer_id);
    if (effect_layer == nullptr) return;

    for (size_t effect_index = 0; effect_index < effect_layer->EffectCount(); effect_index++) {
        auto& effect = effect_layer->GetEffect(effect_index);
        for (auto& effect_node : effect->nodes) {
            auto* node = effect_node.sceneNode.get();
            if (node == nullptr || node->Mesh() == nullptr ||
                node->Mesh()->Material() == nullptr)
                continue;
            visitor(*node->Mesh()->Material(), node, effect_node.output);
        }
    }
}

const ShaderValue* FindMaterialUniformValue(const SceneMaterial& material,
                                            std::string_view     uniform_name);
std::optional<WPDynamicValue> DynamicValueFromShaderValue(const ShaderValue& value,
                                                          WPDynamicValue::Type hint);

struct MaterialPropertyTarget {
    SceneImageEffect* effect { nullptr };
    SceneNode*        node { nullptr };
    SceneMaterial*    material { nullptr };
    int32_t           layer_id { 0 };
    int32_t           effect_index { -1 };
    int32_t           material_index { 0 };
};

std::optional<MaterialPropertyTarget>
FindEffectMaterialTarget(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                         uint32_t effect_index, uint32_t material_index) {
    if (opaque == nullptr || opaque->scene == nullptr) return std::nullopt;

    auto* effect = opaque->scene->FindImageEffect(layer_id, effect_index);
    if (effect == nullptr) return std::nullopt;

    uint32_t current_material_index = 0;
    for (auto& effect_node : effect->nodes) {
        auto* node = effect_node.sceneNode.get();
        if (node == nullptr || node->Mesh() == nullptr || node->Mesh()->Material() == nullptr)
            continue;

        // Internal material handles use the dense shader-node order. The public effect method
        // resolves authored record positions and resource names before constructing a handle,
        // so command holes never renumber existing callback targets or uniform registrations.
        if (current_material_index == material_index) {
            return MaterialPropertyTarget {
                .effect   = effect,
                .node     = node,
                .material = node->Mesh()->Material(),
                .layer_id = layer_id,
                .effect_index = static_cast<int32_t>(effect_index),
                .material_index = static_cast<int32_t>(material_index),
            };
        }
        current_material_index++;
    }

    return std::nullopt;
}

std::optional<MaterialPropertyTarget>
FindScriptMaterialTarget(WPSceneScriptHost::Opaque* opaque, uint32_t instance_id) {
    const auto* instance = FindInstance(opaque, instance_id);
    if (instance == nullptr ||
        instance->registration.target_kind != WPSceneScriptTargetKind::MaterialUniform) {
        return std::nullopt;
    }

    // A property script retains its material resource, while thisLayer identifies the authored
    // layer. Resolve that exact resource through the current owner on each access; a shader name
    // or a node position cannot distinguish multiple materials on the same layer. Script callbacks
    // carry only the instance id, so removing an instance cannot retarget an old object to a newly
    // created owner that happens to reuse the layer id.
    const auto& registration = instance->registration;
    std::optional<MaterialPropertyTarget> target;
    ForEachBaseLayerMaterial(opaque, registration.object_id,
                             [&](SceneMaterial& material, SceneNode* node) {
        if (&material == registration.material) {
            target = MaterialPropertyTarget {
                .node = node,
                .material = &material,
                .layer_id = registration.object_id,
                .material_index = static_cast<int32_t>(registration.target_index),
            };
        }
    });
    if (target.has_value()) return target;

    auto* effects = opaque->scene->FindImageEffectLayer(registration.object_id);
    if (effects == nullptr) return std::nullopt;
    for (size_t effect_index = 0; effect_index < effects->EffectCount(); ++effect_index) {
        auto* effect = effects->GetEffect(effect_index).get();
        int32_t material_index = 0;
        for (const auto& effect_node : effect->nodes) {
            auto* node = effect_node.sceneNode.get();
            if (node == nullptr || node->Mesh() == nullptr || node->Mesh()->Material() == nullptr)
                continue;
            if (node->Mesh()->Material() == registration.material) {
                return MaterialPropertyTarget {
                    .effect = effect,
                    .node = node,
                    .material = registration.material,
                    .layer_id = registration.object_id,
                    .effect_index = static_cast<int32_t>(effect_index),
                    .material_index = material_index,
                };
            }
            ++material_index;
        }
    }
    return std::nullopt;
}

const ShaderValue* FindRuntimeMaterialUniformValue(const SceneMaterial& material,
                                                   std::string_view     property_name,
                                                   std::string* out_uniform_name = nullptr) {
    // The compiled material declaration owns the script property name. Backing shader symbols,
    // their suffixes and unrelated buffer defaults do not publish additional controls. Share
    // this exact lookup across has/get/set so a miss cannot acquire another uniform's storage.
    // An explicitly authored symbol-looking name still selects its own alias, even when it
    // happens to match the backing symbol of a different control in the same material.
    const auto alias = material.uniformAliases.find(std::string(property_name));
    if (alias == material.uniformAliases.end()) return nullptr;

    if (out_uniform_name != nullptr) *out_uniform_name = alias->second;
    return FindMaterialUniformValue(material, alias->second);
}

bool MaterialScalarUsesDegrees(const SceneMaterial& material, const std::string& uniform_name,
                               const ShaderValue& value) {
    const auto units = material.uniformScalarDegrees.find(uniform_name);
    return value.size() == 1 && units != material.uniformScalarDegrees.end() && units->second;
}

constexpr std::string_view kEffectMaterialRasterProperties[] {
    "blending", "cullmode", "alphawriting", "depthtest", "depthwrite",
};

constexpr std::pair<std::string_view, BlendMode> kMaterialBlendingModes[] {
    { "normal", BlendMode::Normal },
    { "translucent", BlendMode::Translucent },
    { "additive", BlendMode::Additive },
    { "alphatocoverage", BlendMode::AlphaToCoverage },
};

constexpr std::pair<std::string_view, SceneCullMode> kMaterialCullModes[] {
    { "normal", SceneCullMode::Back },
    { "nocull", SceneCullMode::None },
};

constexpr std::pair<std::string_view, SceneAlphaWriting> kMaterialAlphaWritingModes[] {
    { "default", SceneAlphaWriting::Default },
    { "disabled", SceneAlphaWriting::Disabled },
    { "enabled", SceneAlphaWriting::Enabled },
};

constexpr std::pair<std::string_view, bool> kMaterialDepthModes[] {
    { "disabled", false },
    { "enabled", true },
};

template <typename Mode, size_t Count>
std::string_view MaterialEnumName(
    Mode mode, const std::pair<std::string_view, Mode> (&modes)[Count]) {
    for (const auto& [name, value] : modes) {
        if (value == mode) return name;
    }
    return modes[0].first;
}

std::string_view MaterialBlendingName(BlendMode mode) {
    return MaterialEnumName(mode, kMaterialBlendingModes);
}

std::string_view MaterialCullModeName(SceneCullMode mode) {
    return MaterialEnumName(mode, kMaterialCullModes);
}

std::string_view MaterialAlphaWritingName(SceneAlphaWriting mode) {
    return MaterialEnumName(mode, kMaterialAlphaWritingModes);
}

template <typename Mode, size_t Count>
JSValue ApplyMaterialRasterEnum(JSContext* context, JSValueConst value,
                                std::shared_ptr<SceneMaterial> material, Scene& scene,
                                int32_t layer_id, int32_t effect_index, int32_t material_index,
                                const std::pair<std::string_view, Mode> (&modes)[Count],
                                Mode SceneMaterial::* member, const char* trace_event) {
    if (JS_IsNull(value) || JS_IsUndefined(value)) return JS_TRUE;

    // ToString may run user hooks that mutate or destroy the owner. Retain the selected
    // material before conversion, and write that same instance only after conversion succeeds.
    // Calling ToString explicitly also preserves a throwing Error object's original exception;
    // the C-string helper's special handling of exception objects must not consume that error.
    JSValue string_value = JS_ToString(context, value);
    if (JS_IsException(string_value)) return JS_EXCEPTION;
    const char* text = JS_ToCString(context, string_value);
    JS_FreeValue(context, string_value);
    if (text == nullptr) return JS_EXCEPTION;

    // These enum names are ASCII and case-sensitive. Their transport is NUL-terminated, so
    // suffixes after an embedded NUL do not participate in matching. Every other spelling
    // selects the first entry, including non-ASCII strings; nullish writes above are distinct.
    const std::string_view spelling(text);
    Mode next = modes[0].second;
    for (const auto& [name, mode] : modes) {
        if (name == spelling) {
            next = mode;
            break;
        }
    }
    JS_FreeCString(context, text);

    const auto previous = material.get()->*member;
    if (previous != next) {
        material.get()->*member = next;
        // Raster enums select immutable Vulkan pipeline state. Rebuild invocation descriptions
        // so each consumer compares its captured effective state before reusing a pipeline.
        // Owner-final overrides stay separate; these writes change neither shader compile-time
        // combos nor target attachment ownership.
        // Raise the scheduling and topology flags together; the topology flag alone does not
        // schedule a refresh when the scene has no other pending resource changes.
        scene.MarkRenderGraphTopologyDirty();
    }
    if (wallpaper::diagnostics::Options().trace_material_state) {
        LOG_INFO("%s: layer=%d effect-index=%d material-index=%d "
                 "material='%s' previous='%s' value='%s' changed=%s topology-dirty=%s",
                 trace_event, layer_id, effect_index, material_index, material->name.c_str(),
                 MaterialEnumName(previous, modes).data(), MaterialEnumName(next, modes).data(),
                 previous != next ? "true" : "false",
                 scene.renderGraphTopologyDirty ? "true" : "false");
    }
    return JS_TRUE;
}

WPDynamicValue::Type RuntimeDynamicTypeForShaderValue(const ShaderValue& value) {
    // Runtime material setters do not have the parser's registration metadata, so infer the JS
    // conversion shape from the live uniform width. That keeps scalar godrays controls as numbers
    // and still supports Vec2/Vec3/Vec4 material uniforms for other effect scripts.
    switch (value.size()) {
        case 2:
            return WPDynamicValue::Type::Float2;
        case 3:
            return WPDynamicValue::Type::Float3;
        case 4:
            return WPDynamicValue::Type::Float4;
        case 1:
            return WPDynamicValue::Type::Float;
        default:
            return WPDynamicValue::Type::FloatVector;
    }
}

JSValue ShaderUniformValueToJS(JSContext* context, const ShaderValue& uniform) {
    const auto value =
        DynamicValueFromShaderValue(uniform, RuntimeDynamicTypeForShaderValue(uniform));
    if (! value.has_value()) return JS_UNDEFINED;

    const auto script_value = value->toScriptValue();
    return script_value.has_value() ? ScriptValueToJS(context, *script_value) : JS_UNDEFINED;
}

WPDynamicValue EvaluateRegistrationSetting(const WPSceneScriptRegistration& registration,
                                           const UserPropertyMap*           user_properties,
                                           const WPScriptEvaluationContext& base_context) {
    if (registration.property_name == "visible" && registration.setting.hasUserBinding() &&
        registration.setting.property.has_value()) {
        VisibleBinding binding;
        binding.value = true;
        registration.setting.value.tryGet(&binding.value);
        binding.user = *registration.setting.property;

        return WPDynamicValue(EvaluateVisibleBinding(binding, user_properties));
    }

    return registration.setting.evaluate(user_properties, nullptr, base_context);
}

const ShaderValue* FindMaterialUniformValue(const SceneMaterial& material,
                                            std::string_view     uniform_name) {
    return material.FindUniformValue(uniform_name);
}

bool MaterialHasUniform(const SceneMaterial& material, std::string_view uniform_name) {
    return FindMaterialUniformValue(material, uniform_name) != nullptr;
}

std::optional<float> ReadMaterialFloatUniform(const SceneMaterial& material,
                                              std::string_view     uniform_name) {
    const auto* value = FindMaterialUniformValue(material, uniform_name);
    if (value == nullptr || value->size() < 1) return std::nullopt;
    return (*value)[0];
}

std::optional<std::array<float, 3>> ReadMaterialFloat3Uniform(const SceneMaterial& material,
                                                              std::string_view     uniform_name) {
    const auto* value = FindMaterialUniformValue(material, uniform_name);
    if (value == nullptr || value->size() < 3) return std::nullopt;
    return std::array<float, 3> { (*value)[0], (*value)[1], (*value)[2] };
}

std::optional<std::array<float, 4>> ReadMaterialFloat4Uniform(const SceneMaterial& material,
                                                              std::string_view     uniform_name) {
    const auto* value = FindMaterialUniformValue(material, uniform_name);
    if (value == nullptr || value->size() < 4) return std::nullopt;
    return std::array<float, 4> { (*value)[0], (*value)[1], (*value)[2], (*value)[3] };
}

void WriteMaterialFloatUniform(SceneMaterial& material, std::string_view uniform_name,
                               float value) {
    material.customShader.constValues[std::string(uniform_name)] = ShaderValue(value);
}

void WriteMaterialFloat3Uniform(SceneMaterial& material, std::string_view uniform_name,
                                const std::array<float, 3>& value) {
    material.customShader.constValues[std::string(uniform_name)] = ShaderValue(value);
}

void WriteMaterialFloat4Uniform(SceneMaterial& material, std::string_view uniform_name,
                                const std::array<float, 4>& value) {
    material.customShader.constValues[std::string(uniform_name)] = ShaderValue(value);
}

std::optional<std::array<float, 3>> ReadMaterialLayerColor(const SceneMaterial& material) {
    if (const auto color = ReadMaterialFloat3Uniform(material, "g_Color"); color.has_value()) {
        return color;
    }
    if (const auto color4 = ReadMaterialFloat4Uniform(material, "g_Color4"); color4.has_value()) {
        return std::array<float, 3> { (*color4)[0], (*color4)[1], (*color4)[2] };
    }
    return std::nullopt;
}

bool ApplyMaterialLayerColor(SceneMaterial& material, const std::array<float, 3>& color) {
    if (! MaterialHasUniform(material, "g_Color") && ! MaterialHasUniform(material, "g_Color4")) {
        return false;
    }

    // Image and effect materials are inconsistent about whether RGB tint is exposed as g_Color or
    // packed into g_Color4. Update both when present so a live object color edit reaches the same
    // shader inputs that a cold parse initialized from the resolved user property.
    if (MaterialHasUniform(material, "g_Color")) {
        WriteMaterialFloat3Uniform(material, "g_Color", color);
    }
    if (MaterialHasUniform(material, "g_Color4")) {
        auto color4 = ReadMaterialFloat4Uniform(material, "g_Color4")
                          .value_or(std::array<float, 4> { color[0], color[1], color[2], 1.0f });
        color4[0]   = color[0];
        color4[1]   = color[1];
        color4[2]   = color[2];
        WriteMaterialFloat4Uniform(material, "g_Color4", color4);
    }
    return true;
}

std::optional<WPDynamicValue> DynamicValueFromShaderValue(const ShaderValue& value,
                                                          WPDynamicValue::Type hint) {
    return WPDynamicValue::FromUserPropertyValue(UserPropertyValue(value), hint);
}

std::optional<WPDynamicValue>
ReadMaterialUniformPropertyValue(const WPSceneScriptRegistration& registration) {
    const auto* material = registration.material;
    if (material == nullptr) return std::nullopt;

    const auto* uniform = FindMaterialUniformValue(*material, registration.property_name);
    if (uniform == nullptr) return std::nullopt;

    return DynamicValueFromShaderValue(*uniform, registration.value_type);
}

bool ApplyMaterialUniformPropertyValue(WPSceneScriptHost::Opaque*       opaque,
                                       const WPSceneScriptRegistration& registration,
                                       const WPDynamicValue&            value) {
    auto* material = registration.material;
    if (material == nullptr) return false;

    const auto shader_value = value.toShaderValue();
    if (! shader_value.has_value()) {
        LOG_ERROR("SceneMaterialUniformApply: layer=%d uniform='%s' invalid value %s",
                  registration.object_id,
                  registration.property_name.c_str(),
                  value.describe().c_str());
        return false;
    }

    // CustomShaderPass writes material uniforms from SceneMaterial::constValues every frame.
    // Updating this map is therefore enough for live user-property colors to reach the next draw
    // without rebuilding the render graph or reloading the scene package.
    material->customShader.constValues[registration.property_name] = *shader_value;
    (void)opaque;
    return true;
}

bool IsFinalEffectCompositeNode(const SceneMaterial& material, const SceneNode* node,
                                std::string_view output) {
    if (output == SpecTex_Default) return true;
    if (node != nullptr && node->Camera().empty()) return true;

    const auto* shader = material.customShader.shader.get();
    if (shader == nullptr || shader->name != "genericimage3") return false;

    return material.SamplesTexture(SpecTex_Default);
}

bool IsCameraLinkedFromScene(const Scene& scene, std::string_view camera_name) {
    return std::any_of(
        scene.linkedCameras.begin(), scene.linkedCameras.end(), [camera_name](const auto& entry) {
            const auto& linked = entry.second;
            return std::find(linked.begin(), linked.end(), camera_name) != linked.end();
        });
}

void RefreshAlignedLayerPivot(SceneNode* node, std::string_view alignment,
                              const std::array<float, 2>& new_size) {
    if (node == nullptr) return;

    // Runtime `thisLayer.size` updates must follow the same contract as cold parsing: the authored
    // origin remains the script-visible pivot, and only the mesh-local alignment offset changes to
    // reflect the new quad dimensions.
    node->SetAlignmentOffset(ResolveImageAlignmentOffset(alignment, new_size));
}

bool UpdateQuadMeshSize(SceneMesh* mesh, const std::array<float, 2>& size) {
    if (mesh == nullptr || mesh->VertexCount() == 0) return false;

    auto& vertex = mesh->GetVertexArray(0);
    if (vertex.VertexCount() != 4) return false;

    if (! vertex.SetVertex(WE_IN_POSITION, ImageCardPositions(size[0], size[1]))) return false;
    mesh->SetDirty();
    return true;
}



std::optional<std::array<double, 4>> ComputeQuadBounds2D(const Eigen::Matrix4d&      model,
                                                         const std::array<float, 2>& size,
                                                         const Eigen::Matrix4d*      clip) {
    if (! std::isfinite(size[0]) || ! std::isfinite(size[1]) || size[0] <= 0.0f ||
        size[1] <= 0.0f) {
        return std::nullopt;
    }

    const double half_width  = static_cast<double>(size[0]) * 0.5;
    const double half_height = static_cast<double>(size[1]) * 0.5;
    // Winding order matters below: near-plane clipping walks the polygon edges.
    const std::array<Eigen::Vector4d, 4> corners {
        Eigen::Vector4d(-half_width, -half_height, 0.0, 1.0),
        Eigen::Vector4d(half_width, -half_height, 0.0, 1.0),
        Eigen::Vector4d(half_width, half_height, 0.0, 1.0),
        Eigen::Vector4d(-half_width, half_height, 0.0, 1.0),
    };

    double min_x = std::numeric_limits<double>::max();
    double min_y = std::numeric_limits<double>::max();
    double max_x = std::numeric_limits<double>::lowest();
    double max_y = std::numeric_limits<double>::lowest();

    const auto accumulate = [&](double x, double y) {
        min_x = std::min(min_x, x);
        min_y = std::min(min_y, y);
        max_x = std::max(max_x, x);
        max_y = std::max(max_y, y);
    };

    if (clip != nullptr) {
        // Perspective scenes hit-test in clip space. A quad that crosses the eye plane must be
        // clipped against w = epsilon before the perspective divide: simply dropping behind-eye
        // corners leaves the surviving corner with a near-zero w whose division explodes the
        // bounds across half the screen, turning distant labels into giant phantom hit targets.
        constexpr double kMinW = 1e-4;
        std::array<Eigen::Vector4d, 8> clipped;
        size_t                         clipped_count = 0;
        for (size_t i = 0; i < corners.size(); i++) {
            const Eigen::Vector4d a = (*clip) * (model * corners[i]);
            const Eigen::Vector4d b = (*clip) * (model * corners[(i + 1) % corners.size()]);
            const bool            a_in = a.w() > kMinW;
            const bool            b_in = b.w() > kMinW;
            if (a_in) clipped[clipped_count++] = a;
            if (a_in != b_in) {
                const double t = (kMinW - a.w()) / (b.w() - a.w());
                clipped[clipped_count++] = a + (b - a) * t;
            }
        }
        for (size_t i = 0; i < clipped_count; i++) {
            accumulate(clipped[i].x() / clipped[i].w(), clipped[i].y() / clipped[i].w());
        }
    } else {
        for (const auto& corner : corners) {
            const Eigen::Vector4d world = model * corner;
            accumulate(world.x(), world.y());
        }
    }

    if (min_x > max_x || min_y > max_y) return std::nullopt;
    return std::array<double, 4> { min_x, min_y, max_x, max_y };
}

std::optional<std::array<double, 4>>
ComputeLayerQuadBounds2D(WPNodeTransformResolver& transforms, SceneNode* node,
                         const std::array<float, 2>& size, const Eigen::Matrix4d* clip) {
    if (node == nullptr) return std::nullopt;

    // Meshless script targets still represent regular centered Wallpaper Engine quads. The key
    // difference from a renderable mesh is that their visible geometry lives in text primitives or
    // effect composite nodes, so this fallback reconstructs only the cursor bounds and leaves the
    // render graph untouched.
    const Eigen::Matrix4d model = transforms.ResolveRawModelTransform(node);
    return ComputeQuadBounds2D(model, size, clip);
}

std::optional<std::array<double, 4>> ComputeNodeBounds2D(WPNodeTransformResolver& transforms,
                                                         SceneNode*                       node,
                                                         const Eigen::Matrix4d*           clip) {
    if (node == nullptr || node->Mesh() == nullptr || node->Mesh()->VertexCount() == 0)
        return std::nullopt;

    const auto& vertex_array = node->Mesh()->GetVertexArray(0);
    const auto  attributes   = vertex_array.GetAttrOffsetMap();
    const auto  position_it  = attributes.find(std::string(WE_IN_POSITION));
    if (position_it == attributes.end()) return std::nullopt;

    const usize position_offset = position_it->second.offset / sizeof(float);
    const usize stride          = vertex_array.OneSize();
    if (stride == 0 || position_offset + 2 >= stride) return std::nullopt;

    const float* data         = vertex_array.Data();
    const usize  vertex_count = vertex_array.VertexCount();
    // The renderer post-multiplies the mesh geometry transform into the model matrix before
    // projecting vertices; cursor bounds must follow the same contract or hit regions drift away
    // from the drawn quad for meshes with a non-identity geometry transform.
    const Eigen::Matrix4d model =
        transforms.ResolveRawModelTransform(node) *
        node->Mesh()->GeometryTransform().matrix().cast<double>();

    double min_x = std::numeric_limits<double>::max();
    double min_y = std::numeric_limits<double>::max();
    double max_x = std::numeric_limits<double>::lowest();
    double max_y = std::numeric_limits<double>::lowest();

    auto accumulate = [&](const Eigen::Vector4d& local) {
        Eigen::Vector4d world = model * local;
        if (clip != nullptr) {
            // Vertex soups have no edge information for proper near-plane clipping, so drop
            // near-eye vertices outright. The threshold matches the quad path's clip epsilon;
            // anything smaller lets the perspective divide blow the bounds up.
            const Eigen::Vector4d projected = (*clip) * world;
            if (! (projected.w() > 1e-4)) return;
            world = projected / projected.w();
        }
        min_x = std::min(min_x, world.x());
        min_y = std::min(min_y, world.y());
        max_x = std::max(max_x, world.x());
        max_y = std::max(max_y, world.y());
    };

    if (data == nullptr || vertex_count == 0) {
        auto* mesh = node->Mesh();
        if (mesh == nullptr || ! mesh->HasBounds()) return std::nullopt;
        const Eigen::Vector3f bmin = mesh->BoundsMin();
        const Eigen::Vector3f bmax = mesh->BoundsMax();
        for (int z = 0; z < 2; ++z) {
            for (int y = 0; y < 2; ++y) {
                for (int x = 0; x < 2; ++x) {
                    accumulate(Eigen::Vector4d(x ? bmax.x() : bmin.x(),
                                               y ? bmax.y() : bmin.y(),
                                               z ? bmax.z() : bmin.z(),
                                               1.0));
                }
            }
        }
    } else {
        for (usize index = 0; index < vertex_count; index++) {
            const float* vertex = data + index * stride + position_offset;
            accumulate(Eigen::Vector4d(vertex[0], vertex[1], vertex[2], 1.0));
        }
    }

    if (min_x > max_x || min_y > max_y) return std::nullopt;
    return std::array<double, 4> { min_x, min_y, max_x, max_y };
}

std::optional<std::array<double, 4>>
ComputeBoxBounds2D(const Eigen::Matrix4d& model, const Eigen::Vector3f& min,
                    const Eigen::Vector3f& max, const Eigen::Matrix4d& clip) {
    std::array<Eigen::Vector4d, 8> corners;
    for (size_t i = 0; i < corners.size(); ++i) {
        corners[i] = clip * model * Eigen::Vector4d(
            (i & 1) ? max.x() : min.x(), (i & 2) ? max.y() : min.y(),
            (i & 4) ? max.z() : min.z(), 1.0);
    }
    std::array<double, 4> bounds { std::numeric_limits<double>::max(),
                                   std::numeric_limits<double>::max(),
                                   std::numeric_limits<double>::lowest(),
                                   std::numeric_limits<double>::lowest() };
    const auto accumulate = [&](const Eigen::Vector4d& point) {
        const double x = point.x() / point.w();
        const double y = point.y() / point.w();
        bounds[0] = std::min(bounds[0], x);
        bounds[1] = std::min(bounds[1], y);
        bounds[2] = std::max(bounds[2], x);
        bounds[3] = std::max(bounds[3], y);
    };
    const auto depth_distances = [](const Eigen::Vector4d& p) {
        return std::array<double, 3> { p.w() - 1e-4, p.z(), p.w() - p.z() };
    };
    // Clip all twelve box edges against the eye and the actual reversed-depth clip slab
    // (0 <= z <= w) before dividing. Dropping behind-eye corners alone creates giant hit boxes;
    // ignoring near/far planes makes entirely clipped models clickable. The clipped box is a
    // conservative screen-space target, not a triangle intersection or a reflected hit surface.
    for (size_t i = 0; i < corners.size(); ++i) {
        for (const size_t bit : { 1u, 2u, 4u }) {
            if ((i & bit) != 0) continue;
            const auto& a = corners[i];
            const auto& b = corners[i | bit];
            const auto da = depth_distances(a);
            const auto db = depth_distances(b);
            double start = 0.0;
            double end = 1.0;
            for (size_t plane = 0; plane < da.size(); ++plane) {
                if (da[plane] < 0.0 && db[plane] < 0.0) {
                    end = -1.0;
                    break;
                }
                if (da[plane] < 0.0) {
                    start = std::max(start, da[plane] / (da[plane] - db[plane]));
                } else if (db[plane] < 0.0) {
                    end = std::min(end, da[plane] / (da[plane] - db[plane]));
                }
            }
            if (start <= end) {
                accumulate(a + (b - a) * start);
                accumulate(a + (b - a) * end);
            }
        }
    }
    if (bounds[0] > bounds[2] || bounds[1] > bounds[3]) return std::nullopt;
    return bounds;
}

std::optional<std::array<double, 4>>
ComputeModelBounds2D(WPNodeTransformResolver& transforms, const SceneObject& owner,
                      const Eigen::Matrix4d& clip) {
    if (const auto& data = owner.ModelData()) {
        if (data->Shapes().empty()) return std::nullopt;
        const auto& bounds = data->Bounds();
        return ComputeBoxBounds2D(transforms.ResolveRawModelTransform(owner.LayerNode()),
                                   bounds.min, bounds.max, clip);
    }
    std::optional<std::array<double, 4>> result;
    for (auto* chunk : owner.RuntimeNodes()) {
        const auto* mesh = chunk->Mesh();
        if (mesh == nullptr || ! mesh->HasBounds()) continue;
        const auto bounds = ComputeBoxBounds2D(
            transforms.ResolveRawModelTransform(chunk) *
                mesh->GeometryTransform().matrix().cast<double>(),
            mesh->BoundsMin(), mesh->BoundsMax(), clip);
        if (! bounds) continue;
        if (! result) {
            result = bounds;
        } else {
            (*result)[0] = std::min((*result)[0], (*bounds)[0]);
            (*result)[1] = std::min((*result)[1], (*bounds)[1]);
            (*result)[2] = std::max((*result)[2], (*bounds)[2]);
            (*result)[3] = std::max((*result)[3], (*bounds)[3]);
        }
    }
    return result;
}

std::optional<std::array<double, 4>>
ComputeCursorTargetBounds2D(const WPSceneScriptHost::Opaque* opaque,
                            WPNodeTransformResolver& transforms, int32_t layer_id,
                            const Eigen::Matrix4d* clip) {
    const auto* object = opaque->scene->FindSceneObject(layer_id);
    auto* node = object != nullptr ? object->LayerNode() : nullptr;
    if (node == nullptr) return std::nullopt;
    if (object->Kind() == SceneObjectKind::Model) {
        return ComputeModelBounds2D(transforms, *object, *clip);
    }

    if (auto mesh_bounds = ComputeNodeBounds2D(transforms, node, clip);
        mesh_bounds.has_value()) {
        return mesh_bounds;
    }

    if (const auto* image_layer = FindImageLayerById(opaque, layer_id); image_layer != nullptr) {
        // Effect-backed images can register scripts on a transform-only authored layer while the
        // visible pixels are rendered by source and publication phases. The image registry retains
        // the authored quad size, so combining it with the current model transform recreates
        // the event target without adding any dummy mesh that could be picked up by rendering.
        return ComputeLayerQuadBounds2D(transforms, node, image_layer->size, clip);
    }

    if (const auto* text_layer = FindTextLayerById(opaque, layer_id); text_layer != nullptr) {
        // First-class text no longer needs a SceneMesh to render, which means mesh-only cursor
        // bounds would drop Clock-style hover scripts. Use the live primitive's visible box when
        // it exists, otherwise use the authored text size.
        const std::array<float, 2> text_size = text_layer->primitive != nullptr
                                                   ? text_layer->primitive->VisibleDisplaySize()
                                                   : text_layer->object.size;
        return ComputeLayerQuadBounds2D(transforms, node, text_size, clip);
    }

    return std::nullopt;
}

bool HasCursorHandler(const ScriptInstance& instance) {
    return !JS_IsUndefined(instance.cursor_enter_fn) || !JS_IsUndefined(instance.cursor_leave_fn) ||
           !JS_IsUndefined(instance.cursor_move_fn) || !JS_IsUndefined(instance.cursor_down_fn) ||
           !JS_IsUndefined(instance.cursor_up_fn) || !JS_IsUndefined(instance.cursor_click_fn);
}

bool CursorHitsLayer(const WPSceneScriptHost::Opaque* opaque, WPNodeTransformResolver& transforms,
                     int32_t layer_id, const CursorPositionState& cursor) {
    // Models can select an auxiliary perspective destination in an orthographic scene. Always
    // project their root bounds with the draw calculation; other layer kinds retain their
    // established scene-perspective versus world-plane cursor coordinates.
    Eigen::Matrix4d        clip_matrix;
    const Eigen::Matrix4d* clip = nullptr;
    const auto* owner = opaque->scene->FindSceneObject(layer_id);
    const bool is_model = owner != nullptr && owner->Kind() == SceneObjectKind::Model;
    if (is_model) {
        clip_matrix = GetShaderUpdater(opaque)->ResolveModelViewProjectionForInput(owner->LayerNode());
        clip = &clip_matrix;
    } else if (cursor.perspective && opaque != nullptr && opaque->scene != nullptr &&
        opaque->scene->activeCamera != nullptr && opaque->scene->activeCamera->IsPerspective()) {
        clip_matrix = opaque->scene->activeCamera->GetViewProjectionMatrix();
        clip        = &clip_matrix;
    }

    const auto bounds = ComputeCursorTargetBounds2D(opaque, transforms, layer_id, clip);
    if (! bounds.has_value()) return false;
    const double cursor_x = clip != nullptr ? cursor.ndc_x : cursor.world_x;
    const double cursor_y = clip != nullptr ? cursor.ndc_y : cursor.world_y;
    const bool hit = cursor_x >= (*bounds)[0] && cursor_x <= (*bounds)[2] &&
                     cursor_y >= (*bounds)[1] && cursor_y <= (*bounds)[3];
    if (is_model && wallpaper::diagnostics::Options().trace_model_input) {
        LOG_INFO("SceneModelCursorBounds: layer=%d perspective=%s cursor=[%.6f %.6f] "
                 "bounds=[%.6f %.6f %.6f %.6f] hit=%s",
                 layer_id, owner->ModelPerspective() ? "true" : "false", cursor_x, cursor_y,
                 (*bounds)[0], (*bounds)[1], (*bounds)[2], (*bounds)[3], hit ? "true" : "false");
    }
    return hit;
}

JSValue MakeCursorEventObject(JSContext* context, const CursorPositionState& cursor,
                              bool left_down) {
    JSValue event  = JS_NewObject(context);
    // Cursor event positions must be real WE-style Vec instances rather than plain objects:
    // draggable scene scripts call event.worldPosition.add()/subtract() while computing offsets.
    JSValue world  = NumericVectorToJS(context, { cursor.world_x, cursor.world_y, cursor.world_z });
    JSValue screen = NumericVectorToJS(context, { cursor.screen_x, cursor.screen_y });

    JS_SetPropertyStr(context, event, "worldPosition", world);
    JS_SetPropertyStr(context, event, "screenPosition", screen);
    JS_SetPropertyStr(context, event, "leftDown", JS_NewBool(context, left_down));
    JS_SetPropertyStr(context, event, "button", JS_NewInt32(context, 0));
    return event;
}

bool CallScriptEvent(JSContext* context, const ScriptInstance& instance,
                     JSValueConst callback, JSValueConst arg, const char* stage) {
    if (JS_IsUndefined(callback)) return false;

    JSValue result = JS_Call(context, callback, JS_UNDEFINED, 1, &arg);
    if (JS_IsException(result)) {
        const auto message = TakeQuickJSException(context);
        LOG_ERROR("QuickJS %s failed (%s): %s", stage,
                  DescribeScriptInstance(GetOpaque(context), instance.instance_id).c_str(),
                  message.c_str());
        JS_FreeValue(context, result);
        return false;
    }
    JS_FreeValue(context, result);
    return true;
}

void UpdateMediaTexture(WPSceneScriptHost::Opaque* opaque, const std::string& property,
                        std::string_view key, int32_t width, int32_t height,
                        std::span<const uint8_t> rgba) {
    if (opaque == nullptr || opaque->scene == nullptr) return;

    // Removing an image clears the property value; materials then select their authored inputs.
    // Do not replace those inputs with a transparent pixel: a visible blend effect may write its
    // alpha over the whole layer.
    if (width <= 0 || height <= 0 || rgba.empty()) {
        opaque->scene->SetSystemTextureBinding(property, "");
        return;
    }

    auto* synthetic_parser = AsSyntheticImageParser(opaque->scene->imageParser.get());
    if (synthetic_parser == nullptr) return;

    const auto image = CreateSceneScriptRgbaImage(key, width, height, rgba);
    if (image == nullptr) return;

    const std::string texture_key(key);
    synthetic_parser->RegisterImage(texture_key, image);
    opaque->scene->textures[texture_key] = SceneTexture {
        .url       = texture_key,
        .sample    = image->header.sample,
        .format    = image->header.format,
        .isVideo   = false,
        .isSprite  = false,
        .width     = image->header.width,
        .height    = image->header.height,
        .mapWidth    = image->header.mapWidth,
        .mapHeight   = image->header.mapHeight,
        .mipmapCount = 1,
    };
    opaque->scene->dirtyImportedTextureKeys.insert(texture_key);
    opaque->scene->MarkImportedTextureResourcesDirty(texture_key);
    opaque->scene->SetSystemTextureBinding(property, texture_key);
}

void UpdateMediaThumbnailTexture(WPSceneScriptHost::Opaque*     opaque,
                                 const WPSceneScriptMediaState& media_state) {
    UpdateMediaTexture(opaque,
                       "$mediaThumbnail",
                       WP_SCENE_SCRIPT_MEDIA_THUMBNAIL_TEXTURE,
                       media_state.thumbnail_width,
                       media_state.thumbnail_height,
                       media_state.thumbnail_rgba);
    UpdateMediaTexture(opaque,
                       "$mediaPreviousThumbnail",
                       WP_SCENE_SCRIPT_MEDIA_PREVIOUS_THUMBNAIL_TEXTURE,
                       media_state.previous_thumbnail_width,
                       media_state.previous_thumbnail_height,
                       media_state.previous_thumbnail_rgba);
}

JSValue MakeMediaThumbnailEvent(JSContext* context, const WPSceneScriptMediaState& media_state) {
    JSValue event = JS_NewObject(context);
    JS_SetPropertyStr(
        context, event, "hasThumbnail", JS_NewBool(context, media_state.has_thumbnail));
    JS_SetPropertyStr(context,
                      event,
                      "primaryColor",
                      Vec3ToJS(context,
                               {
                                   static_cast<double>(media_state.primary_color[0]),
                                   static_cast<double>(media_state.primary_color[1]),
                                   static_cast<double>(media_state.primary_color[2]),
                               }));
    JS_SetPropertyStr(context,
                      event,
                      "secondaryColor",
                      Vec3ToJS(context,
                               {
                                   static_cast<double>(media_state.secondary_color[0]),
                                   static_cast<double>(media_state.secondary_color[1]),
                                   static_cast<double>(media_state.secondary_color[2]),
                               }));
    JS_SetPropertyStr(context,
                      event,
                      "tertiaryColor",
                      Vec3ToJS(context,
                               {
                                   static_cast<double>(media_state.tertiary_color[0]),
                                   static_cast<double>(media_state.tertiary_color[1]),
                                   static_cast<double>(media_state.tertiary_color[2]),
                               }));
    JS_SetPropertyStr(context,
                      event,
                      "textColor",
                      Vec3ToJS(context,
                               {
                                   static_cast<double>(media_state.text_color[0]),
                                   static_cast<double>(media_state.text_color[1]),
                                   static_cast<double>(media_state.text_color[2]),
                               }));
    JS_SetPropertyStr(context,
                      event,
                      "highContrastColor",
                      Vec3ToJS(context,
                               {
                                   static_cast<double>(media_state.high_contrast_color[0]),
                                   static_cast<double>(media_state.high_contrast_color[1]),
                                   static_cast<double>(media_state.high_contrast_color[2]),
                               }));
    return event;
}

JSValue MakeMediaPropertiesEvent(JSContext* context, const WPSceneScriptMediaState& media_state) {
    JSValue event = JS_NewObject(context);
    // Wallpaper Engine defines the extended media fields as optional, but scripts commonly compare
    // them with an empty string before falling back. Supplying empty strings instead of leaving
    // properties undefined keeps those fallback branches working with Linux MPRIS metadata.
    JS_SetPropertyStr(context, event, "title", JS_NewString(context, media_state.title.c_str()));
    JS_SetPropertyStr(context, event, "artist", JS_NewString(context, media_state.artist.c_str()));
    JS_SetPropertyStr(
        context, event, "albumTitle", JS_NewString(context, media_state.album_title.c_str()));
    JS_SetPropertyStr(
        context, event, "albumArtist", JS_NewString(context, media_state.album_artist.c_str()));
    JS_SetPropertyStr(
        context, event, "subTitle", JS_NewString(context, media_state.sub_title.c_str()));
    JS_SetPropertyStr(context, event, "genres", JS_NewString(context, media_state.genres.c_str()));
    JS_SetPropertyStr(
        context, event, "contentType", JS_NewString(context, media_state.content_type.c_str()));
    return event;
}

JSValue MakeMediaPlaybackEvent(JSContext* context, const WPSceneScriptMediaState& media_state) {
    JSValue event = JS_NewObject(context);
    JS_SetPropertyStr(context, event, "state", JS_NewInt32(context, media_state.playback_state));
    return event;
}

std::optional<WPDynamicValue> ReadDynamicValueFromJS(JSContext* context, JSValueConst value,
                                                     WPDynamicValue::Type hint) {
    const auto script_value = ScriptValueFromJS(context, value, hint);
    if (! script_value.has_value()) return std::nullopt;
    return WPDynamicValue::FromScriptValue(*script_value, hint);
}

constexpr float kSceneScriptDegreesToRadians = 0.017453292519943295769f;
constexpr float kSceneScriptRadiansToDegrees = 57.295779513082320877f;

bool IsAngleProperty(std::string_view property_name) { return property_name == "angles"; }

bool RegistrationUsesScriptAngleDegrees(const WPSceneScriptRegistration& registration) {
    // Material callbacks use the same public units as the material's property accessors.
    // Resolve the registered uniform's scalar metadata instead of inferring units from its
    // name; unflagged scalars and unrelated vectors must retain their original values.
    if (registration.target_kind == WPSceneScriptTargetKind::MaterialUniform) {
        if (registration.material == nullptr) return false;
        const auto* uniform =
            FindMaterialUniformValue(*registration.material, registration.property_name);
        return uniform != nullptr &&
               MaterialScalarUsesDegrees(*registration.material, registration.property_name, *uniform);
    }

    // Layer and camera rotations also expose degrees while retaining radians internally.
    return IsAngleProperty(registration.property_name) &&
           (registration.target_kind == WPSceneScriptTargetKind::Layer ||
            registration.target_kind == WPSceneScriptTargetKind::Camera);
}

bool RegistrationUsesNumericVisibleScriptValue(const WPSceneScriptRegistration& registration) {
    // `visible` is stored as a renderer boolean, while scalar script templates expect the
    // init/update argument to be numeric. A template that reads a number directly and otherwise
    // takes value.x would turn a JS boolean into undefined, then return NaN and hide the layer
    // during boolean conversion. Expose visible registration values as 1.0/0.0 while retaining
    // boolean owner storage, so scalar templates and ordinary truthy checks receive usable
    // values.
    if (registration.property_name != "visible") return false;
    return registration.target_kind == WPSceneScriptTargetKind::Layer ||
           registration.target_kind == WPSceneScriptTargetKind::Camera ||
           registration.target_kind == WPSceneScriptTargetKind::Effect ||
           registration.target_kind == WPSceneScriptTargetKind::AnimationLayer;
}

WPDynamicValue ConvertFloat3Scale(const WPDynamicValue& value, float scale) {
    std::array<float, 3> vector {};
    if (! value.tryGet(&vector)) return value;
    return WPDynamicValue(
        std::array<float, 3> { vector[0] * scale, vector[1] * scale, vector[2] * scale });
}

WPDynamicValue ConvertScriptAngleScale(const WPSceneScriptRegistration& registration,
                                       const WPDynamicValue& value, float scale) {
    if (registration.target_kind == WPSceneScriptTargetKind::MaterialUniform) {
        float scalar = 0.0f;
        if (!value.tryGet(&scalar)) return value;
        return WPDynamicValue(scalar * scale);
    }
    return ConvertFloat3Scale(value, scale);
}

std::array<double, 3> ConvertEulerArrayScale(const std::array<double, 3>& value, double scale) {
    return { value[0] * scale, value[1] * scale, value[2] * scale };
}

WPDynamicValue ToScriptFacingRegistrationValue(const WPSceneScriptRegistration& registration,
                                               const WPDynamicValue&            value) {
    if (RegistrationUsesNumericVisibleScriptValue(registration)) {
        bool visible = false;
        if (value.tryGet(&visible)) return WPDynamicValue(visible ? 1.0f : 0.0f);
    }

    if (! RegistrationUsesScriptAngleDegrees(registration)) return value;

    // SceneScript authors write formulas such as atan2(...) * 180 / PI for layer angles. Convert
    // the renderer's internal radians to degrees before passing the update/init argument so those
    // formulas can preserve and modify the incoming value without mixing units.
    return ConvertScriptAngleScale(registration, value, kSceneScriptRadiansToDegrees);
}

WPDynamicValue FromScriptFacingRegistrationValue(const WPSceneScriptRegistration& registration,
                                                 const WPDynamicValue&            value) {
    if (! RegistrationUsesScriptAngleDegrees(registration)) return value;

    // Convert script-returned degrees back to the renderer's radian storage exactly at the
    // registration boundary. This keeps object transforms, property animation, and JSON parsing code
    // single-purpose: they continue to deal only in renderer-native radians.
    return ConvertScriptAngleScale(registration, value, kSceneScriptDegreesToRadians);
}

WPDynamicValue ToScriptFacingLayerPropertyValue(std::string_view property_name,
                                                const WPDynamicValue& value) {
    if (! IsAngleProperty(property_name)) return value;

    // Direct script property access through thisLayer.angles follows the same degree-based
    // Wallpaper Engine contract as property update scripts; object transforms store radians.
    return ConvertFloat3Scale(value, kSceneScriptRadiansToDegrees);
}

WPDynamicValue FromScriptFacingLayerPropertyValue(std::string_view property_name,
                                                  const WPDynamicValue& value) {
    if (! IsAngleProperty(property_name)) return value;

    // Direct assignments like thisLayer.angles = new Vec3(...) arrive in degrees from scripts and
    // must be converted before comparison with, or writes to, the live object transform.
    return ConvertFloat3Scale(value, kSceneScriptDegreesToRadians);
}

SceneTransform& LayerRuntimeTransform(const WPSceneScriptHost::Opaque& opaque, int32_t layer_id) {
    // Layer property evaluation runs after scene-object registration. The identity owns the live
    // placement record; querying or writing a script property must not depend on a draw handle's
    // storage or lifetime. Private source and final phases never enter this script-facing path.
    return *opaque.scene->FindSceneObject(layer_id)->RuntimeTransform();
}

std::optional<WPDynamicValue> ReadLayerPropertyValue(const WPSceneScriptHost::Opaque* opaque,
                                                     int32_t                          layer_id,
                                                     std::string_view property_name) {
    const auto* object = opaque->scene->FindSceneObject(layer_id);
    if (object == nullptr || object->RuntimeTransform() == nullptr) return std::nullopt;

    if (property_name == "name") return WPDynamicValue(object->Name());
    if (property_name == "visible") return WPDynamicValue(object->LocalVisible());
    if (property_name == "pathprogress") return WPDynamicValue(object->Path().progress);
    if (const auto& strip = object->Path().deformation) {
        if (property_name == "pathdeformprogress") return WPDynamicValue(strip->progress);
        if (property_name == "pathdeformwidth") return WPDynamicValue(strip->width);
        if (property_name == "pathdeformlength") return WPDynamicValue(strip->length);
    }
    if (property_name == "pathfollow") return WPDynamicValue(object->Path().follow);
    if (property_name == "pathalign") return WPDynamicValue(object->Path().align);
    if (property_name == "perspective" && object->Kind() == SceneObjectKind::Model) {
        return WPDynamicValue(object->ModelPerspective());
    }
    if (property_name == "color" && !object->RuntimeLights().empty()) {
        const auto color = object->RuntimeLights().front()->color();
        return WPDynamicValue(std::array { color.x(), color.y(), color.z() });
    }
    if (const auto* modulation = object->ModulationState()) {
        // A property's value is retained on the owner; neither an empty effect list nor a private
        // draw's camera changes this read.
        if (property_name == "color") return WPDynamicValue(modulation->color);
        if (property_name == "alpha") return WPDynamicValue(modulation->alpha);
        if (property_name == "brightness") return WPDynamicValue(modulation->brightness);
    }
    if (const auto* image = object->ImageRuntimeState()) {
        if (property_name == "alpha") return WPDynamicValue(image->alpha);
        if (property_name == "brightness") return WPDynamicValue(image->brightness);
    }
    auto* node = object->LayerNode();
    const auto* text_layer = FindTextLayerById(opaque, layer_id);
    if (text_layer != nullptr && property_name == "origin") {
        // Text nodes keep their authored origin as the scene translation. Returning the registry value
        // rather than the node transform still matters for screen-anchored text, where the renderer may
        // temporarily shift the node into the active camera frame without changing script-visible state.
        return WPDynamicValue(text_layer->object.origin);
    }
    if (property_name == "origin") {
        const auto& value = LayerRuntimeTransform(*opaque, layer_id).Translate();
        return WPDynamicValue(std::array<float, 3> { value.x(), value.y(), value.z() });
    }
    if (property_name == "angles") {
        const auto& value = LayerRuntimeTransform(*opaque, layer_id).Rotation();
        return WPDynamicValue(std::array<float, 3> { value.x(), value.y(), value.z() });
    }
    if (property_name == "scale") {
        const auto& value = LayerRuntimeTransform(*opaque, layer_id).Scale();
        return WPDynamicValue(std::array<float, 3> { value.x(), value.y(), value.z() });
    }
    if (property_name == "parallaxDepth") {
        if (const auto* data = GetNodeData(opaque, node)) {
            return WPDynamicValue(data->parallaxDepth);
        }
    }
    if (opaque != nullptr) {
        if (const auto* image_layer = FindImageLayerById(opaque, layer_id);
            image_layer != nullptr) {
            if (property_name == "size") return WPDynamicValue(image_layer->size);
            if (property_name == "copybackground") {
                return WPDynamicValue(image_layer->copy_background);
            }
        }
        if (opaque->scene != nullptr && layer_id != 0) {
            if (const auto& layer_lights = opaque->scene->GetLayerRuntimeLights(layer_id);
                ! layer_lights.empty() && layer_lights.front() != nullptr) {
                if (property_name == "intensity") {
                    return WPDynamicValue(layer_lights.front()->intensity());
                }
                if (property_name == "radius") {
                    return WPDynamicValue(layer_lights.front()->radius());
                }
            }
        }
    }

    if (opaque != nullptr) {
        if (layer_id != 0) {
            if (auto particle_value = ReadParticlePropertyValue(opaque, layer_id, property_name);
                particle_value.has_value()) {
                return particle_value;
            }

            std::optional<WPDynamicValue> result;
            bool                          inconsistent_color_copies = false;
            auto                          capture_color = [&](const SceneMaterial& material) {
                const auto color = ReadMaterialLayerColor(material);
                if (! color.has_value()) return;

                WPDynamicValue value(*color);
                if (! result.has_value()) {
                    result = value;
                    return;
                }
                if (! result->equals(value)) {
                    // Effect-backed image layers carry object tint in both their source material
                    // and their intermediate effect-pass materials. If an older live edit updated
                    // only one copy, returning "unknown" prevents the no-op fast path from hiding
                    // the stale material during the next user-property dispatch.
                    inconsistent_color_copies = true;
                }
            };
            ForEachBaseLayerMaterial(
                const_cast<WPSceneScriptHost::Opaque*>(opaque),
                layer_id,
                [&](const SceneMaterial& material, SceneNode*) {
                    if (property_name == "color") {
                        capture_color(material);
                        return;
                    }
                    if (property_name == "alpha") {
                        if (result.has_value()) return;
                        if (const auto alpha = ReadMaterialFloatUniform(material, "g_UserAlpha");
                            alpha.has_value()) {
                            result = WPDynamicValue(*alpha);
                        } else if (const auto alpha_fallback =
                                       ReadMaterialFloatUniform(material, "g_Alpha");
                                   alpha_fallback.has_value()) {
                            result = WPDynamicValue(*alpha_fallback);
                        } else if (const auto color4 =
                                       ReadMaterialFloat4Uniform(material, "g_Color4");
                                   color4.has_value()) {
                            result = WPDynamicValue((*color4)[3]);
                        }
                        return;
                    }
                    if (property_name == "brightness") {
                        if (const auto brightness =
                                ReadMaterialFloatUniform(material, "g_Brightness");
                            brightness.has_value()) {
                            result = WPDynamicValue(*brightness);
                        }
                    }
                });
            if (property_name == "color") {
                ForEachEffectLayerMaterial(
                    const_cast<WPSceneScriptHost::Opaque*>(opaque),
                    layer_id,
                    [&](const SceneMaterial& material,
                        SceneNode*           effect_node,
                        const std::string&   output) {
                        if (IsFinalEffectCompositeNode(material, effect_node, output)) return;
                        capture_color(material);
                    });
                if (inconsistent_color_copies) return std::nullopt;
            }
            if (result.has_value()) return result;
        }
    }
    return std::nullopt;
}

bool ApplyLayerPropertyValue(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                             std::string_view property_name, const WPDynamicValue& value) {
    auto* object = opaque->scene->FindSceneObject(layer_id);
    if (object == nullptr || object->RuntimeTransform() == nullptr) return false;
    auto* node = object->LayerNode();

    if (property_name == "pathprogress") return value.tryGet(&object->Path().progress);
    if (const auto& strip = object->Path().deformation) {
        float* target = nullptr;
        if (property_name == "pathdeformprogress") target = &strip->progress;
        if (property_name == "pathdeformwidth") target = &strip->width;
        if (property_name == "pathdeformlength") target = &strip->length;
        if (target) {
            float updated = 0;
            if (!value.tryGet(&updated) || !std::isfinite(updated)) return false;
            if (*target != updated) {
                *target = updated;
                if (auto& layer = object->ImageEffectLayer()) layer->SyncResolvedOutputMesh();
            }
            return true;
        }
    }
    if (property_name == "pathfollow") return value.tryGet(&object->Path().follow);
    if (property_name == "pathalign") return value.tryGet(&object->Path().align);

    if (property_name == "color" && !object->RuntimeLights().empty()) {
        std::array<float, 3> color {};
        if (!value.tryGet(&color)) return false;
        for (auto* light : object->RuntimeLights()) light->setColor(Eigen::Vector3f(color.data()));
        return true;
    }

    if (property_name == "perspective" && object->Kind() == SceneObjectKind::Model) {
        bool perspective = false;
        if (! value.tryGet(&perspective)) return false;
        // Projection belongs to this owner and is evaluated for each draw and cursor query.
        // Shared model data, the scene camera and graph topology do not change with this bit.
        object->SetModelPerspective(perspective);
        return true;
    }

    if (property_name == "name") {
        std::string name;
        if (! value.tryGet(&name)) return false;
        object->SetName(name);
        if (node != nullptr) node->SetName(name);
        opaque->scene->layerNameToId[name] = layer_id;
        return true;
    }

    if (property_name == "visible") {
        bool visible = false;
        if (! value.tryGet(&visible)) return false;
        opaque->scene->SetLayerLocalVisibility(layer_id, visible);
        opaque->scene->ApplyLayerVisibility(layer_id);
        return true;
    }

    if (auto* modulation = object->ModulationState(); modulation != nullptr &&
        (property_name == "color" || property_name == "alpha" || property_name == "brightness")) {
        // Vector/scalar setters write only their owner field and these descriptors have no update
        // callback. In particular, a shape's final-draw material is not a proxy for this storage:
        // getMaterial(n) controls keep their own values, even when they happen to use
        // alpha/color/brightness aliases.
        const bool applied = property_name == "color" ? value.tryGet(&modulation->color)
            : property_name == "alpha" ? value.tryGet(&modulation->alpha)
                                       : value.tryGet(&modulation->brightness);
        if (applied && wallpaper::diagnostics::Options().trace_shape_state) {
            LOG_INFO("SceneShapeOwnerProperty: layer=%d property='%.*s' value=%s "
                     "material-controls=unchanged",
                     layer_id, static_cast<int>(property_name.size()), property_name.data(),
                     value.describe().c_str());
        }
        return applied;
    }

    if (property_name == "copybackground") {
        auto* image_layer = object->ImageRuntimeState();
        bool copy_background;
        if (image_layer == nullptr || !value.tryGet(&copy_background)) return false;
        if (image_layer->copy_background == copy_background) return true;
        image_layer->copy_background = copy_background;
        // The live copybackground property controls the source card/clear, child alpha writes and
        // destination blend. Rebuild the composition's draw sequence from the owner value so
        // these states change together without resizing destinations or rematerializing the
        // layer. Empty logical owners retain only the value.
        const bool rebuild = object->Passthrough() && object->ImageEffectLayer() != nullptr;
        if (rebuild) opaque->scene->MarkRenderGraphTopologyDirty();
        LOG_INFO("SceneCompositionPropertyUpdate: layer=%d name='%s' copybackground=%s "
                 "rebuild=%s",
                 layer_id, object->Name().c_str(), copy_background ? "true" : "false",
                 rebuild ? "true" : "false");
        return true;
    }

    if (property_name == "size" && object->Kind() == SceneObjectKind::Shape) {
        // Shape's typed setter copies the two owner fields and has no resource-update callback.
        // The write succeeds even when the owner has no effects or mesh; neither positivity
        // clamps nor an approximate-equality filter belong to this storage operation. Resource
        // setup consumes the live size at a separate setup boundary, so leave the retained card,
        // alignment, cameras and render-graph dirtiness alone. Resolve this descriptor before
        // particle dispatch: a shape's float2 is not a scalar particle override, and must not
        // enter that unrelated conversion path.
        std::array<float, 2> new_size {};
        if (! value.tryGet(&new_size)) return false;
        auto& size = object->ImageRuntimeState()->size;
        const auto old_size = size;
        size = new_size;
        if (wallpaper::diagnostics::Options().trace_shape_state) {
            LOG_INFO("SceneShapeOwnerSize: layer=%d old=[%.6f %.6f] "
                     "stored=[%.6f %.6f] accepted=true materialized=%s "
                     "geometry=retained resources-dirty=%s topology-dirty=%s",
                     layer_id, old_size[0], old_size[1], new_size[0], new_size[1],
                     object->ImageEffectLayer() != nullptr ? "true" : "false",
                     opaque->scene->renderGraphResourcesDirty ? "true" : "false",
                     opaque->scene->renderGraphTopologyDirty ? "true" : "false");
        }
        return true;
    }

    if (opaque != nullptr) {
        if (property_name == "size") {
            // `size` is ambiguous: image/text layers use a 2D quad size, while particle
            // instanceoverride.size is a scalar emitter multiplier. Let the particle subsystem
            // consume its own property before resolving the drawable owner's two-component size.
            if (ApplyParticlePropertyValue(opaque, layer_id, property_name, value)) return true;

            auto* image_layer = FindImageLayerById(opaque, layer_id);
            if (image_layer == nullptr) return false;

            std::array<float, 2> new_size {};
            if (! value.tryGet(&new_size)) return false;
            new_size[0] = std::max(new_size[0], 1.0f);
            new_size[1] = std::max(new_size[1], 1.0f);

            const auto old_size = image_layer->size;
            if (std::abs(old_size[0] - new_size[0]) < 0.001f &&
                std::abs(old_size[1] - new_size[1]) < 0.001f) {
                return true;
            }

            bool updated_mesh = false;
            ForEachBaseLayerMaterial(opaque, layer_id, [&](SceneMaterial&, SceneNode* mesh_node) {
                if (mesh_node == nullptr || mesh_node->Mesh() == nullptr) return;
                const auto& effect_layer = object->ImageEffectLayer();
                // The bridge retains its ordinary card independently of the current draw. A
                // private source can select texture-space geometry, while a destination draw can
                // select an imported static mesh. Resize the retained card so later visibility
                // changes observe the new size without stretching either of those currently
                // selected streams.
                auto* card_mesh = effect_layer != nullptr &&
                    mesh_node == node
                    ? &effect_layer->SourceMesh() : mesh_node->Mesh();
                updated_mesh = UpdateQuadMeshSize(card_mesh, new_size) || updated_mesh;
            });

            if (!object->Path().deformation && opaque->scene->HasLayerNodeSlot(layer_id)) {
                RefreshAlignedLayerPivot(
                    opaque->scene->GetLayerNode(layer_id), image_layer->alignment, new_size);
            }

            if (const auto* resized_object = opaque->scene->FindSceneObject(layer_id);
                const auto effect_layer_ref =
                    resized_object != nullptr ? resized_object->ImageEffectLayer() : nullptr) {
                effect_layer_ref->SetCardSize(new_size);
                for (const auto& camera_name : effect_layer_ref->RuntimeCameraNames()) {
                    auto camera_it = opaque->scene->cameras.find(camera_name);
                    if (camera_it == opaque->scene->cameras.end()) continue;

                    if (! IsCameraLinkedFromScene(*opaque->scene, camera_name)) {
                        if (camera_name == effect_layer_ref->BridgeCameraName() &&
                            effect_layer_ref->GetPrelightingSource() != nullptr) {
                            // The active prelighting source projection follows its fixed
                            // destination extent; only the ordinary source camera follows size.
                            if (!effect_layer_ref->UsesPrelightingSource()) {
                                camera_it->second->SetOrthographicViewRect(
                                    -new_size[0] * 0.5, new_size[0] * 0.5,
                                    -new_size[1] * 0.5, new_size[1] * 0.5);
                            }
                        } else {
                            camera_it->second->SetWidth(
                                std::max(1.0, static_cast<double>(new_size[0])));
                            camera_it->second->SetHeight(
                                std::max(1.0, static_cast<double>(new_size[1])));
                            camera_it->second->Update();
                        }
                    }
                    if (camera_name == effect_layer_ref->BridgeCameraName()) {
                        if (!object->Path().deformation) {
                            updated_mesh =
                                UpdateQuadMeshSize(&effect_layer_ref->FinalMesh(), new_size) ||
                                updated_mesh;
                        }
                        // Image-layer size edits also run through the resource-only rebuild path,
                        // which means the resolved effect output node keeps rendering until a full
                        // topology rebuild happens. Synchronizing the live output mesh here keeps
                        // runtime-resized effect quads visually consistent immediately.
                        effect_layer_ref->SyncResolvedOutputMesh();
                    }
                }
            }

            // A script-driven size change only moves the card. The layer's destination targets and
            // effect FBOs keep the extent they were interned with at load; they are sized from the
            // source texture, not from the card, and a registered target is never resized.
            image_layer->size = new_size;
            // Image-layer size edits keep the same scene nodes and pass topology. Marking this as
            // a resource-only rebuild lets the renderer recreate effect targets/cameras without
            // discarding the static scene mesh uploads that are unrelated to the resize itself.
            opaque->scene->MarkRenderGraphResourcesDirty();
            return updated_mesh || opaque->scene->FindImageEffectLayer(layer_id) != nullptr;
        }
    }

    if (opaque != nullptr) {
        if (layer_id != 0) {
            // Particle colors authored under instanceoverride are not material constants. Give the
            // particle runtime a chance to consume `colorn` and particle-layer `color` before the
            // generic image/text material tint path handles ordinary layer colors.
            if (ApplyParticlePropertyValue(opaque, layer_id, property_name, value)) return true;

            if (property_name == "color") {
                std::array<float, 3> color {};
                if (! value.tryGet(&color)) return false;

                bool        applied        = false;
                std::size_t base_targets   = 0;
                std::size_t effect_targets = 0;
                ForEachBaseLayerMaterial(
                    opaque, layer_id, [&](SceneMaterial& material, SceneNode*) {
                        if (! ApplyMaterialLayerColor(material, color)) return;
                        applied = true;
                        base_targets++;
                    });
                ForEachEffectLayerMaterial(
                    opaque,
                    layer_id,
                    [&](SceneMaterial& material, SceneNode* node, const std::string& output) {
                        // Publication is owned by the draw phase, outside this authored-effect
                        // list, so live tint edits update source/effect materials without tinting
                        // the resolved result twice.
                        if (IsFinalEffectCompositeNode(material, node, output)) return;
                        // Normal effect-pass materials inherit the layer color during cold parse.
                        // Keep their live constants synchronized with the source material, while
                        // leaving the final composite pass untinted because it intentionally
                        // samples the already colored effect output.
                        if (! ApplyMaterialLayerColor(material, color)) return;
                        applied = true;
                        effect_targets++;
                    });
                if (applied && opaque->color_apply_reported_layers.insert(layer_id).second) {
                    LOG_INFO("SceneLayerColorApply: layer=%d color=[%.3f, %.3f, %.3f] "
                             "base-targets=%zu effect-targets=%zu",
                             layer_id,
                             color[0],
                             color[1],
                             color[2],
                             base_targets,
                             effect_targets);
                }
                return applied;
            }

            if (property_name == "alpha") {
                float alpha = 0.0f;
                if (! value.tryGet(&alpha)) return false;

                auto* image = object->ImageRuntimeState();
                if (image) image->alpha = alpha;
                bool applied = image != nullptr;
                auto apply_alpha = [&](SceneMaterial& material, bool update_user_alpha) {
                    bool updated = false;
                    if (MaterialHasUniform(material, "g_Alpha")) {
                        WriteMaterialFloatUniform(material, "g_Alpha", alpha);
                        updated = true;
                    }
                    if (update_user_alpha && MaterialHasUniform(material, "g_UserAlpha")) {
                        WriteMaterialFloatUniform(material, "g_UserAlpha", alpha);
                        updated = true;
                    }
                    if (MaterialHasUniform(material, "g_Color4")) {
                        auto color4 =
                            ReadMaterialFloat4Uniform(material, "g_Color4")
                                .value_or(std::array<float, 4> { 1.0f, 1.0f, 1.0f, alpha });
                        color4[3] = alpha;
                        WriteMaterialFloat4Uniform(material, "g_Color4", color4);
                        updated = true;
                    }
                    applied = applied || updated;
                };

                ForEachBaseLayerMaterial(
                    opaque, layer_id, [&](SceneMaterial& material, SceneNode*) {
                        apply_alpha(material, image == nullptr);
                    });

                // Some effect chains keep the layer alpha on their final pass only.
                ForEachEffectLayerMaterial(
                    opaque,
                    layer_id,
                    [&](SceneMaterial& material, SceneNode* node, const std::string& output) {
                        const bool is_final_composite_node =
                            IsFinalEffectCompositeNode(material, node, output);
                        if (! is_final_composite_node &&
                            MaterialHasUniform(material, "g_UserAlpha")) {
                            return;
                        }

                        apply_alpha(material, is_final_composite_node);
                    });
                return applied;
            }

            if (property_name == "brightness") {
                float brightness = 0.0f;
                if (! value.tryGet(&brightness)) return false;
                if (auto* image = object->ImageRuntimeState()) {
                    image->brightness = brightness;
                    return true;
                }

                bool applied = false;
                ForEachBaseLayerMaterial(
                    opaque, layer_id, [&](SceneMaterial& material, SceneNode*) {
                        if (! MaterialHasUniform(material, "g_Brightness")) return;
                        WriteMaterialFloatUniform(material, "g_Brightness", brightness);
                        applied = true;
                    });
                return applied;
            }
        }
    }

    if (opaque != nullptr && opaque->scene != nullptr) {
        if (layer_id != 0) {
            // An empty list means no lights are mounted for this layer (registration never stores
            // an empty entry), so the write falls through to the generic handling below exactly
            // like the former absent map entry did.
            if (const auto& layer_lights = opaque->scene->GetLayerRuntimeLights(layer_id);
                ! layer_lights.empty()) {
                if (property_name == "intensity") {
                    float intensity = 0.0f;
                    if (! value.tryGet(&intensity)) return false;
                    if (wallpaper::diagnostics::Options().trace_volumetrics) {
                        LOG_INFO("SceneLightIntensityApply: layer=%d elapsed=%.6f "
                                 "intensity=%.6f targets=%zu",
                                 layer_id, opaque->scene->elapsingTime,
                                 intensity, layer_lights.size());
                    }
                    for (auto* light : layer_lights) {
                        if (light != nullptr) light->setIntensity(intensity);
                    }
                    return true;
                }
                if (property_name == "radius") {
                    float radius = 0.0f;
                    if (! value.tryGet(&radius)) return false;
                    for (auto* light : layer_lights) {
                        if (light != nullptr) light->setRadius(radius);
                    }
                    return true;
                }
            }
        }
    }

    std::array<float, 3> vector {};
    if (! value.tryGet(&vector)) return false;
    auto apply_text_layer_transform = [&](std::string_view transform_name) -> std::optional<bool> {
        if (opaque == nullptr || opaque->scene == nullptr || layer_id == 0) return std::nullopt;
        if (FindTextLayerById(opaque, layer_id) == nullptr) return std::nullopt;

        return ApplyTextLayerTransformValue(
            *opaque->scene, layer_id, node, transform_name, vector);
    };

    if (property_name == "origin") {
        if (auto text_result = apply_text_layer_transform(property_name);
            text_result.has_value()) return *text_result;

        LayerRuntimeTransform(*opaque, layer_id).SetTranslate(
            Eigen::Vector3f { vector[0], vector[1], vector[2] });
        return true;
    }
    if (property_name == "angles") {
        if (auto text_result = apply_text_layer_transform(property_name);
            text_result.has_value()) return *text_result;

        LayerRuntimeTransform(*opaque, layer_id).SetRotation(
            Eigen::Vector3f { vector[0], vector[1], vector[2] });
        return true;
    }
    if (property_name == "scale") {
        if (auto text_result = apply_text_layer_transform(property_name);
            text_result.has_value()) return *text_result;

        LayerRuntimeTransform(*opaque, layer_id).SetScale(
            Eigen::Vector3f { vector[0], vector[1], vector[2] });
        return true;
    }
    if (property_name == "parallaxDepth") {
        std::array<float, 2> parallax {};
        if (! value.tryGet(&parallax)) return false;
        if (opaque != nullptr && layer_id != 0) {
            if (auto* text_layer = FindTextLayerById(opaque, layer_id); text_layer != nullptr) {
                text_layer->object.parallaxDepth = parallax;
                text_layer->object.parallaxDepthAuthored = true;
            }
        }
        if (auto* data = GetNodeData(opaque, node)) {
            data->parallaxDepth = parallax;
            return true;
        }
    }

    return false;
}

const Scene::CameraLayerRuntimeState*
FindCameraLayerState(const WPSceneScriptHost::Opaque* opaque, int32_t layer_id) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    return static_cast<const Scene*>(opaque->scene)->FindCameraLayerState(layer_id);
}

Scene::CameraLayerRuntimeState*
FindCameraLayerState(WPSceneScriptHost::Opaque* opaque, int32_t layer_id) {
    return const_cast<Scene::CameraLayerRuntimeState*>(
        FindCameraLayerState(static_cast<const WPSceneScriptHost::Opaque*>(opaque), layer_id));
}

std::optional<WPDynamicValue>
ReadCameraLayerPropertyValue(const WPSceneScriptHost::Opaque* opaque,
                             const WPSceneScriptRegistration& registration) {
    const auto* camera_layer = FindCameraLayerState(opaque, registration.object_id);
    if (camera_layer == nullptr || opaque == nullptr || opaque->scene == nullptr) {
        return std::nullopt;
    }

    if (registration.property_name == "visible") {
        return WPDynamicValue(opaque->scene->GetLayerLocalVisibility(registration.object_id));
    }
    if (registration.property_name == "origin") return WPDynamicValue(camera_layer->origin);
    if (registration.property_name == "angles") return WPDynamicValue(camera_layer->angles);
    if (registration.property_name == "zoom") {
        return WPDynamicValue(static_cast<float>(camera_layer->zoom));
    }
    if (registration.property_name == "fov") return WPDynamicValue(camera_layer->fov);

    return std::nullopt;
}

bool ApplyCameraLayerPropertyValue(WPSceneScriptHost::Opaque*       opaque,
                                   const WPSceneScriptRegistration& registration,
                                   const WPDynamicValue&            value) {
    auto* camera_layer = FindCameraLayerState(opaque, registration.object_id);
    if (camera_layer == nullptr || opaque == nullptr || opaque->scene == nullptr) return false;

    if (registration.property_name == "visible") {
        bool visible = false;
        if (! value.tryGet(&visible)) return false;
        // Camera visibility is still authored as layer visibility, but changing it must also
        // reselect the active camera immediately because Wallpaper Engine falls back to the next
        // visible camera layer as soon as this property changes.
        opaque->scene->SetLayerLocalVisibility(registration.object_id, visible);
        opaque->scene->ApplyLayerVisibility(registration.object_id);
        return true;
    }

    if (registration.property_name == "origin") {
        std::array<float, 3> origin {};
        if (! value.tryGet(&origin)) return false;
        camera_layer->origin = origin;
        if (camera_layer->node) {
            camera_layer->node->SetTranslate(
                opaque->scene->ResolveCameraLayerNodeTranslation(origin));
        }
        opaque->scene->UpdateActiveCameraLayer();
        return true;
    }

    if (registration.property_name == "angles") {
        std::array<float, 3> angles {};
        if (! value.tryGet(&angles)) return false;
        camera_layer->angles = angles;
        if (camera_layer->node) {
            camera_layer->node->SetRotation(Eigen::Vector3f { angles[0], angles[1], angles[2] });
        }
        opaque->scene->UpdateActiveCameraLayer();
        return true;
    }

    float scalar = 0.0f;
    if (! value.tryGet(&scalar) || !std::isfinite(scalar)) return false;
    if (registration.property_name == "zoom") {
        // Store the authored zoom even when the layer is inactive. UpdateActiveCameraLayer() will
        // apply it only if this camera layer currently owns the view, matching WE's visibility
        // driven camera selection without throwing away offscreen camera animation state.
        camera_layer->zoom = scalar;
        opaque->scene->UpdateActiveCameraLayer();
        return true;
    }
    if (registration.property_name == "fov") {
        camera_layer->fov = scalar;
        opaque->scene->UpdateActiveCameraLayer();
        return true;
    }

    return false;
}

std::optional<WPDynamicValue> ReadScenePropertyValue(const WPSceneScriptHost::Opaque* opaque,
                                                     std::string_view property_name) {
    if (opaque == nullptr || opaque->scene == nullptr) return std::nullopt;

    if (property_name == "clearenabled") return WPDynamicValue(opaque->scene->clearEnabled);
    if (property_name == "clearcolor") return WPDynamicValue(opaque->scene->clearColor);
    if (property_name == "ambientcolor") return WPDynamicValue(opaque->scene->ambientColor);
    if (property_name == "skylightcolor") return WPDynamicValue(opaque->scene->skylightColor);
    if (property_name == "bloom") return WPDynamicValue(opaque->scene->bloom.enabled);
    if (property_name == "bloomstrength") return WPDynamicValue(opaque->scene->bloom.strength);
    if (property_name == "bloomthreshold") return WPDynamicValue(opaque->scene->bloom.threshold);
    if (property_name == "bloomtint") return WPDynamicValue(opaque->scene->bloom.tint);
    if (property_name == "cameraparallax") return WPDynamicValue(opaque->scene->cameraParallax);
    if (property_name == "cameraparallaxamount") {
        return WPDynamicValue(opaque->scene->cameraParallaxAmount);
    }
    if (property_name == "cameraparallaxdelay") {
        return WPDynamicValue(opaque->scene->cameraParallaxDelay);
    }
    if (property_name == "cameraparallaxmouseinfluence") {
        return WPDynamicValue(opaque->scene->cameraParallaxMouseInfluence);
    }
    if (property_name == "camerashake") return WPDynamicValue(opaque->scene->cameraShake);
    if (property_name == "camerashakeamplitude") {
        return WPDynamicValue(opaque->scene->cameraShakeAmplitude);
    }
    if (property_name == "camerashakeroughness") {
        return WPDynamicValue(opaque->scene->cameraShakeRoughness);
    }
    if (property_name == "camerashakespeed") {
        return WPDynamicValue(opaque->scene->cameraShakeSpeed);
    }
    if (property_name == "zoom") {
        return WPDynamicValue(static_cast<float>(opaque->scene->defaultGlobalCameraZoom));
    }
    const auto& projection = opaque->scene->generalProjection;
    if (property_name == "fov") return WPDynamicValue(projection.fov);
    if (property_name == "perspectiveoverridefov") {
        return WPDynamicValue(projection.perspectiveOverrideFov);
    }
    if (property_name == "nearz") return WPDynamicValue(projection.nearClip);
    if (property_name == "farz") return WPDynamicValue(projection.farClip);
    return std::nullopt;
}

bool ApplyScenePropertyValue(WPSceneScriptHost::Opaque* opaque, std::string_view property_name,
                             const WPDynamicValue& value) {
    if (opaque == nullptr || opaque->scene == nullptr) return false;

    const auto update_scene_bloom_uniform =
        [&](std::string_view uniform_name, const ShaderValue& shader_value) -> bool {
        if (opaque->scene->bloom.node == nullptr || opaque->scene->bloom.node->Mesh() == nullptr ||
            opaque->scene->bloom.node->Mesh()->Material() == nullptr) {
            return false;
        }
        // Scene Bloom's runtime-editable uniforms live on the first extraction pass. Later blur and
        // combine passes intentionally stay parameter-free, matching Wallpaper Engine's utility
        // materials while avoiding render-graph rebuilds for user-property changes.
        opaque->scene->bloom.node->Mesh()->Material()->customShader.constValues
            [std::string(uniform_name)] = shader_value;
        return true;
    };

    // These are frame state, not topology: each scene stage reads the current values immediately
    // before its walk.
    if (property_name == "clearenabled") {
        bool enabled = false;
        if (!value.tryGet(&enabled)) return false;
        opaque->scene->clearEnabled = enabled;
        return true;
    }
    if (property_name == "clearcolor") {
        std::array<float, 3> clear_color {};
        if (! value.tryGet(&clear_color)) return false;
        opaque->scene->clearColor = clear_color;
        return true;
    }
    if (property_name == "ambientcolor") {
        std::array<float, 3> ambient_color {};
        if (! value.tryGet(&ambient_color)) return false;
        opaque->scene->ambientColor = ambient_color;
        UpdateSceneLightingUniforms(opaque);
        return true;
    }
    if (property_name == "skylightcolor") {
        std::array<float, 3> skylight_color {};
        if (! value.tryGet(&skylight_color)) return false;
        opaque->scene->skylightColor = skylight_color;
        UpdateSceneLightingUniforms(opaque);
        return true;
    }
    if (property_name == "bloom") {
        bool enabled = false;
        if (! value.tryGet(&enabled)) return false;
        const bool topology_changed = opaque->scene->bloom.enabled != enabled;
        opaque->scene->bloom.enabled = enabled;
        update_scene_bloom_uniform("u_enabled", ShaderValue(enabled ? 1.0f : 0.0f));

        if (topology_changed) {
            // The scene Bloom bit includes or excludes the whole post-process, rather than
            // drawing neutral black through the disabled chain. Preserve parsed shader nodes for
            // a future enable, but rebuild graph topology so disabled Bloom has no per-frame GPU
            // cost. Private Bloom targets are retired only after the old graph releases its pass
            // descriptors; enabling again cancels any not-yet-drained retirement.
            opaque->scene->renderGraphDirty = true;
            opaque->scene->renderGraphTopologyDirty = true;
            for (const auto& output : opaque->scene->bloom.outputs) {
                if (output.empty() || output == SpecTex_Default) continue;
                if (enabled) {
                    opaque->scene->pendingRenderTargetReleaseKeys.erase(output);
                } else {
                    opaque->scene->pendingRenderTargetReleaseKeys.insert(output);
                }
            }
        }
        return true;
    }
    if (property_name == "bloomtint") {
        std::array<float, 3> tint {};
        if (! value.tryGet(&tint)) return false;
        opaque->scene->bloom.tint = tint;
        // Write both the stock Wallpaper Engine uniform name and the older Hanabi alias so already
        // parsed legacy single-pass Bloom nodes can still react during a runtime transition.
        update_scene_bloom_uniform("g_BloomTint", ShaderValue(tint));
        update_scene_bloom_uniform("u_tint", ShaderValue(tint));
        LOG_INFO("SceneGeneralApply: property='bloomtint' value=[%.3f, %.3f, %.3f]",
                 tint[0],
                 tint[1],
                 tint[2]);
        return true;
    }
    if (property_name == "cameraparallax") {
        bool enabled = false;
        if (! value.tryGet(&enabled)) return false;
        opaque->scene->cameraParallax = enabled;
        ApplySceneCameraParallax(opaque);
        LOG_INFO("SceneGeneralApply: property='cameraparallax' value=%s",
                 enabled ? "true" : "false");
        return true;
    }
    if (property_name == "camerashake") {
        bool enabled = false;
        if (! value.tryGet(&enabled)) return false;
        opaque->scene->cameraShake = enabled;
        LOG_INFO("SceneGeneralApply: property='camerashake' value=%s",
                 enabled ? "true" : "false");
        return true;
    }

    float scalar = 0.0f;
    if (! value.tryGet(&scalar)) return false;
    if (property_name == "cameraparallaxamount") {
        opaque->scene->cameraParallaxAmount = scalar;
        ApplySceneCameraParallax(opaque);
        LOG_INFO("SceneGeneralApply: property='cameraparallaxamount' value=%.3f", scalar);
        return true;
    }
    if (property_name == "bloomstrength") {
        opaque->scene->bloom.strength = scalar;
        // The exact WE-compatible chain consumes `g_BloomStrength`; `u_strength` remains for
        // compatibility with any in-memory legacy parser output created before this graph was built.
        update_scene_bloom_uniform("g_BloomStrength", ShaderValue(scalar));
        update_scene_bloom_uniform("u_strength", ShaderValue(scalar));
        LOG_INFO("SceneGeneralApply: property='bloomstrength' value=%.3f", scalar);
        return true;
    }
    if (property_name == "bloomthreshold") {
        opaque->scene->bloom.threshold = scalar;
        // The downsample/extract shader thresholds on the maximum RGB channel exactly like WE's
        // stock shader, so runtime property updates must target the stock uniform name.
        update_scene_bloom_uniform("g_BloomThreshold", ShaderValue(scalar));
        update_scene_bloom_uniform("u_threshold", ShaderValue(scalar));
        LOG_INFO("SceneGeneralApply: property='bloomthreshold' value=%.3f", scalar);
        return true;
    }
    if (property_name == "cameraparallaxdelay") {
        opaque->scene->cameraParallaxDelay = scalar;
        ApplySceneCameraParallax(opaque);
        LOG_INFO("SceneGeneralApply: property='cameraparallaxdelay' value=%.3f", scalar);
        return true;
    }
    if (property_name == "cameraparallaxmouseinfluence") {
        opaque->scene->cameraParallaxMouseInfluence = scalar;
        ApplySceneCameraParallax(opaque);
        LOG_INFO("SceneGeneralApply: property='cameraparallaxmouseinfluence' value=%.3f", scalar);
        return true;
    }
    if (property_name == "camerashakeamplitude") {
        opaque->scene->cameraShakeAmplitude = scalar;
        LOG_INFO("SceneGeneralApply: property='camerashakeamplitude' value=%.3f", scalar);
        return true;
    }
    if (property_name == "camerashakeroughness") {
        opaque->scene->cameraShakeRoughness = scalar;
        LOG_INFO("SceneGeneralApply: property='camerashakeroughness' value=%.3f", scalar);
        return true;
    }
    if (property_name == "camerashakespeed") {
        opaque->scene->cameraShakeSpeed = scalar;
        LOG_INFO("SceneGeneralApply: property='camerashakespeed' value=%.3f", scalar);
        return true;
    }

    // General properties retain their raw values independently of camera-layer selection.
    // Keep scene zoom separate from the selected zoom: the orthographic frame combines
    // them after scripts, timelines and path updates, before framing and uniform upload.
    // Reading the property during a callback must return its raw value, not that product.
    if (property_name == "zoom") {
        opaque->scene->defaultGlobalCameraZoom = scalar;
        return true;
    }
    auto& projection = opaque->scene->generalProjection;
    if (property_name == "fov") {
        projection.fov = scalar;
        return true;
    }
    if (property_name == "perspectiveoverridefov") {
        projection.perspectiveOverrideFov = scalar;
        return true;
    }
    if (property_name == "nearz") {
        projection.nearClip = scalar;
        return true;
    }
    if (property_name == "farz") {
        projection.farClip = scalar;
        return true;
    }
    return false;
}

std::optional<WPDynamicValue>
ReadAnimationLayerPropertyValue(const WPSceneScriptHost::Opaque* opaque, SceneNode* node,
                                usize index, std::string_view property_name) {
    const auto read_from_layer =
        [&](const WPPuppetLayer::AnimationLayer* layer) -> std::optional<WPDynamicValue> {
        if (layer == nullptr) return std::nullopt;

        if (property_name == "visible") return WPDynamicValue(layer->visible);
        if (property_name == "rate") return WPDynamicValue(static_cast<float>(layer->rate));
        if (property_name == "blend") return WPDynamicValue(static_cast<float>(layer->blend));
        return std::nullopt;
    };

    const auto target_nodes = CollectPuppetLayerNodes(opaque, node);
    if (target_nodes.empty()) {
        const auto* layer = FindAnimationLayerState(opaque, node, index);
        return read_from_layer(layer);
    }

    std::optional<WPDynamicValue> result;
    for (auto* target_node : target_nodes) {
        const auto* data = GetNodeData(opaque, target_node);
        const auto* layer =
            data != nullptr ? data->puppet_layer.AnimationLayerState(index) : nullptr;
        const auto value = read_from_layer(layer);
        if (! value.has_value()) continue;
        if (! result.has_value()) {
            result = value;
            continue;
        }
        if (! result->equals(*value)) {
            // Duplicated effect-backed puppet nodes can temporarily diverge after a runtime edit
            // that touched only the logical node. Reporting "unknown" here disables the usual
            // no-op fast path, forcing the next user-property application to resynchronize every
            // rendered puppet copy instead of trusting the first matching state it finds.
            return std::nullopt;
        }
    }

    return result;
}

bool ApplyAnimationLayerPropertyValue(WPSceneScriptHost::Opaque* opaque, SceneNode* node,
                                      usize index, std::string_view property_name,
                                      const WPDynamicValue& value) {
    const auto target_nodes = CollectPuppetLayerNodes(opaque, node);
    if (target_nodes.empty()) return false;

    bool  applied       = false;
    bool  visible_value = false;
    float rate_value    = 0.0f;
    float blend_value   = 0.0f;

    if (property_name == "visible" && ! value.tryGet(&visible_value)) return false;
    if (property_name == "rate" && ! value.tryGet(&rate_value)) return false;
    if (property_name == "blend" && ! value.tryGet(&blend_value)) return false;

    for (auto* target_node : target_nodes) {
        auto* data = GetNodeData(opaque, target_node);
        if (data == nullptr || ! data->puppet_layer.hasPuppet()) continue;

        auto* layer = data->puppet_layer.AnimationLayerState(index);
        if (layer == nullptr) continue;

        if (property_name == "visible") {
            layer->visible = visible_value;
            // Animation-layer visibility changes alter the normalized puppet blend stack. Recompute
            // every duplicate puppet copy immediately so an effect-backed layer uses the same base
            // pose fallback as a cold parse with this user property already applied.
            data->puppet_layer.RefreshBlendState();
            applied = true;
            continue;
        }
        if (property_name == "rate") {
            layer->rate = rate_value;
            applied     = true;
            continue;
        }
        if (property_name == "blend") {
            layer->blend = blend_value;
            // Blend edits use the same runtime path as visibility edits: the stored per-layer
            // weight and base-pose fallback are derived values, so each rendered puppet copy must
            // rebuild them after the authored blend amount changes.
            data->puppet_layer.RefreshBlendState();
            applied = true;
            continue;
        }

        return false;
    }

    return applied;
}

const SceneImageEffect* FindEffectTarget(const WPSceneScriptHost::Opaque* opaque,
                                         const WPSceneScriptRegistration& registration) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    if (registration.target_id != 0) {
        return opaque->scene->FindImageEffectById(registration.object_id, registration.target_id);
    }
    return opaque->scene->FindImageEffect(registration.object_id, registration.target_index);
}

SceneImageEffect* FindEffectTarget(WPSceneScriptHost::Opaque*       opaque,
                                   const WPSceneScriptRegistration& registration) {
    if (opaque == nullptr || opaque->scene == nullptr) return nullptr;
    if (registration.target_id != 0) {
        return opaque->scene->FindImageEffectById(registration.object_id, registration.target_id);
    }
    return opaque->scene->FindImageEffect(registration.object_id, registration.target_index);
}

std::optional<WPDynamicValue>
ReadEffectPropertyValue(const WPSceneScriptHost::Opaque* opaque,
                        const WPSceneScriptRegistration& registration) {
    const auto* effect = FindEffectTarget(opaque, registration);
    if (effect == nullptr) return std::nullopt;

    if (registration.property_name == "visible") return WPDynamicValue(effect->LocalVisible());
    if (registration.property_name == "name") return WPDynamicValue(effect->EffectName());
    return std::nullopt;
}

bool ApplyEffectPropertyValue(WPSceneScriptHost::Opaque*       opaque,
                              const WPSceneScriptRegistration& registration,
                              const WPDynamicValue&            value) {
    if (opaque == nullptr || opaque->scene == nullptr) return false;
    if (registration.property_name == "name") {
        auto* effect = FindEffectTarget(opaque, registration);
        std::string name;
        if (effect == nullptr || !value.tryGet(&name)) return false;
        if (effect->EffectName() == name) return true;
        effect->SetName(std::move(name));
        LOG_INFO("SceneEffectNameApply: layer=%d effect-id=%d effect-index=%u name='%s'",
                 effect->OwnerLayerId(), effect->EffectId(), effect->EffectIndex(),
                 effect->EffectName().c_str());
        return true;
    }
    if (registration.property_name != "visible") return false;

    bool visible = false;
    if (! value.tryGet(&visible)) return false;
    const bool applied = registration.target_id != 0
                             ? opaque->scene->SetEffectLocalVisibilityById(
                                   registration.object_id, registration.target_id, visible)
                             : opaque->scene->SetEffectLocalVisibility(
                                   registration.object_id, registration.target_index, visible);
    if (applied) {
        LOG_INFO("SceneVisibilityEffectApply: layer=%d effect-id=%d effect-index=%u name='%s' "
                 "visible=%s topology-dirty=%s",
                 registration.object_id,
                 registration.target_id,
                 registration.target_index,
                 registration.object_name.c_str(),
                 visible ? "true" : "false",
                 opaque->scene->renderGraphTopologyDirty ? "true" : "false");
    }
    return applied;
}

LayerValueHint RegistrationValueType(const WPSceneScriptRegistration& registration) {
    if (registration.target_kind == WPSceneScriptTargetKind::Scene) {
        return SceneValueType(registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Sound) {
        return SoundValueType(registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Camera) {
        return CameraLayerValueType(registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::AnimationLayer) {
        return AnimationLayerValueType(registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Effect) {
        return EffectValueType(registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::MaterialUniform) {
        return { registration.value_type, true };
    }
    return LayerValueType(registration.property_name);
}

std::optional<WPDynamicValue>
ReadRegistrationResult(JSContext* context, const WPSceneScriptRegistration& registration,
                       JSValueConst result, WPDynamicValue::Type current_type) {
    if (registration.target_kind == WPSceneScriptTargetKind::Effect &&
        registration.property_name == "name") {
        if (JS_IsNull(result) || JS_IsUndefined(result)) return std::nullopt;
        std::string name;
        if (!ReadJSScalarString(context, result, &name)) {
            LogQuickJSException(context, "effect name conversion");
            return std::nullopt;
        }
        return WPDynamicValue(std::move(name));
    }
    const auto hint = RegistrationValueType(registration);
    return ReadDynamicValueFromJS(context, result, hint.supported ? hint.type : current_type);
}

std::optional<WPDynamicValue> ReadRegistrationValue(const WPSceneScriptHost::Opaque* opaque,
                                                    const WPSceneScriptRegistration& registration) {
    if (registration.target_kind == WPSceneScriptTargetKind::Scene) {
        return ReadScenePropertyValue(opaque, registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Sound) {
        return ReadSoundPropertyValue(opaque, registration.object_id, registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Camera) {
        return ReadCameraLayerPropertyValue(opaque, registration);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Layer) {
        if (const auto text_value = ReadTextLayerPropertyValue(
                opaque, registration.object_id, registration.property_name);
            text_value.has_value()) {
            return text_value;
        }
    }
    if (registration.target_kind == WPSceneScriptTargetKind::AnimationLayer) {
        return ReadAnimationLayerPropertyValue(
            opaque, FindNodeById(const_cast<WPSceneScriptHost::Opaque*>(opaque),
                                 registration.object_id),
            registration.target_index, registration.property_name);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Effect) {
        return ReadEffectPropertyValue(opaque, registration);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::MaterialUniform) {
        return ReadMaterialUniformPropertyValue(registration);
    }
    return ReadLayerPropertyValue(opaque, registration.object_id, registration.property_name);
}

bool ApplyRegistrationValue(WPSceneScriptHost::Opaque*       opaque,
                            const WPSceneScriptRegistration& registration,
                            const WPDynamicValue&            value) {
    // Layer alpha is also script state. Beat scripts may intentionally animate through values above
    // one (for example 0..2) and read that value back on the next frame to decide when the attack
    // phase has completed. The UNORM render target performs the eventual output saturation; clamping
    // here traps such scripts below their authored maximum and leaves the layer permanently active.
    const auto& runtime_value = value;
    const auto current = ReadRegistrationValue(opaque, registration);
    const bool is_text_registration =
        registration.target_kind == WPSceneScriptTargetKind::Layer &&
        FindTextLayerById(opaque, registration.object_id) != nullptr &&
        HasTextLayerProperty(registration.property_name);
    if (current.has_value() && current->equals(runtime_value)) {
        // Most scene scripts return the current value every frame even when the visual state is
        // unchanged. Treat that as a no-op without logging so steady-state text scripts behave like
        // cheap state polling instead of forcing the logger onto the critical render/update path.
        return true;
    }

    if (is_text_registration) {
        return ApplyTextLayerPropertyValue(
            opaque, registration.object_id, registration.property_name, runtime_value);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::AnimationLayer) {
        return ApplyAnimationLayerPropertyValue(opaque,
                                                FindNodeById(opaque, registration.object_id),
                                                registration.target_index,
                                                registration.property_name,
                                                runtime_value);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Effect) {
        return ApplyEffectPropertyValue(opaque, registration, runtime_value);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Scene) {
        return ApplyScenePropertyValue(opaque, registration.property_name, runtime_value);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Sound) {
        return ApplySoundPropertyValue(
            opaque, registration.object_id, registration.property_name, runtime_value);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::Camera) {
        return ApplyCameraLayerPropertyValue(opaque, registration, runtime_value);
    }
    if (registration.target_kind == WPSceneScriptTargetKind::MaterialUniform) {
        return ApplyMaterialUniformPropertyValue(opaque, registration, runtime_value);
    }
    return ApplyLayerPropertyValue(
        opaque, registration.object_id, registration.property_name, runtime_value);
}

void FreeJSValue(JSContext* context, JSValue& value) {
    if (! JS_IsUndefined(value)) {
        JS_FreeValue(context, value);
        value = JS_UNDEFINED;
    }
}

bool ReadConsoleMessage(JSContext* context, int argc, JSValueConst* argv, std::string& message) {
    // String conversion can execute authored hooks. Both console methods must stop at the
    // first failed conversion, leaving the pending exception for their native callback to
    // return. Publish only a complete message: later hooks and partial output are observable
    // side effects even when the script catches the original conversion failure.
    for (int i = 0; i < argc; i++) {
        const char* text = JS_ToCString(context, argv[i]);
        if (text == nullptr) return false;
        if (i != 0) message.push_back(' ');
        message += text;
        JS_FreeCString(context, text);
    }
    return true;
}

JSValue NativeConsoleLog(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    std::string message;
    if (! ReadConsoleMessage(context, argc, argv, message)) return JS_EXCEPTION;
#if WESCENE_ENABLE_DIAGNOSTICS
    // Authored console output remains available in diagnostics and golden builds without
    // adding per-frame script noise to release renderer logs.
    WallpaperLog(LOGLEVEL_INFO, "", 0, "SceneScript log: %s", message.c_str());
#endif
    return JS_UNDEFINED;
}

JSValue NativeConsoleError(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    std::string message;
    if (! ReadConsoleMessage(context, argc, argv, message)) return JS_EXCEPTION;
    // Authored messages use a stable API prefix. The shared logger preserves error severity
    // and immediate flushing in both build profiles, independently of renderer diagnostics.
    WallpaperLogger()->error("ERROR SceneScript error: {}", message);
    return JS_UNDEFINED;
}

JSValue NativeGetLayerProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_UNDEFINED;

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_UNDEFINED;

    std::string property_name;
    if (! ReadJSString(context, argv[1], &property_name)) return JS_UNDEFINED;

    if (const auto original_value = ReadOriginalLayerPropertyValue(opaque, node_id, property_name);
        original_value.has_value()) {
        // originalOrigin must be read before the generic layer fallback because it is a virtual
        // Wallpaper Engine API member backed by the initial authored layer JSON, not by mutable
        // SceneNode transform fields.
        const auto script_value = original_value->toScriptValue();
        return script_value.has_value() ? ScriptValueToJS(context, *script_value) : JS_UNDEFINED;
    }

    if (const auto sound_handle = FindSoundHandleByLayerId(opaque, node_id);
        sound_handle.has_value()) {
        if (property_name == "name") {
            // Enumeration returns distinct owners even when sound layers share a name. The name
            // lookup index selects one owner for getLayer(name), so reversing that index loses
            // later same-named layers. A sound handle belongs to an existing SceneObject; read
            // the selected object's name field directly.
            const auto& name = opaque->scene->FindSceneObject(node_id)->Name();
            return JS_NewStringLen(context, name.data(), name.size());
        }
        if (property_name == "volume") {
            return JS_NewFloat64(context, opaque->scene->soundManager->StreamVolume(*sound_handle));
        }
        return JS_UNDEFINED;
    }

    if (const auto text_value = ReadTextLayerPropertyValue(opaque, node_id, property_name);
        text_value.has_value()) {
        const auto script_value =
            ToScriptFacingLayerPropertyValue(property_name, *text_value).toScriptValue();
        return script_value.has_value() ? ScriptValueToJS(context, *script_value) : JS_UNDEFINED;
    }

    // Direct instance reads include the parsed multiplier. Keep property-script
    // initialization on ReadRegistrationValue so init(value) retains its authored base.
    if (IsParticleRateProperty(property_name)) {
        for (const auto* subsystem : opaque->scene->GetLayerRuntimeParticleSubsystems(node_id)) {
            if (subsystem != nullptr) return JS_NewFloat64(context, subsystem->Rate());
        }
    }
    const auto value = ReadLayerPropertyValue(opaque, node_id, property_name);
    if (! value.has_value()) return JS_UNDEFINED;
    const auto script_value = ToScriptFacingLayerPropertyValue(property_name, *value).toScriptValue();
    return script_value.has_value() ? ScriptValueToJS(context, *script_value) : JS_UNDEFINED;
}

JSValue ApplyTextLayerDepthTest(JSContext* context, WPSceneScriptHost::Opaque* opaque,
                                int32_t layer_id, JSValueConst value) {
    if (JS_IsNull(value) || JS_IsUndefined(value)) return JS_TRUE;

    // Enum assignment uses explicit JavaScript ToString, including user conversion hooks and
    // their original exceptions. Convert to a JS string before using the C-string helper so
    // an Error object's throwing conversion is not consumed as diagnostic exception text.
    JSValue string_value = JS_ToString(context, value);
    if (JS_IsException(string_value)) return JS_EXCEPTION;
    std::string spelling;
    const bool converted = ReadJSString(context, string_value, &spelling);
    JS_FreeValue(context, string_value);
    if (! converted) return JS_EXCEPTION;

    // The live transport ends at the first NUL; ReadJSString deliberately copies that span.
    // Normalize before comparing so unknown/equivalent spellings do not rebuild the graph.
    const WPDynamicValue next(std::string(spelling == "enabled" ? "enabled" : "disabled"));
    // Conversion can rename the owner, create other layers, or re-enter this setter. Resolve
    // the same stable layer ID again rather than retaining a text-state pointer across hooks,
    // and compare against the state left by those hooks before applying the outer write.
    const auto current = ReadTextLayerPropertyValue(opaque, layer_id, "depthtest");
    if (! current.has_value()) return JS_FALSE;
    const bool changed = ! current->equals(next);
    if (changed && ! ApplyTextLayerPropertyValue(opaque, layer_id, "depthtest", next)) {
        return JS_FALSE;
    }
    if (wallpaper::diagnostics::Options().trace_text_depth) {
        LOG_INFO("SceneTextDepthApply: layer=%d previous=%s value=%s changed=%s topology-dirty=%s",
                 layer_id, current->describe().c_str(), next.describe().c_str(),
                 changed ? "true" : "false",
                 opaque->scene->renderGraphTopologyDirty ? "true" : "false");
    }
    return JS_TRUE;
}

JSValue NativeSetLayerProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 3) return JS_FALSE;

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_FALSE;

    std::string property_name;
    if (! ReadJSString(context, argv[1], &property_name)) return JS_FALSE;

    if (const auto sound_handle = FindSoundHandleByLayerId(opaque, node_id);
        sound_handle.has_value()) {
        if (property_name == "volume") {
            double volume = 0.0;
            if (JS_ToFloat64(context, &volume, argv[2]) != 0) return JS_FALSE;
            return JS_NewBool(context,
                              opaque->scene->soundManager->SetStreamVolume(
                                  *sound_handle, static_cast<float>(volume)));
        }
        return JS_FALSE;
    }

    if (FindTextLayerById(opaque, node_id) != nullptr && HasTextLayerProperty(property_name)) {
        // Keep this enum on text owners. Adding it to the shared layer type table would also
        // advertise it on image, shape and generic owners that have no such layer property.
        if (property_name == "depthtest") {
            return ApplyTextLayerDepthTest(context, opaque, node_id, argv[2]);
        }
        const auto hint = LayerValueType(property_name);
        if (! hint.supported) return JS_FALSE;
        const auto value = ReadDynamicValueFromJS(context, argv[2], hint.type);
        if (! value.has_value()) return JS_FALSE;
        const auto runtime_value = FromScriptFacingLayerPropertyValue(property_name, *value);
        if (const auto current = ReadTextLayerPropertyValue(opaque, node_id, property_name);
            current.has_value() && current->equals(runtime_value)) {
            // Per-frame authored scripts frequently assign the same visible/origin/text value back
            // to a layer. Treat identical writes as successful no-ops so those scripts do not force
            // transform, material, or bridge-resource work when the visual state is already
            // current.
            return JS_TRUE;
        }
        return JS_NewBool(context,
                          ApplyTextLayerPropertyValue(
                              opaque, node_id, property_name, runtime_value));
    }

    auto hint = LayerValueType(property_name);
    if (! hint.supported) return JS_FALSE;
    if (IsParticleSizeProperty(property_name) &&
        !opaque->scene->GetLayerRuntimeParticleSubsystems(node_id).empty()) {
        hint.type = WPDynamicValue::Type::Float;
    }

    const auto value = ReadDynamicValueFromJS(context, argv[2], hint.type);
    if (! value.has_value()) return JS_FALSE;
    const auto runtime_value = FromScriptFacingLayerPropertyValue(property_name, *value);
    if (const auto current = ReadLayerPropertyValue(opaque, node_id, property_name);
        current.has_value() && current->equals(runtime_value)) {
        // Scene.on('update') scripts often drive layer visibility by assigning true/false every
        // frame. Returning early here preserves the Wallpaper Engine script contract while keeping
        // unchanged layers off the render-graph dirtiness path.
        return JS_TRUE;
    }

    return JS_NewBool(context, ApplyLayerPropertyValue(opaque, node_id, property_name, runtime_value));
}

int32_t ResolveLayerEffectIndex(JSContext* context, SceneImageEffectLayer* effects,
                               JSValueConst selector) {
    if (effects == nullptr) return -1;

    if (JS_IsString(selector)) {
        std::string name;
        if (! ReadJSString(context, selector, &name) || name.empty()) return -1;

        // Names identify scene instances, including hidden effects. Search from the end so
        // duplicate names select the last authored instance. Numeric strings stay names, and
        // the shared string reader preserves the layer API's NUL-terminated lookup boundary.
        for (std::size_t end = effects->EffectCount(); end > 0; --end) {
            if (effects->GetEffect(end - 1)->EffectName() == name) {
                return static_cast<int32_t>(end - 1);
            }
        }
        return -1;
    }

    // Only an exact Int32 Number can address an index. In particular, reject negative zero
    // and fractional/out-of-range values before narrowing, and never invoke conversion
    // hooks on objects, boxed primitives, or other unsupported argument types.
    if (! JS_IsNumber(selector)) return -1;
    double index = 0.0;
    if (JS_ToFloat64(context, &index, selector) != 0 || ! std::isfinite(index) ||
        index < 0.0 || index > std::numeric_limits<int32_t>::max() ||
        std::trunc(index) != index || (index == 0.0 && std::signbit(index))) {
        return -1;
    }
    const auto position = static_cast<int32_t>(index);
    return static_cast<std::size_t>(position) < effects->EffectCount() ? position : -1;
}

JSValue NativeHasEffect(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 2) return JS_FALSE;

    int32_t layer_id     = 0;
    int32_t effect_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 || effect_index < 0) {
        return JS_FALSE;
    }

    return JS_NewBool(
        context,
        opaque->scene->FindImageEffect(layer_id, static_cast<uint32_t>(effect_index)) != nullptr);
}

JSValue NativeHasEffectMember(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 3) return JS_FALSE;

    int32_t layer_id     = 0;
    int32_t effect_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 || effect_index < 0) {
        return JS_FALSE;
    }

    std::string member_name;
    if (! ReadJSString(context, argv[2], &member_name)) return JS_FALSE;
    return JS_NewBool(
        context,
        opaque->scene->FindImageEffect(layer_id, static_cast<uint32_t>(effect_index)) != nullptr &&
            (EffectValueType(member_name).supported || member_name == "getAnimation" ||
             member_name == "getMaterial" || member_name == "getMaterialCount" ||
             member_name == "executeMaterialFunction"));
}

JSValue NativeGetEffectProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 3) return JS_UNDEFINED;

    int32_t layer_id     = 0;
    int32_t effect_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 || effect_index < 0) {
        return JS_UNDEFINED;
    }

    std::string property_name;
    if (! ReadJSString(context, argv[2], &property_name)) return JS_UNDEFINED;
    const auto* effect =
        opaque->scene->FindImageEffect(layer_id, static_cast<uint32_t>(effect_index));
    if (effect == nullptr) return JS_UNDEFINED;
    if (property_name == "visible") return JS_NewBool(context, effect->LocalVisible());
    if (property_name == "name") {
        return JS_NewStringLen(context, effect->EffectName().data(), effect->EffectName().size());
    }
    return JS_UNDEFINED;
}

JSValue NativeSetEffectProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 4) return JS_FALSE;

    int32_t layer_id     = 0;
    int32_t effect_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 || effect_index < 0) {
        return JS_FALSE;
    }

    std::string property_name;
    if (! ReadJSString(context, argv[2], &property_name)) return JS_FALSE;
    const auto hint = EffectValueType(property_name);
    if (! hint.supported) return JS_FALSE;

    if (property_name == "name") {
        if (JS_IsNull(argv[3]) || JS_IsUndefined(argv[3])) return JS_TRUE;
        std::string name;
        if (!ReadJSScalarString(context, argv[3], &name)) return JS_EXCEPTION;
        // Conversion hooks can re-enter scene APIs. Resolve the effect through its owner only
        // after conversion, and rename that retained instance without dirtying draw topology.
        const WPSceneScriptRegistration registration {
            .object_id = layer_id,
            .property_name = "name",
            .target_kind = WPSceneScriptTargetKind::Effect,
            .target_index = static_cast<uint32_t>(effect_index),
        };
        return JS_NewBool(context, ApplyEffectPropertyValue(opaque, registration,
                                                            WPDynamicValue(std::move(name))));
    }

    const auto value = ReadDynamicValueFromJS(context, argv[3], hint.type);
    if (! value.has_value()) return JS_FALSE;

    bool visible = false;
    if (! value->tryGet(&visible)) return JS_FALSE;
    const bool applied = opaque->scene->SetEffectLocalVisibility(
        layer_id, static_cast<uint32_t>(effect_index), visible);
    if (applied) {
        LOG_INFO(
            "SceneVisibilityEffectApply: layer=%d effect-index=%d visible=%s topology-dirty=%s",
            layer_id,
            effect_index,
            visible ? "true" : "false",
            opaque->scene->renderGraphTopologyDirty ? "true" : "false");
    }
    return JS_NewBool(context, applied);
}

std::optional<ShaderValue> ReadEffectMaterialArgument(JSContext* context, JSValueConst value) {
    // Method arguments are classified before any destination descriptor is visited. Numeric
    // inputs narrow to float storage, preserving negative zero and nonfinite values. Objects
    // take the two-component argument form even when they also expose z/w; their components
    // admit Numbers only, so arrays, missing fields and conversion-hook objects supply zero.
    if (JS_IsNumber(value)) {
        double number = 0.0;
        if (JS_ToFloat64(context, &number, value) != 0) return std::nullopt;
        return ShaderValue(static_cast<float>(number));
    }
    if (!JS_IsObject(value)) return ShaderValue(0.0f);

    constexpr std::array<const char*, 2> names { "x", "y" };
    std::array<float, 2> components {};
    for (size_t index = 0; index < names.size(); ++index) {
        // Each property read can run script and mutate the next component or the scene. Read
        // x before y exactly once, finish conversion before resolving any material, and retain
        // a pending exception without performing a partial set of material writes.
        JSValue component = JS_GetPropertyStr(context, value, names[index]);
        if (JS_IsException(component)) return std::nullopt;
        if (JS_IsNumber(component)) {
            double number = 0.0;
            const int result = JS_ToFloat64(context, &number, component);
            JS_FreeValue(context, component);
            if (result != 0) return std::nullopt;
            components[index] = static_cast<float>(number);
        } else {
            JS_FreeValue(context, component);
        }
    }
    return ShaderValue(components);
}

void ApplyEffectMaterialArgument(WPSceneScriptHost::Opaque* opaque, int32_t layer_id,
                                  uint32_t effect_index, const std::string& property_name,
                                  const ShaderValue& argument) {
    auto* effect = opaque->scene->FindImageEffect(layer_id, effect_index);
    if (effect == nullptr) return;

    // Bulk lookup gives static raster descriptors priority over shader aliases. Those controls
    // are strings, so this numeric/vector method cannot write them, including a same-name
    // shader property that is exposed by an ordinary material object's accessor.
    if (std::any_of(std::begin(kEffectMaterialRasterProperties),
                    std::end(kEffectMaterialRasterProperties),
                    [&](std::string_view name) { return name == property_name; })) return;

    size_t material_index = 0;
    for (auto& effect_node : effect->nodes) {
        auto* node = effect_node.sceneNode.get();
        if (node == nullptr || node->Mesh() == nullptr || node->Mesh()->Material() == nullptr)
            continue;
        auto& material = *node->Mesh()->Material();
        const size_t index = material_index++;
        std::string uniform_name;
        const auto* current = FindRuntimeMaterialUniformValue(material, property_name, &uniform_name);
        if (current == nullptr || current->size() != argument.size()) continue;

        // Every matching pass consumes the same converted argument. Descriptor units apply to
        // each scalar separately; vector widths must match and are never broadcast or resized.
        // Keep the value on the retained material so hidden owners and text relayout consume
        // the same write without changing pass topology or script registration.
        ShaderValue stored = argument;
        const bool angular = MaterialScalarUsesDegrees(material, uniform_name, stored);
        if (angular) stored[0] *= std::numbers::pi_v<float> / 180.0f;
        material.customShader.constValues[uniform_name] = stored;

        std::ostringstream description;
        description << std::setprecision(std::numeric_limits<float>::max_digits10) << '[';
        for (size_t component = 0; component < stored.size(); ++component) {
            if (component != 0) description << ',';
            description << stored[component];
        }
        description << ']';
        LOG_INFO("SceneEffectMaterialBulkApply: layer=%d effect-index=%u effect-id=%d "
                 "material-index=%zu material='%s' property='%s' uniform='%s' angular=%s value=%s",
                 layer_id, effect_index, effect->EffectId(), index, material.name.c_str(),
                 property_name.c_str(), uniform_name.c_str(), angular ? "true" : "false",
                 description.str().c_str());
    }
}

JSValue NativeEffectCall(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 3) return JS_UNDEFINED;

    int32_t layer_id = 0;
    int32_t effect_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 || effect_index < 0) {
        return JS_UNDEFINED;
    }
    std::string method;
    if (!ReadJSString(context, argv[2], &method)) return JS_EXCEPTION;
    if (method == "setMaterialProperty") {
        const JSValueConst name = argc > 3 ? argv[3] : JS_UNDEFINED;
        std::string property_name;
        if (JS_IsString(name) && !ReadJSString(context, name, &property_name)) return JS_EXCEPTION;
        const auto value = ReadEffectMaterialArgument(context, argc > 4 ? argv[4] : JS_UNDEFINED);
        if (!value.has_value()) return JS_EXCEPTION;
        // Component getters may re-enter scene APIs. Resolve the owner only after all reads,
        // and keep this method's void result even when no material descriptor accepts a write.
        ApplyEffectMaterialArgument(opaque, layer_id, static_cast<uint32_t>(effect_index),
                                    property_name, *value);
        return JS_UNDEFINED;
    }
    auto* effect = opaque->scene->FindImageEffect(layer_id, static_cast<uint32_t>(effect_index));
    if (effect == nullptr) return JS_UNDEFINED;
    if (method == "executeMaterialFunction") {
        // Only primitive strings select a function. Rejected argument kinds do not invoke
        // conversion hooks, and missing/unknown names retain the method's void result.
        const JSValueConst argument = argc > 3 ? argv[3] : JS_UNDEFINED;
        std::string name;
        if (JS_IsString(argument) && !ReadJSString(context, argument, &name)) return JS_EXCEPTION;
        effect->ExecuteMaterialFunction(*opaque->scene, name);
        return JS_UNDEFINED;
    }
    if (method == "getMaterialCount") {
        return JS_NewInt32(context, static_cast<int32_t>(effect->MaterialRecordCount()));
    }
    if (method != "getMaterial") return JS_UNDEFINED;

    const JSValueConst selector = argc > 3 ? argv[3] : JS_UNDEFINED;
    if (JS_IsString(selector)) {
        std::string name;
        if (!ReadJSString(context, selector, &name)) return JS_EXCEPTION;
        return JS_NewInt32(context, effect->ResolveMaterialName(name));
    }
    if (JS_IsNumber(selector)) {
        double number = 0.0;
        if (JS_ToFloat64(context, &number, selector) != 0) return JS_EXCEPTION;
        if (std::isfinite(number) && number >= std::numeric_limits<int32_t>::min() &&
            number <= std::numeric_limits<int32_t>::max() && std::trunc(number) == number &&
            !(number == 0.0 && std::signbit(number))) {
            return JS_NewInt32(context, effect->ResolveMaterialRecord(static_cast<int32_t>(number)));
        }
    }
    // Unsupported types and non-Int32 Numbers select the empty resource name. They must not
    // enter ToInt32/ToString: user conversion hooks are unrelated to this method's selector.
    return JS_NewInt32(context, effect->ResolveMaterialName({}));
}

JSValue NativeHasEffectMaterial(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 3) return JS_FALSE;

    int32_t layer_id       = 0;
    int32_t effect_index   = 0;
    int32_t material_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 ||
        JS_ToInt32(context, &material_index, argv[2]) != 0 || effect_index < 0 ||
        material_index < 0) {
        return JS_FALSE;
    }

    const auto target = FindEffectMaterialTarget(opaque,
                                                 layer_id,
                                                 static_cast<uint32_t>(effect_index),
                                                 static_cast<uint32_t>(material_index));
    return JS_NewBool(context, target.has_value());
}

JSValue MaterialPropertyNames(JSContext* context, const SceneMaterial& material) {
    JSValue names = JS_NewArray(context);
    // Membership comes from the same compiled aliases and retained value storage used by
    // has/get/set. Raw shader symbols, inactive declarations and unrelated defaults must not
    // become own properties merely because a script enumerates the material. Static and
    // shader descriptors share one namespace; constructing the script object's own slots
    // coalesces collisions while its live value lookup retains the shader alias's precedence.
    uint32_t index = 0;
    const auto append = [&](std::string_view name) {
        JS_SetPropertyUint32(context, names, index++, JS_NewStringLen(context, name.data(), name.size()));
    };
    for (const auto name : kEffectMaterialRasterProperties) append(name);
    for (const auto& [name, uniform_name] : material.uniformAliases) {
        if (FindMaterialUniformValue(material, uniform_name) != nullptr) append(name);
    }
    return names;
}


JSValue ReadMaterialProperty(JSContext* context, const SceneMaterial& material,
                             const std::string& property_name) {
    std::string uniform_name;
    const auto* uniform =
        FindRuntimeMaterialUniformValue(material, property_name, &uniform_name);
    // A selected shader descriptor is installed after static material descriptors, so its
    // literal name replaces a same-named static accessor in the JavaScript object.
    if (uniform != nullptr) {
        if (MaterialScalarUsesDegrees(material, uniform_name, *uniform)) {
            // Scalar angle storage remains in radians for every shader consumer. Convert only
            // the published read, rounding the scale once from double precision and performing
            // the multiplication in float before promoting the result to a script Number.
            constexpr float radians_to_degrees = static_cast<float>(180.0 / std::numbers::pi_v<double>);
            const float degrees = (*uniform)[0] * radians_to_degrees;
            return JS_NewFloat64(context, static_cast<double>(degrees));
        }
        return ShaderUniformValueToJS(context, *uniform);
    }
    if (property_name == "blending") {
        return JS_NewString(context, MaterialBlendingName(material.blenmode).data());
    }
    if (property_name == "cullmode") {
        return JS_NewString(context, MaterialCullModeName(material.cullMode).data());
    }
    if (property_name == "alphawriting") {
        return JS_NewString(context, MaterialAlphaWritingName(material.alphaWriting).data());
    }
    if (property_name == "depthtest" || property_name == "depthwrite") {
        const bool enabled = property_name == "depthtest"
            ? material.depthTest : material.depthWrite;
        return JS_NewString(context, MaterialEnumName(enabled, kMaterialDepthModes).data());
    }
    return JS_UNDEFINED;
}


JSValue WriteMaterialProperty(JSContext* context, WPSceneScriptHost::Opaque* opaque,
                              const MaterialPropertyTarget& target,
                              const std::string& property_name, JSValueConst js_value) {
    const int32_t layer_id = target.layer_id;
    const int32_t effect_index = target.effect_index;
    const int32_t material_index = target.material_index;
    std::string       uniform_name;
    const auto* const current_uniform =
        FindRuntimeMaterialUniformValue(*target.material, property_name, &uniform_name);
    if (current_uniform == nullptr && property_name == "blending") {
        return ApplyMaterialRasterEnum(context, js_value, target.node->Mesh()->SharedMaterial(),
                                       *opaque->scene, layer_id, effect_index, material_index,
                                       kMaterialBlendingModes, &SceneMaterial::blenmode,
                                       "SceneEffectMaterialBlendApply");
    }
    if (current_uniform == nullptr && property_name == "cullmode") {
        return ApplyMaterialRasterEnum(context, js_value, target.node->Mesh()->SharedMaterial(),
                                       *opaque->scene, layer_id, effect_index, material_index,
                                       kMaterialCullModes, &SceneMaterial::cullMode,
                                       "SceneEffectMaterialCullApply");
    }
    if (current_uniform == nullptr && property_name == "alphawriting") {
        return ApplyMaterialRasterEnum(context, js_value, target.node->Mesh()->SharedMaterial(),
                                       *opaque->scene, layer_id, effect_index, material_index,
                                       kMaterialAlphaWritingModes, &SceneMaterial::alphaWriting,
                                       "SceneEffectMaterialAlphaApply");
    }
    if (current_uniform == nullptr &&
        (property_name == "depthtest" || property_name == "depthwrite")) {
        return ApplyMaterialRasterEnum(context, js_value, target.node->Mesh()->SharedMaterial(),
                                       *opaque->scene, layer_id, effect_index, material_index,
                                       kMaterialDepthModes,
                                       property_name == "depthtest" ? &SceneMaterial::depthTest
                                                                    : &SceneMaterial::depthWrite,
                                       property_name == "depthtest" ? "SceneEffectMaterialDepthTestApply"
                                                                    : "SceneEffectMaterialDepthWriteApply");
    }
    if (current_uniform == nullptr) {
        LOG_ERROR("SceneEffectMaterialUniformApply: layer=%d effect-index=%d material-index=%d "
                  "material='%s' property='%s' unresolved uniform='%s'",
                  layer_id,
                  effect_index,
                  material_index,
                  target.material->name.c_str(),
                  property_name.c_str(),
                  uniform_name.c_str());
        return JS_FALSE;
    }

    // Null and undefined leave numeric material properties unchanged. Shared script state can
    // still be unset during an initial property callback; these values must neither become zero
    // nor enter scalar/component conversion. Keep the same rule for handles and script owners.
    if (JS_IsNull(js_value) || JS_IsUndefined(js_value)) {
        if (wallpaper::diagnostics::Options().trace_material_types) {
            LOG_INFO("SceneMaterialUniformNoop: layer=%d property='%s' uniform='%s' "
                     "value-type=%s reason=nullish-value",
                     layer_id, property_name.c_str(), uniform_name.c_str(),
                     JS_IsUndefined(js_value) ? "undefined" : "null");
        }
        return JS_TRUE;
    }

    const auto value =
        ReadDynamicValueFromJS(context, js_value, RuntimeDynamicTypeForShaderValue(*current_uniform));
    if (! value.has_value()) {
        LOG_ERROR("SceneEffectMaterialUniformApply: layer=%d effect-index=%d material-index=%d "
                  "material='%s' property='%s' uniform='%s' invalid JS value",
                  layer_id,
                  effect_index,
                  material_index,
                  target.material->name.c_str(),
                  property_name.c_str(),
                  uniform_name.c_str());
        return JS_FALSE;
    }

    auto shader_value = value->toShaderValue();
    if (! shader_value.has_value()) {
        LOG_ERROR("SceneEffectMaterialUniformApply: layer=%d effect-index=%d material-index=%d "
                  "material='%s' property='%s' uniform='%s' invalid value %s",
                  layer_id,
                  effect_index,
                  material_index,
                  target.material->name.c_str(),
                  property_name.c_str(),
                  uniform_name.c_str(),
                  value->describe().c_str());
        return JS_FALSE;
    }

    // Public scalar angle writes use degrees, including values read back from this property.
    // Narrow through the existing conversion first, then scale in float so round trips and
    // direct assignments retain radian storage without changing any shader's input units.
    const bool angular = MaterialScalarUsesDegrees(*target.material, uniform_name, *shader_value);
    if (angular) (*shader_value)[0] *= std::numbers::pi_v<float> / 180.0f;
    const std::string stored_description =
        angular ? WPDynamicValue((*shader_value)[0]).describe() : value->describe();

    // Material passes read the retained constants while drawing. Resolve the public alias once
    // and update that same material without rebuilding cameras or changing owner visibility.
    target.material->customShader.constValues[uniform_name] = *shader_value;
    LOG_INFO("SceneEffectMaterialUniformApply: layer=%d effect-index=%d effect-id=%d effect='%s' "
             "material-index=%d material='%s' property='%s' uniform='%s' value=%s",
             layer_id,
             effect_index,
             target.effect != nullptr ? target.effect->EffectId() : 0,
             target.effect != nullptr ? target.effect->EffectName().c_str() : "",
             material_index,
             target.material->name.c_str(),
             property_name.c_str(),
             uniform_name.c_str(),
             stored_description.c_str());
    return JS_TRUE;
}


JSValue
NativeGetEffectMaterialPropertyNames(JSContext* context, JSValueConst, int argc,
                                     JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 3) return JS_NewArray(context);

    int32_t layer_id       = 0;
    int32_t effect_index   = 0;
    int32_t material_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 ||
        JS_ToInt32(context, &material_index, argv[2]) != 0 || effect_index < 0 ||
        material_index < 0) {
        return JS_NewArray(context);
    }

    const auto target = FindEffectMaterialTarget(opaque,
                                                 layer_id,
                                                 static_cast<uint32_t>(effect_index),
                                                 static_cast<uint32_t>(material_index));
    return target.has_value() ? MaterialPropertyNames(context, *target->material)
                              : JS_NewArray(context);
}

JSValue
NativeHasEffectMaterialMember(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 4) return JS_FALSE;

    int32_t layer_id       = 0;
    int32_t effect_index   = 0;
    int32_t material_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 ||
        JS_ToInt32(context, &material_index, argv[2]) != 0 || effect_index < 0 ||
        material_index < 0) {
        return JS_FALSE;
    }

    std::string property_name;
    if (! ReadJSString(context, argv[3], &property_name)) return JS_FALSE;

    const auto target = FindEffectMaterialTarget(opaque,
                                                 layer_id,
                                                 static_cast<uint32_t>(effect_index),
                                                 static_cast<uint32_t>(material_index));
    if (! target.has_value()) return JS_FALSE;

    // Shader descriptors and static material controls share the script property namespace.
    // Unknown names remain absent instead of silently accepting misspelled controls.
    return JS_NewBool(context,
                      FindRuntimeMaterialUniformValue(*target->material, property_name) != nullptr ||
                          std::any_of(std::begin(kEffectMaterialRasterProperties),
                                      std::end(kEffectMaterialRasterProperties),
                                      [&](std::string_view name) { return name == property_name; }));
}

JSValue
NativeGetEffectMaterialProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 4) return JS_UNDEFINED;

    int32_t layer_id       = 0;
    int32_t effect_index   = 0;
    int32_t material_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 ||
        JS_ToInt32(context, &material_index, argv[2]) != 0 || effect_index < 0 ||
        material_index < 0) {
        return JS_UNDEFINED;
    }

    std::string property_name;
    if (! ReadJSString(context, argv[3], &property_name)) return JS_UNDEFINED;

    const auto target = FindEffectMaterialTarget(opaque,
                                                 layer_id,
                                                 static_cast<uint32_t>(effect_index),
                                                 static_cast<uint32_t>(material_index));
    if (! target.has_value()) return JS_UNDEFINED;

    return ReadMaterialProperty(context, *target->material, property_name);
}

JSValue
NativeSetEffectMaterialProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 5) return JS_FALSE;

    int32_t layer_id       = 0;
    int32_t effect_index   = 0;
    int32_t material_index = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0 ||
        JS_ToInt32(context, &effect_index, argv[1]) != 0 ||
        JS_ToInt32(context, &material_index, argv[2]) != 0 || effect_index < 0 ||
        material_index < 0) {
        return JS_FALSE;
    }

    std::string property_name;
    if (! ReadJSString(context, argv[3], &property_name)) return JS_FALSE;

    const auto target = FindEffectMaterialTarget(opaque,
                                                 layer_id,
                                                 static_cast<uint32_t>(effect_index),
                                                 static_cast<uint32_t>(material_index));
    if (! target.has_value()) return JS_FALSE;

    return WriteMaterialProperty(context, opaque, *target, property_name, argv[4]);
}

JSValue NativeGetScriptMaterialPropertyNames(JSContext* context, JSValueConst, int argc,
                                            JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    uint32_t instance_id = 0;
    if (opaque == nullptr || opaque->scene == nullptr || argc < 1 ||
        JS_ToUint32(context, &instance_id, argv[0]) != 0) return JS_NewArray(context);
    const auto target = FindScriptMaterialTarget(opaque, instance_id);
    return target.has_value() ? MaterialPropertyNames(context, *target->material)
                              : JS_NewArray(context);
}

JSValue NativeGetScriptMaterialProperty(JSContext* context, JSValueConst, int argc,
                                       JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    uint32_t instance_id = 0;
    std::string property_name;
    if (opaque == nullptr || opaque->scene == nullptr || argc < 2 ||
        JS_ToUint32(context, &instance_id, argv[0]) != 0 ||
        !ReadJSString(context, argv[1], &property_name)) return JS_UNDEFINED;
    const auto target = FindScriptMaterialTarget(opaque, instance_id);
    return target.has_value() ? ReadMaterialProperty(context, *target->material, property_name)
                              : JS_UNDEFINED;
}

JSValue NativeSetScriptMaterialProperty(JSContext* context, JSValueConst, int argc,
                                       JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    uint32_t instance_id = 0;
    std::string property_name;
    if (opaque == nullptr || opaque->scene == nullptr || argc < 3 ||
        JS_ToUint32(context, &instance_id, argv[0]) != 0 ||
        !ReadJSString(context, argv[1], &property_name)) return JS_FALSE;
    const auto target = FindScriptMaterialTarget(opaque, instance_id);
    return target.has_value() ? WriteMaterialProperty(context, opaque, *target, property_name, argv[2])
                              : JS_FALSE;
}

bool IsPlaybackMethod(std::string_view member) {
    return member == "play" || member == "stop" || member == "pause" || member == "isPlaying";
}

JSValue NativeHasLayerMember(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (argc < 2) return JS_FALSE;

    int32_t node_id = 0;
    if (opaque != nullptr && JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_FALSE;

    std::string member_name;
    if (! ReadJSString(context, argv[1], &member_name)) return JS_FALSE;
    if (member_name == "perspective") {
        const auto* owner = opaque != nullptr && opaque->scene != nullptr
            ? opaque->scene->FindSceneObject(node_id) : nullptr;
        return JS_NewBool(context, owner != nullptr && owner->Kind() == SceneObjectKind::Model);
    }
    if (member_name == "originalOrigin") {
        // Report originalOrigin as a real layer API only when the layer still has an initial
        // configuration record. That keeps deleted/dynamic lookup failures observable while
        // allowing reset-position scripts to test for originalOrigin just like in Wallpaper Engine.
        return JS_NewBool(context,
                          opaque != nullptr && opaque->scene != nullptr &&
                              opaque->scene->GetLayerInitialConfigJson(node_id) != nullptr);
    }
    if (member_name == "size" || member_name == "getEffect" || member_name == "getEffectCount" ||
        member_name == "transformAttachmentToTexture") {
        return JS_NewBool(context,
                          opaque != nullptr && (FindImageLayerById(opaque, node_id) != nullptr ||
                                                FindTextLayerById(opaque, node_id) != nullptr));
    }
    if (member_name == "getAttachmentIndex" || member_name == "getAttachmentMatrix" ||
        member_name == "getAttachmentOrigin" || member_name == "getAttachmentAngles" ||
        member_name == "getBoneCount" || member_name == "getBoneIndex" ||
        member_name == "getBoneParentIndex" || member_name == "getBoneTransform" ||
        member_name == "getLocalBoneTransform" || member_name == "getLocalBoneAngles" ||
        member_name == "getLocalBoneOrigin" || member_name == "setBoneTransform" ||
        member_name == "setLocalBoneTransform" || member_name == "setLocalBoneAngles" ||
        member_name == "setLocalBoneOrigin" || member_name == "applyBonePhysicsImpulse" ||
        member_name == "resetBonePhysicsSimulation") {
        auto* node = opaque != nullptr ? FindNodeById(opaque, node_id) : nullptr;
        return JS_NewBool(context, AdvanceNodePuppetForScriptQuery(opaque, node) != nullptr);
    }
    if (member_name == "getTextureAnimation" || member_name == "getVideoTexture" ||
        member_name == "getAnimation" || member_name == "getAnimationLayerCount" ||
        member_name == "getAnimationLayer" || member_name == "getParent" ||
        member_name == "getChildren" || member_name == "rotateObjectSpace") {
        return JS_TRUE;
    }
    if (member_name == "setParent") {
        return JS_NewBool(context, opaque != nullptr && FindNodeById(opaque, node_id) != nullptr);
    }

    if (opaque != nullptr) {
        if ((member_name == "instance" || member_name == "getParticleSystem" ||
             member_name == "emitParticles" ||
             IsPlaybackMethod(member_name)) && opaque->scene != nullptr &&
            !opaque->scene->GetLayerRuntimeParticleSubsystems(node_id).empty()) {
            return JS_TRUE;
        }
        if (const auto sound_handle = FindSoundHandleByLayerId(opaque, node_id);
            sound_handle.has_value()) {
            return JS_NewBool(context,
                              member_name == "name" || member_name == "volume" ||
                                  IsPlaybackMethod(member_name));
        }
        if (FindTextLayerById(opaque, node_id) != nullptr) {
            return JS_NewBool(context,
                              HasTextLayerProperty(member_name) ||
                                  LayerValueType(member_name).supported || member_name == "name");
        }
    }

    if (member_name == "getTransformMatrix") return JS_TRUE;
    return JS_NewBool(context, LayerValueType(member_name).supported || member_name == "name");
}

JSValue NativeGetLayerRelation(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_NewInt32(context, 0);

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_NewInt32(context, 0);

    std::string relation_name;
    if (! ReadJSString(context, argv[1], &relation_name)) return JS_NewInt32(context, 0);

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr || relation_name != "parent") return JS_NewInt32(context, 0);
    if (opaque->scene == nullptr) return JS_NewInt32(context, 0);
    const auto binding = opaque->scene->GetLayerParentBinding(node_id);
    if (binding.parent_id != 0) return JS_NewInt32(context, binding.parent_id);

    // Some imported scenes preserve hierarchy in the runtime node tree without a script parent
    // binding. Fall back to that graph so getParent() can still provide a useful transform.
    if (auto* parent_node = node->Parent()) {
        const auto owner_id = FindOwningLayerId(opaque, parent_node);
        if (owner_id != 0 && owner_id != node_id) return JS_NewInt32(context, owner_id);
        const auto parent_id = FindNodeId(opaque, parent_node);
        if (parent_id != 0 && parent_id != node_id) return JS_NewInt32(context, parent_id);
    }

    return JS_NewInt32(context, 0);
}

JSValue NativeGetLayerChildren(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_NewArray(context);

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_NewArray(context);

    auto*   node  = FindNodeById(opaque, node_id);
    JSValue array = JS_NewArray(context);
    if (node == nullptr || opaque->scene == nullptr) return array;

    uint32_t index = 0;
    // Scripts address sibling roles by index. Match scene enumeration even when
    // the underlying object registry is rehashed or drawing uses proxy nodes.
    for (const auto layer_id : opaque->scene->layerOrder) {
        const auto* child = opaque->scene->FindSceneObject(layer_id);
        if (!child || child->ParentId() != node_id) continue;
        JS_SetPropertyUint32(context, array, index++, JS_NewInt32(context, layer_id));
    }
    return array;
}

JSValue NativeGetSceneLayerCount(JSContext* context, JSValueConst, int, JSValueConst*) {
    auto* opaque = GetOpaque(context);
    return JS_NewInt32(context,
                       opaque != nullptr && opaque->scene != nullptr
                           ? static_cast<int32_t>(opaque->scene->layerOrder.size())
                           : 0);
}

JSValue NativeEnumerateSceneLayers(JSContext* context, JSValueConst, int, JSValueConst*) {
    auto*   opaque = GetOpaque(context);
    JSValue array  = JS_NewArray(context);
    if (opaque == nullptr || opaque->scene == nullptr) return array;

    uint32_t index = 0;
    for (const auto layer_id : opaque->scene->layerOrder) {
        JS_SetPropertyUint32(context, array, index++, JS_NewInt32(context, layer_id));
    }
    return array;
}

JSValue NativeGetSceneProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_UNDEFINED;

    std::string property_name;
    if (! ReadJSString(context, argv[0], &property_name)) return JS_UNDEFINED;

    const auto value = ReadScenePropertyValue(opaque, property_name);
    if (! value.has_value()) return JS_UNDEFINED;
    const auto script_value = value->toScriptValue();
    return script_value.has_value() ? ScriptValueToJS(context, *script_value) : JS_UNDEFINED;
}

JSValue NativeSetSceneProperty(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_FALSE;

    std::string property_name;
    if (! ReadJSString(context, argv[0], &property_name)) return JS_FALSE;

    const auto hint = SceneValueType(property_name);
    if (! hint.supported) return JS_FALSE;

    const auto value = ReadDynamicValueFromJS(context, argv[1], hint.type);
    if (! value.has_value()) return JS_FALSE;

    return JS_NewBool(context, ApplyScenePropertyValue(opaque, property_name, *value));
}

JSValue NativeHasSceneMember(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    if (argc < 1) return JS_FALSE;

    std::string property_name;
    if (! ReadJSString(context, argv[0], &property_name)) return JS_FALSE;
    return JS_NewBool(context, SceneValueType(property_name).supported);
}

JSValue NativeGetSceneLayer(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 1) return JS_NewInt32(context, 0);

    int32_t index = 0;
    if (JS_IsNumber(argv[0]) && JS_ToInt32(context, &index, argv[0]) == 0) {
        if (index >= 0 && static_cast<size_t>(index) < opaque->scene->layerOrder.size()) {
            return JS_NewInt32(context, opaque->scene->layerOrder[static_cast<size_t>(index)]);
        }
    }

    std::string layer_name;
    if (! ReadJSString(context, argv[0], &layer_name)) return JS_NewInt32(context, 0);

    auto it = opaque->scene->layerNameToId.find(layer_name);
    return JS_NewInt32(context, it == opaque->scene->layerNameToId.end() ? 0 : it->second);
}

JSValue NativeGetSceneLayerIndex(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 1) return JS_NewInt32(context, -1);

    const auto resolved_layer = ResolveLayerReference(context, opaque, argv[0]);
    if (! resolved_layer.has_value()) return JS_NewInt32(context, -1);
    const int32_t layer_id = *resolved_layer;

    const auto it =
        std::find(opaque->scene->layerOrder.begin(), opaque->scene->layerOrder.end(), layer_id);
    if (it == opaque->scene->layerOrder.end()) return JS_NewInt32(context, -1);
    return JS_NewInt32(context,
                       static_cast<int32_t>(std::distance(opaque->scene->layerOrder.begin(), it)));
}

JSValue NativeGetInitialSceneLayerConfig(JSContext* context, JSValueConst, int argc,
                                         JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 1) return JS_NULL;

    const auto resolved_layer = ResolveLayerReference(context, opaque, argv[0]);
    if (! resolved_layer.has_value()) return JS_NULL;
    const int32_t layer_id = *resolved_layer;

    const auto* initial_config = opaque->scene->GetLayerInitialConfigJson(layer_id);
    if (initial_config == nullptr) return JS_NULL;
    return ParseJsonToJS(context, *initial_config);
}

JSValue NativeDestroySceneLayer(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_FALSE;

    const auto resolved_layer = ResolveLayerReference(context, opaque, argv[0]);
    if (! resolved_layer.has_value()) return JS_FALSE;

    const int32_t layer_id = *resolved_layer;
    if (std::find(opaque->pending_destroy_layer_ids.begin(),
                  opaque->pending_destroy_layer_ids.end(),
                  layer_id) == opaque->pending_destroy_layer_ids.end()) {
        opaque->pending_destroy_layer_ids.push_back(layer_id);
    }
    return JS_TRUE;
}

JSValue NativeCreateSceneLayer(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 1) return JS_NewInt32(context, 0);

    nlohmann::json normalized_json;
    std::string workshop_id;
    if (argc > 1 && ! ReadJSString(context, argv[1], &workshop_id)) {
        return JS_NewInt32(context, 0);
    }
    if (JS_IsString(argv[0])) {
        std::string text;
        if (! ReadJSString(context, argv[0], &text)) return JS_NewInt32(context, 0);
        auto config = ParseCreateLayerStringConfig(opaque->scene, text, workshop_id);
        if (! config.has_value()) return JS_NewInt32(context, 0);
        normalized_json = std::move(*config);
    } else {
        auto create_layer_json = JsonFromJS(context, argv[0]);
        if (! create_layer_json.has_value()) return JS_NewInt32(context, 0);
        if (IsAssetHandleJson(*create_layer_json)) {
            auto config = MaterializeAssetHandleConfig(opaque->scene, *create_layer_json);
            if (! config.has_value()) return JS_NewInt32(context, 0);
            normalized_json = std::move(*config);
        } else if (create_layer_json->is_object()) {
            normalized_json =
                NormalizeCreateLayerJson(opaque->scene, *create_layer_json, workshop_id);
        } else {
            return JS_NewInt32(context, 0);
        }
    }

    if (normalized_json.contains("parent")) {
        if (normalized_json.at("parent").is_string()) {
            const auto layer_name = normalized_json.at("parent").get<std::string>();
            auto       layer_it   = opaque->scene->layerNameToId.find(layer_name);
            if (layer_it != opaque->scene->layerNameToId.end()) {
                normalized_json["parent"] = layer_it->second;
            }
        } else if (normalized_json.at("parent").is_number_integer()) {
            const int32_t parent_id = normalized_json.at("parent").get<int32_t>();
            if (! opaque->scene->HasLayerNodeSlot(parent_id)) {
                normalized_json["parent"] = 0;
            }
        }
    }

    std::vector<WPSceneScriptRegistration> binding_registrations;
    std::vector<WPSceneScriptRegistration> property_animation_registrations;
    std::vector<WPSceneScriptRegistration> script_registrations;
    int32_t                                layer_id { 0 };
    if (! CreateDynamicSceneLayer(*opaque->scene,
                                  normalized_json,
                                  &opaque->user_properties,
                                  &binding_registrations,
                                  &script_registrations,
                                  &property_animation_registrations,
                                  nullptr,
                                  &layer_id)) {
        return JS_NewInt32(context, 0);
    }

    if (opaque->scene->scriptHost) {
        // These registrations resolve the new owner's bindings and initialize its scripts.
        // Keep global user-property dispatch in scene bootstrap and actual property messages:
        // replaying it here would reset unrelated live values, send empty callbacks to existing
        // scripts, and overwrite the new script's authored options and init result before the
        // caller receives its layer. Nested creation follows the same registration boundary.
        for (const auto& registration : binding_registrations) {
            opaque->scene->scriptHost->RegisterPropertyBinding(registration);
        }
        for (const auto& registration : property_animation_registrations) {
            opaque->scene->scriptHost->RegisterPropertyAnimation(registration);
        }
        for (const auto& registration : script_registrations) {
            opaque->scene->scriptHost->RegisterPropertyScript(registration);
        }
    }
    opaque->scene->MarkRenderGraphTopologyDirty();
    ResortLayerTree(opaque->scene->sceneGraph.get(), opaque);

    return JS_NewInt32(context, layer_id);
}

JSValue NativeSortSceneLayer(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 2) return JS_FALSE;

    const auto resolved_layer = ResolveLayerReference(context, opaque, argv[0]);
    if (! resolved_layer.has_value()) return JS_FALSE;

    int32_t target_index = 0;
    if (JS_ToInt32(context, &target_index, argv[1]) != 0) return JS_FALSE;

    auto& layer_order = opaque->scene->layerOrder;
    auto  current_it  = std::find(layer_order.begin(), layer_order.end(), *resolved_layer);
    if (current_it == layer_order.end()) return JS_FALSE;

    const int32_t layer_id = *resolved_layer;
    layer_order.erase(current_it);
    target_index = std::clamp(target_index, 0, static_cast<int32_t>(layer_order.size()));
    layer_order.insert(layer_order.begin() + target_index, layer_id);
    opaque->scene->MarkRenderGraphTopologyDirty();
    ResortLayerTree(opaque->scene->sceneGraph.get(), opaque);
    return JS_TRUE;
}

JSValue NativeResolveSceneAnimation(JSContext* context, JSValueConst, int argc,
                                    JSValueConst* argv) {
    const auto* opaque = GetOpaque(context);
    std::string name;
    if (opaque == nullptr || argc < 1 || !JS_IsString(argv[0]) ||
        !ReadJSString(context, argv[0], &name) || name.empty())
        return JS_NewInt32(context, 0);

    // Consult the live registrations on every lookup. Runtime-created layers
    // can be destroyed between two callbacks in the same frame.
    for (const auto& animation : opaque->property_animations) {
        if (MatchesAnimationName(animation.registration, name))
            return JS_NewInt32(context, static_cast<int32_t>(animation.animation_id));
    }
    return JS_NewInt32(context, 0);
}

JSValue NativeResolveLayerAnimation(JSContext* context, JSValueConst, int argc,
                                    JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_NewInt32(context, 0);

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_NewInt32(context, 0);

    std::string property_name;
    if (! JS_IsString(argv[1]) || ! ReadJSString(context, argv[1], &property_name) ||
        property_name.empty())
        return JS_NewInt32(context, 0);

    if (argc >= 3) {
        // A proxy obtained from another layer has no script instance of its own. Match both
        // parts of its owner identity before looking up a property name or timeline alias.
        uint32_t index = 0;
        if (JS_ToUint32(context, &index, argv[2]) != 0) return JS_EXCEPTION;
        for (const auto& animation : opaque->property_animations) {
            const auto& target = animation.registration;
            if (target.object_id == node_id &&
                target.target_kind == WPSceneScriptTargetKind::AnimationLayer &&
                target.target_index == index && MatchesAnimationName(target, property_name)) {
                return JS_NewInt32(context, static_cast<int32_t>(animation.animation_id));
            }
        }
        return JS_NewInt32(context, 0);
    }

    auto* animation = FindPropertyAnimation(opaque, node_id, std::string_view(property_name));
    return JS_NewInt32(context,
                       animation != nullptr ? static_cast<int32_t>(animation->animation_id) : 0);
}

JSValue NativeResolvePropertyAnimation(JSContext* context, JSValueConst, int argc,
                                       JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_NewInt32(context, 0);

    int32_t instance_id = 0;
    if (JS_ToInt32(context, &instance_id, argv[0]) != 0) return JS_NewInt32(context, 0);

    std::optional<std::string> property_name;
    if (argc >= 2 && ! JS_IsUndefined(argv[1]) && ! JS_IsNull(argv[1])) {
        std::string name;
        if (! ReadJSString(context, argv[1], &name)) return JS_NewInt32(context, 0);
        property_name = std::move(name);
    }

    auto* animation =
        FindPropertyAnimation(opaque, static_cast<uint32_t>(instance_id), property_name);
    return JS_NewInt32(context,
                       animation != nullptr ? static_cast<int32_t>(animation->animation_id) : 0);
}

JSValue NativeGetPropertyAnimationProperty(JSContext* context, JSValueConst, int argc,
                                           JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_UNDEFINED;

    int32_t animation_id = 0;
    if (JS_ToInt32(context, &animation_id, argv[0]) != 0) return JS_UNDEFINED;

    std::string property_name;
    if (! ReadJSString(context, argv[1], &property_name)) return JS_UNDEFINED;

    const auto* animation = FindPropertyAnimation(opaque, static_cast<uint32_t>(animation_id));
    if (animation == nullptr || animation->registration.animation == nullptr) return JS_UNDEFINED;

    const auto& definition = *animation->registration.animation;
    if (property_name == "fps") return JS_NewFloat64(context, definition.fps);
    if (property_name == "frameCount") {
        return JS_NewInt32(context, static_cast<int32_t>(std::lround(definition.frame_count)));
    }
    if (property_name == "duration") {
        const double duration =
            definition.fps > 0.0 ? definition.frame_count / definition.fps : 0.0;
        return JS_NewFloat64(context, duration);
    }
    if (property_name == "name") {
        // Expose the Wallpaper Engine timeline label when it exists; falling back to the property
        // name keeps older script probes useful for animations authored before name parsing was
        // implemented.
        const std::string& exposed_name =
            !definition.name.empty() ? definition.name : animation->registration.property_name;
        return JS_NewStringLen(context,
                               exposed_name.c_str(),
                               exposed_name.size());
    }
    if (property_name == "rate") return JS_NewFloat64(context, animation->state.rate);
    return JS_UNDEFINED;
}

JSValue NativeSetPropertyAnimationProperty(JSContext* context, JSValueConst, int argc,
                                           JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 3) return JS_FALSE;

    int32_t animation_id = 0;
    if (JS_ToInt32(context, &animation_id, argv[0]) != 0) return JS_FALSE;

    std::string property_name;
    if (! ReadJSString(context, argv[1], &property_name)) return JS_FALSE;

    auto* animation = FindPropertyAnimation(opaque, static_cast<uint32_t>(animation_id));
    if (animation == nullptr) return JS_FALSE;

    if (property_name == "rate") {
        double rate = 1.0;
        if (JS_ToFloat64(context, &rate, argv[2]) != 0 || !std::isfinite(rate)) return JS_FALSE;
        animation->state.rate = rate;
        return JS_TRUE;
    }

    return JS_FALSE;
}

JSValue NativePropertyAnimationCall(JSContext* context, JSValueConst, int argc,
                                    JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_UNDEFINED;

    int32_t animation_id = 0;
    if (JS_ToInt32(context, &animation_id, argv[0]) != 0) return JS_UNDEFINED;

    std::string command;
    if (! ReadJSString(context, argv[1], &command)) return JS_UNDEFINED;

    auto* animation = FindPropertyAnimation(opaque, static_cast<uint32_t>(animation_id));
    if (animation == nullptr || animation->registration.animation == nullptr) return JS_UNDEFINED;

    const auto frame_count = std::max(animation->registration.animation->frame_count, 0.0);
    if (command == "play") {
        // The terminal boundary depends on playback direction. Reversing a
        // completed pulse must resume from the pose that is already visible.
        const bool reverse = animation->state.rate < 0.0;
        const bool finished = reverse ? animation->state.frame <= 0.0
                                      : animation->state.frame >= frame_count;
        if (animation->registration.animation->mode == WPPropertyAnimationMode::Single && finished) {
            animation->state.frame = reverse ? frame_count : 0.0;
            animation->state.include_start = true;
            ApplyPropertyAnimationInstance(opaque, *animation);
        }
        animation->state.playing = true;
        return JS_UNDEFINED;
    }
    if (command == "stop") {
        animation->state.playing = false;
        animation->state.frame   = 0.0;
        animation->state.include_start = true;
        animation->state.reflected = false;
        ApplyPropertyAnimationInstance(opaque, *animation);
        return JS_UNDEFINED;
    }
    if (command == "pause") {
        animation->state.playing = false;
        return JS_UNDEFINED;
    }
    if (command == "isPlaying") {
        return JS_NewBool(context, animation->state.playing);
    }
    if (command == "getFrame") {
        return JS_NewFloat64(context, animation->state.frame);
    }
    if (command == "setFrame") {
        if (argc < 3) return JS_UNDEFINED;
        double frame = 0.0;
        if (JS_ToFloat64(context, &frame, argv[2]) == 0 && std::isfinite(frame)) {
            animation->state.frame = std::clamp(frame, 0.0, frame_count);
            animation->state.include_start = false;
            animation->state.reflected =
                animation->registration.animation->mode == WPPropertyAnimationMode::Mirror &&
                frame_count > 0.0 && animation->state.frame == frame_count;
            ApplyPropertyAnimationInstance(opaque, *animation);
        }
        return JS_UNDEFINED;
    }

    return JS_UNDEFINED;
}

JSValue NativeLayerCall(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_UNDEFINED;

    int32_t layer_id = 0;
    if (JS_ToInt32(context, &layer_id, argv[0]) != 0) return JS_UNDEFINED;

    std::string command;
    if (! ReadJSString(context, argv[1], &command)) return JS_UNDEFINED;

    if (command == "getEffectCount" || command == "getEffect") {
        auto* effects = opaque->scene != nullptr
            ? opaque->scene->FindImageEffectLayer(layer_id) : nullptr;
        // An image or text owner with no authored effects still exposes the methods. The
        // optional render bridge supplies the full list; visibility only gates execution.
        if (command == "getEffectCount") {
            return JS_NewInt64(context, effects != nullptr ? effects->EffectCount() : 0);
        }
        return JS_NewInt32(context, ResolveLayerEffectIndex(
            context, effects, argc >= 3 ? argv[2] : JS_UNDEFINED));
    }

    if (command == "setParent") {
        auto* node = FindNodeById(opaque, layer_id);
        if (node == nullptr) return JS_FALSE;

        SceneNode* new_parent = nullptr;
        if (argc >= 3 && ! JS_IsUndefined(argv[2]) && ! JS_IsNull(argv[2])) {
            const auto resolved_parent = ResolveLayerReference(context, opaque, argv[2]);
            if (! resolved_parent.has_value()) return JS_FALSE;
            new_parent = FindNodeById(opaque, *resolved_parent);
            if (new_parent == nullptr || new_parent == node) return JS_FALSE;
            if (IsLogicalAncestor(opaque, new_parent, node)) return JS_FALSE;
        }

        std::optional<ScriptAttachmentBinding> attachment_binding;
        bool                                   adjust_transforms = false;
        if (argc >= 4 && ! JS_IsUndefined(argv[3]) && ! JS_IsNull(argv[3])) {
            if (JS_IsBool(argv[3])) {
                const int adjust = JS_ToBool(context, argv[3]);
                if (adjust < 0) return JS_FALSE;
                adjust_transforms = adjust != 0;
            } else {
                if (new_parent == nullptr) return JS_FALSE;
                const auto* parent_puppet = AdvanceNodePuppetForScriptQuery(opaque, new_parent);
                if (parent_puppet == nullptr) return JS_FALSE;
                attachment_binding =
                    ResolveAttachmentBindingForScript(context, argv[3], *parent_puppet);
                if (! attachment_binding.has_value()) return JS_FALSE;
                if (argc >= 5 && ! JS_IsUndefined(argv[4]) && ! JS_IsNull(argv[4])) {
                    const int adjust = JS_ToBool(context, argv[4]);
                    if (adjust < 0) return JS_FALSE;
                    adjust_transforms = adjust != 0;
                }
            }
        }

        return JS_NewBool(
            context,
            RebindLayerParent(
                opaque, node, new_parent, std::move(attachment_binding), adjust_transforms));
    }

    if (opaque->scene != nullptr && command == "emitParticles") {
        int32_t count = 0;
        if (argc > 2 && JS_ToInt32(context, &count, argv[2]) != 0) return JS_EXCEPTION;
        if (count < 0) return JS_UNDEFINED;
        ApplyParticleSubsystemValue(*opaque->scene, layer_id, [count](ParticleSubSystem& subsystem) {
            subsystem.EmitParticles(count == 0 ? 1u : static_cast<uint32_t>(count));
        });
        return JS_UNDEFINED;
    }

    if (opaque->scene != nullptr && IsPlaybackMethod(command)) {
        bool playing = false;
        const bool applied = ApplyParticleSubsystemValue(
            *opaque->scene, layer_id, [&](ParticleSubSystem& subsystem) {
                if (command == "play") subsystem.Play();
                else if (command == "pause") subsystem.Pause();
                else if (command == "stop") subsystem.Stop();
                else playing |= subsystem.IsPlaying();
            });
        if (applied) return command == "isPlaying" ? JS_NewBool(context, playing) : JS_UNDEFINED;
    }

    if (opaque->scene != nullptr && opaque->scene->soundManager != nullptr) {
        const auto sound_handle = FindSoundHandleByLayerId(opaque, layer_id);
        if (sound_handle.has_value()) {
            if (command == "play") {
                // Sound play/stop/pause is script-driven for music selection layers.  Logging each
                // command with the resolved handle makes run.log show whether silence comes from the
                // script bridge, SoundManager state, or a later decoder/stream failure.
                const bool applied = opaque->scene->soundManager->Play(*sound_handle);
                LOG_INFO("SceneSoundCall: layer=%d command='play' handle=%u applied=%s playing=%s",
                         layer_id,
                         *sound_handle,
                         applied ? "true" : "false",
                         opaque->scene->soundManager->IsPlaying(*sound_handle) ? "true" : "false");
                return JS_UNDEFINED;
            }
            if (command == "stop") {
                const bool applied = opaque->scene->soundManager->Stop(*sound_handle);
                LOG_INFO("SceneSoundCall: layer=%d command='stop' handle=%u applied=%s playing=%s",
                         layer_id,
                         *sound_handle,
                         applied ? "true" : "false",
                         opaque->scene->soundManager->IsPlaying(*sound_handle) ? "true" : "false");
                return JS_UNDEFINED;
            }
            if (command == "pause") {
                const bool applied = opaque->scene->soundManager->Pause(*sound_handle);
                LOG_INFO("SceneSoundCall: layer=%d command='pause' handle=%u applied=%s playing=%s",
                         layer_id,
                         *sound_handle,
                         applied ? "true" : "false",
                         opaque->scene->soundManager->IsPlaying(*sound_handle) ? "true" : "false");
                return JS_UNDEFINED;
            }
            if (command == "isPlaying") {
                return JS_NewBool(context, opaque->scene->soundManager->IsPlaying(*sound_handle));
            }
        }
    }

    auto* node = FindNodeById(opaque, layer_id);
    if (node == nullptr) return JS_UNDEFINED;

    if (command == "getTransformMatrix") {
        return Matrix4ToJS(context, ResolveLayerModelTransform(opaque, node));
    }

    if (command == "transformAttachmentToTexture") {
        if (argc < 4) return JS_UNDEFINED;
        const auto reference_id = ResolveLayerReference(context, opaque, argv[2]);
        if (! reference_id.has_value()) return JS_UNDEFINED;
        auto* reference = FindNodeById(opaque, *reference_id);
        const auto* reference_puppet = AdvanceNodePuppetForScriptQuery(opaque, reference);
        if (reference_puppet == nullptr) return JS_UNDEFINED;
        const auto attachment = ResolveAttachmentReference(context, argv[3], *reference_puppet);
        if (! attachment.has_value()) return JS_UNDEFINED;
        const auto attachment_world =
            GetAttachmentWorldTransform(opaque, reference, *attachment->attachment);
        if (! attachment_world.has_value()) return JS_UNDEFINED;

        std::array<float, 2> extent;
        if (const auto* effect = opaque->scene->FindImageEffectLayer(layer_id)) {
            extent = effect->EffectMatrixSize();
        } else if (const auto* image = FindImageLayerById(opaque, layer_id)) {
            extent = image->size;
        } else if (const auto* text = FindTextLayerById(opaque, layer_id)) {
            extent = text->object.size;
        } else {
            return JS_UNDEFINED;
        }

        // The reference supplies an attachment frame; the receiver supplies the texture plane.
        // Project the attachment origin and its X direction through their scene destination,
        // then intersect the receiver's view rays in its own local plane. This also keeps
        // preceding script transform writes visible without modifying either owner's TRS.
        auto* updater = GetShaderUpdater(opaque);
        const Eigen::Matrix4d reference_clip =
            updater->ResolveModelViewProjectionForInput(reference) * *attachment_world;
        const Eigen::Matrix4d owner_world = RemoveImageAlignmentOffsetFromModel(
            ResolveLayerModelTransform(opaque, node), node->AlignmentOffset());
        const Eigen::Matrix4d local_from_clip =
            (updater->ResolveModelViewProjectionForInput(node) * owner_world).inverse();
        std::array<Eigen::Vector2d, 2> points;
        for (int index = 0; index < 2; ++index) {
            const Eigen::Vector4d projected =
                reference_clip * Eigen::Vector4d(index, 0.0, 0.0, 1.0);
            const double x = projected.x() / projected.w();
            const double y = projected.y() / projected.w();
            const Eigen::Vector3d start =
                (local_from_clip * Eigen::Vector4d(x, y, 0.0, 1.0)).hnormalized();
            const Eigen::Vector3d end =
                (local_from_clip * Eigen::Vector4d(x, y, 1.0, 1.0)).hnormalized();
            const Eigen::Vector3d ray = end - start;
            const Eigen::Vector3d hit = start - ray * (start.z() / ray.z());
            // Convert the local half-unit grid origin to a centered, downward-Y texture axis.
            // Normalize the projected basis afterwards: this query preserves direction, not
            // the reference's scale or the receiver's pixel dimensions.
            points[index] = Eigen::Vector2d(0.5 + (hit.x() - 0.5) / extent[0],
                                            0.5 - (hit.y() - 0.5) / extent[1]);
        }
        const Eigen::Vector2d direction = (points[1] - points[0]).normalized();
        Eigen::Matrix3d result;
        result << direction.x(), direction.y(), points[0].x(),
                  direction.y(), -direction.x(), points[0].y(),
                  0.0, 0.0, 1.0;
        return MatrixToJS(context, result, "Mat3");
    }

    const auto* puppet = AdvanceNodePuppetForScriptQuery(opaque, node);
    if (command == "getAttachmentIndex") {
        if (!puppet || argc < 3) return JS_NewInt32(context, -1);
        const auto attachment = ResolveAttachmentReference(context, argv[2], *puppet);
        return JS_NewInt32(context,
                           attachment.has_value() ? static_cast<int32_t>(attachment->index) : -1);
    }
    if (!puppet) return JS_UNDEFINED;
    if (command == "getAttachmentMatrix") {
        if (argc < 3) return JS_UNDEFINED;
        const auto attachment = ResolveAttachmentReference(context, argv[2], *puppet);
        if (! attachment.has_value() || attachment->attachment == nullptr) return JS_UNDEFINED;
        const auto transform = GetAttachmentWorldTransform(opaque, node, *attachment->attachment);
        return transform.has_value() ? Matrix4ToJS(context, *transform) : JS_UNDEFINED;
    }
    if (command == "getAttachmentOrigin") {
        if (argc < 3) return JS_UNDEFINED;
        const auto attachment = ResolveAttachmentReference(context, argv[2], *puppet);
        if (! attachment.has_value() || attachment->attachment == nullptr) return JS_UNDEFINED;
        const auto transform = GetAttachmentWorldTransform(opaque, node, *attachment->attachment);
        if (! transform.has_value()) return JS_UNDEFINED;
        const auto translation =
            std::array<double, 3> { (*transform)(0, 3), (*transform)(1, 3), (*transform)(2, 3) };
        return Vec3ToJS(context, translation);
    }
    if (command == "getAttachmentAngles") {
        if (argc < 3) return JS_UNDEFINED;
        const auto attachment = ResolveAttachmentReference(context, argv[2], *puppet);
        if (! attachment.has_value() || attachment->attachment == nullptr) return JS_UNDEFINED;
        const auto transform = GetAttachmentWorldTransform(opaque, node, *attachment->attachment);
        if (! transform.has_value()) return JS_UNDEFINED;
        // Puppet angle helpers are part of the SceneScript surface, so they expose degrees even
        // though the underlying affine decomposition is stored and composed in radians.
        return Vec3ToJS(
            context,
            ConvertEulerArrayScale(AffineEulerAngles(Eigen::Affine3f(transform->cast<float>())),
                                   kSceneScriptRadiansToDegrees));
    }
    if (command == "getBoneCount") {
        return JS_NewInt32(context, static_cast<int32_t>(puppet->bones.size()));
    }
    if (command == "getBoneIndex") {
        if (argc < 3) return JS_NewInt32(context, -1);
        std::string bone_name;
        if (! ReadJSString(context, argv[2], &bone_name)) return JS_NewInt32(context, -1);
        const auto bone_index = puppet->FindBoneIndex(bone_name);
        return JS_NewInt32(context,
                           bone_index == 0xFFFFFFFFu ? -1 : static_cast<int32_t>(bone_index));
    }
    if (command == "getBoneParentIndex") {
        if (argc < 3) return JS_NewInt32(context, -1);
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (! bone_index.has_value()) return JS_NewInt32(context, -1);
        const auto parent_index = puppet->bones[*bone_index].parent;
        return JS_NewInt32(context,
                           parent_index == 0xFFFFFFFFu ? -1 : static_cast<int32_t>(parent_index));
    }
    if (command == "getBoneTransform") {
        if (argc < 3) return JS_UNDEFINED;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (! bone_index.has_value()) return JS_UNDEFINED;
        const auto transform = GetBoneModelTransform(opaque, node, *bone_index);
        if (! transform.has_value()) return JS_UNDEFINED;
        return Matrix4ToJS(context,
                          ResolveLayerModelTransform(opaque, node) *
                              transform->matrix().cast<double>());
    }
    if (command == "getLocalBoneTransform") {
        if (argc < 3) return JS_UNDEFINED;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (! bone_index.has_value()) return JS_UNDEFINED;
        const auto transform = GetBoneLocalTransform(opaque, node, *bone_index);
        return transform.has_value() ? Matrix4ToJS(context, transform->matrix().cast<double>())
                                     : JS_UNDEFINED;
    }
    if (command == "getLocalBoneAngles") {
        if (argc < 3) return JS_UNDEFINED;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (! bone_index.has_value()) return JS_UNDEFINED;
        const auto transform = GetBoneLocalTransform(opaque, node, *bone_index);
        return transform.has_value()
                   ? Vec3ToJS(context, LocalBoneEulerAngles(*transform))
                   : JS_UNDEFINED;
    }
    if (command == "getLocalBoneOrigin") {
        if (argc < 3) return JS_UNDEFINED;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (! bone_index.has_value()) return JS_UNDEFINED;
        const auto transform = GetBoneLocalTransform(opaque, node, *bone_index);
        return transform.has_value() ? Vec3ToJS(context, AffineTranslation(*transform))
                                     : JS_UNDEFINED;
    }
    if (command == "setLocalBoneTransform") {
        if (argc < 4) return JS_FALSE;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        const auto transform  = ReadMatrix4FromJS(context, argv[3]);
        if (! bone_index.has_value() || ! transform.has_value()) return JS_FALSE;
        return JS_NewBool(
            context,
            SetBoneLocalTransform(
                opaque, node, *bone_index, Eigen::Affine3f(transform->cast<float>())));
    }
    if (command == "setBoneTransform") {
        if (argc < 4) return JS_FALSE;
        const auto bone_index   = ResolveBoneReference(context, argv[2], *puppet);
        const auto world_matrix = ReadMatrix4FromJS(context, argv[3]);
        if (! bone_index.has_value() || ! world_matrix.has_value()) return JS_FALSE;

        const Eigen::Matrix4d layer_inverse = ResolveLayerModelTransform(opaque, node).inverse();
        const Eigen::Affine3f desired_model((layer_inverse * *world_matrix).cast<float>());

        Eigen::Affine3f local_transform = desired_model;
        const auto      parent_index    = puppet->bones[*bone_index].parent;
        if (parent_index != 0xFFFFFFFFu && parent_index < puppet->bones.size()) {
            const auto parent_transform = GetBoneModelTransform(opaque, node, parent_index);
            if (! parent_transform.has_value()) return JS_FALSE;
            local_transform = parent_transform->inverse() * desired_model;
        }

        return JS_NewBool(context,
                          SetBoneLocalTransform(opaque, node, *bone_index, local_transform));
    }
    if (command == "setLocalBoneAngles") {
        if (argc < 4) return JS_FALSE;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (! bone_index.has_value()) return JS_FALSE;

        const auto angles = ReadDynamicValueFromJS(context, argv[3], WPDynamicValue::Type::Float3);
        const auto current_transform = GetBoneLocalTransform(opaque, node, *bone_index);
        if (! angles.has_value() || ! current_transform.has_value()) return JS_FALSE;

        std::array<float, 3> angle_values {};
        if (! angles->tryGet(&angle_values)) return JS_FALSE;

        // A local angle assignment replaces the unit rotation basis in radians. Reusing
        // decomposed column lengths would retain old scale/shear and accumulate roundoff
        // when a script repeatedly assigns the same pose. Translation remains independent.
        const Eigen::Vector3f rotation(angle_values[0], angle_values[1], angle_values[2]);
        return JS_NewBool(
            context,
            SetBoneLocalTransform(
                opaque, node, *bone_index,
                ComposeAffine(current_transform->translation(), rotation, Eigen::Vector3f::Ones())));
    }
    if (command == "setLocalBoneOrigin") {
        if (argc < 4) return JS_FALSE;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (! bone_index.has_value()) return JS_FALSE;

        const auto origin = ReadDynamicValueFromJS(context, argv[3], WPDynamicValue::Type::Float3);
        const auto current_transform = GetBoneLocalTransform(opaque, node, *bone_index);
        if (! origin.has_value() || ! current_transform.has_value()) return JS_FALSE;

        std::array<float, 3> origin_values {};
        if (! origin->tryGet(&origin_values)) return JS_FALSE;

        // Position owns only the three translation components. Decomposing and rebuilding
        // the basis here would also alter rotation, scale and shear on a position-only write.
        Eigen::Affine3f transform = *current_transform;
        transform.translation() = Eigen::Vector3f(origin_values[0], origin_values[1], origin_values[2]);
        return JS_NewBool(context, SetBoneLocalTransform(opaque, node, *bone_index, transform));
    }
    if (command == "resetBonePhysicsSimulation") {
        if (argc < 3) return JS_UNDEFINED;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        if (bone_index.has_value()) {
            GetMutableNodeData(opaque, node)->puppet_layer.ResetBonePhysicsSimulation(*bone_index);
        }
        return JS_UNDEFINED;
    }
    if (command == "applyBonePhysicsImpulse") {
        if (argc < 4) return JS_FALSE;
        const auto bone_index = ResolveBoneReference(context, argv[2], *puppet);
        const auto impulse = ReadDynamicValueFromJS(context, argv[3], WPDynamicValue::Type::Float3);
        if (! bone_index.has_value() || ! impulse.has_value()) return JS_FALSE;

        std::array<float, 3> impulse_values {};
        if (! impulse->tryGet(&impulse_values)) return JS_FALSE;

        std::array<float, 3> angular_values {};
        if (argc >= 5 && !JS_IsUndefined(argv[4])) {
            const auto angular = ReadDynamicValueFromJS(context, argv[4], WPDynamicValue::Type::Float3);
            if (!angular.has_value() || !angular->tryGet(&angular_values)) return JS_FALSE;
        }

        auto* data = GetMutableNodeData(opaque, node);
        if (!data->puppet_layer.ApplyBonePhysicsImpulse(
                *bone_index, Eigen::Vector3f(impulse_values[0], impulse_values[1], impulse_values[2]),
                Eigen::Vector3f(angular_values[0], angular_values[1], angular_values[2])))
            return JS_FALSE;
        return JS_UNDEFINED;
    }

    return JS_UNDEFINED;
}

JSValue NativeSetTimer(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 4) return JS_NewInt32(context, 0);

    int32_t instance_id = 0;
    double  delay_ms    = 0.0;
    int     repeat      = 0;
    if (JS_ToInt32(context, &instance_id, argv[0]) != 0 || ! JS_IsFunction(context, argv[1]) ||
        JS_ToFloat64(context, &delay_ms, argv[2]) != 0 || JS_ToBool(context, argv[3]) < 0) {
        return JS_NewInt32(context, 0);
    }
    repeat = JS_ToBool(context, argv[3]);

    ScriptTimer timer;
    timer.id                = opaque->next_timer_id++;
    timer.owner_instance_id = static_cast<uint32_t>(instance_id);
    timer.remaining_ms      = std::max(0.0, delay_ms);
    timer.interval_ms       = std::max(0.0, delay_ms);
    timer.repeat            = repeat != 0;
    timer.callback          = JS_DupValue(context, argv[1]);
    opaque->timers.push_back(timer);

    return JS_NewInt64(context, static_cast<int64_t>(timer.id));
}

JSValue NativeClearTimer(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_FALSE;

    int64_t timer_id = 0;
    if (JS_ToInt64(context, &timer_id, argv[0]) != 0) return JS_FALSE;

    auto& timers = opaque->timers;
    timers.erase(std::remove_if(timers.begin(),
                                timers.end(),
                                [context, timer_id](ScriptTimer& timer) {
                                    if (timer.id != static_cast<uint64_t>(timer_id)) return false;
                                    FreeJSValue(context, timer.callback);
                                    return true;
                                }),
                 timers.end());
    return JS_TRUE;
}

JSValue NativeLocalStorageGet(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_UNDEFINED;

    std::string key;
    if (! ReadJSString(context, argv[0], &key)) return JS_UNDEFINED;

    std::string location_name { "screen" };
    if (argc >= 2 && ! JS_IsUndefined(argv[1]) && ! JS_IsNull(argv[1])) {
        if (! ReadJSString(context, argv[1], &location_name)) return JS_UNDEFINED;
    }

    auto* bucket = ResolveLocalStorageBucket(opaque, ResolveLocalStorageLocation(location_name));
    if (! EnsureLocalStorageBucketObject(bucket, location_name)) return JS_UNDEFINED;

    const auto it = bucket->find(key);
    if (it == bucket->end()) return JS_UNDEFINED;
    return ParseJsonToJS(context, it->dump());
}

JSValue NativeLocalStorageSet(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_FALSE;

    std::string key;
    if (! ReadJSString(context, argv[0], &key)) return JS_FALSE;

    std::string location_name { "screen" };
    if (argc >= 3 && ! JS_IsUndefined(argv[2]) && ! JS_IsNull(argv[2])) {
        if (! ReadJSString(context, argv[2], &location_name)) return JS_FALSE;
    }

    const auto value = JsonFromJS(context, argv[1]);
    auto* bucket = ResolveLocalStorageBucket(opaque, ResolveLocalStorageLocation(location_name));
    if (! value.has_value() || ! EnsureLocalStorageBucketObject(bucket, location_name))
        return JS_FALSE;

    (*bucket)[key] = *value;
    SaveLocalStorage(opaque);
    return JS_TRUE;
}

JSValue NativeLocalStorageClear(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr) return JS_FALSE;

    std::string location_name { "screen" };
    if (argc >= 1 && ! JS_IsUndefined(argv[0]) && ! JS_IsNull(argv[0])) {
        if (! ReadJSString(context, argv[0], &location_name)) return JS_FALSE;
    }

    auto* bucket = ResolveLocalStorageBucket(opaque, ResolveLocalStorageLocation(location_name));
    if (! EnsureLocalStorageBucketObject(bucket, location_name)) return JS_FALSE;

    *bucket = nlohmann::json::object();
    SaveLocalStorage(opaque);
    return JS_TRUE;
}

JSValue NativeLocalStorageDelete(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_FALSE;

    std::string key;
    if (! ReadJSString(context, argv[0], &key)) return JS_FALSE;

    std::string location_name { "screen" };
    if (argc >= 2 && ! JS_IsUndefined(argv[1]) && ! JS_IsNull(argv[1])) {
        if (! ReadJSString(context, argv[1], &location_name)) return JS_FALSE;
    }

    auto* bucket = ResolveLocalStorageBucket(opaque, ResolveLocalStorageLocation(location_name));
    if (! EnsureLocalStorageBucketObject(bucket, location_name)) return JS_FALSE;

    const bool erased = bucket->erase(key) > 0;
    if (erased) SaveLocalStorage(opaque);
    return JS_NewBool(context, erased);
}

JSValue NativeRegisterAudioBuffers(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_UNDEFINED;

    int32_t resolution = 0;
    if (JS_ToInt32(context, &resolution, argv[0]) != 0) return JS_UNDEFINED;
    resolution = std::max(0, resolution);

    std::vector<float> zeros(static_cast<size_t>(resolution), 0.0f);
    JSValue            object  = JS_NewObject(context);
    JSValue            left    = CreateJSFloat32Array(context, zeros);
    JSValue            right   = CreateJSFloat32Array(context, zeros);
    JSValue            average = CreateJSFloat32Array(context, zeros);

    if (JS_IsException(left) || JS_IsException(right) || JS_IsException(average)) {
        JS_FreeValue(context, object);
        JS_FreeValue(context, left);
        JS_FreeValue(context, right);
        JS_FreeValue(context, average);
        return JS_EXCEPTION;
    }

    JS_SetPropertyStr(context, object, "left", JS_DupValue(context, left));
    JS_SetPropertyStr(context, object, "right", JS_DupValue(context, right));
    JS_SetPropertyStr(context, object, "average", JS_DupValue(context, average));

    opaque->audio_buffers.push_back(AudioBufferBinding {
        .resolution = static_cast<uint32_t>(resolution),
        .object     = JS_DupValue(context, object),
        .left       = JS_DupValue(context, left),
        .right      = JS_DupValue(context, right),
        .average    = JS_DupValue(context, average),
    });
    UpdateAudioBufferBindings(opaque);

    JS_FreeValue(context, left);
    JS_FreeValue(context, right);
    JS_FreeValue(context, average);
    return object;
}

JSValue NativeHasVideoTexture(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_FALSE;

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_FALSE;

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr) return JS_FALSE;
    return JS_NewBool(context, ! ResolveVideoTextureKeysForNode(opaque, node).empty());
}

JSValue NativeVideoTextureCall(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || opaque->scene == nullptr || argc < 2) return JS_UNDEFINED;

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_UNDEFINED;

    std::string command;
    if (! ReadJSString(context, argv[1], &command)) return JS_UNDEFINED;

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr) {
        if (command == "isPlaying") return JS_NewBool(context, false);
        if (command == "loop" && argc < 3) return JS_TRUE;
        if (command == "getCurrentTime" || command == "duration" || command == "rate") {
            return JS_NewFloat64(context, command == "rate" ? 1.0 : 0.0);
        }
        return JS_UNDEFINED;
    }

    const auto keys = ResolveVideoTextureKeysForNode(opaque, node);
    if (keys.empty()) {
        if (command == "isPlaying") return JS_NewBool(context, false);
        if (command == "loop" && argc < 3) return JS_TRUE;
        if (command == "getCurrentTime" || command == "duration" || command == "rate") {
            return JS_NewFloat64(context, command == "rate" ? 1.0 : 0.0);
        }
        return JS_UNDEFINED;
    }

    if (command == "loop") {
        if (argc >= 3) {
            const int loop = JS_ToBool(context, argv[2]);
            if (loop < 0) return JS_EXCEPTION;
            for (const auto& key : keys) opaque->scene->videoTextureLoops[key] = loop != 0;
            return JS_UNDEFINED;
        }
        const auto it = opaque->scene->videoTextureLoops.find(keys.front());
        return JS_NewBool(context, it == opaque->scene->videoTextureLoops.end() || it->second);
    }

    if (command == "addEndedCallback") {
        if (argc < 3 || !JS_IsFunction(context, argv[2])) {
            return JS_ThrowTypeError(context, "addEndedCallback requires a function");
        }
        VideoTextureCallback binding;
        binding.callback = JS_DupValue(context, argv[2]);
        for (const auto& key : keys) {
            const auto& state = opaque->scene->videoTextureRuntimeStates[key];
            binding.completion_serials.emplace(key, state ? state->completionSerial : 0);
        }
        // The layer owns retained functions, not the temporary JS command object. Fresh handles
        // share decoder controls, and destroying the owning node releases every listener.
        opaque->video_texture_callbacks[node].push_back(std::move(binding));
        return JS_UNDEFINED;
    }

    if (command == "getCurrentTime" || command == "duration") {
        double value = 0.0;
        for (const auto& key : keys) {
            const auto& state = opaque->scene->videoTextureRuntimeStates[key];
            if (state)
                value = std::max(value, command == "duration" ? state->duration : state->currentTime);
        }
        return JS_NewFloat64(context, value);
    }

    if (command == "rate") {
        if (argc >= 3) {
            double rate = 1.0;
            if (JS_ToFloat64(context, &rate, argv[2]) != 0 || !std::isfinite(rate)) {
                LOG_ERROR("SceneVideoTextureRateRequest: layer=%d invalid rate argument", node_id);
                return JS_UNDEFINED;
            }
            const double normalized_rate = std::max(0.0, rate);
            for (const auto& key : keys) {
                const auto current_it = opaque->scene->videoTextureRates.find(key);
                if (current_it != opaque->scene->videoTextureRates.end() &&
                    std::abs(current_it->second - normalized_rate) <= 0.000001) {
                    continue;
                }
                opaque->scene->videoTextureRates[key] = normalized_rate;
            }
            return JS_UNDEFINED;
        }

        double rate = 1.0;
        for (const auto& key : keys) {
            if (auto desired_it = opaque->scene->videoTextureRates.find(key);
                desired_it != opaque->scene->videoTextureRates.end()) {
                rate = desired_it->second;
                break;
            }
            if (auto state_it = opaque->scene->videoTextureRuntimeStates.find(key);
                state_it != opaque->scene->videoTextureRuntimeStates.end() && state_it->second) {
                rate = state_it->second->rate;
                break;
            }
        }
        return JS_NewFloat64(context, rate);
    }

    if (command == "play" || command == "pause" || command == "stop") {
        for (const auto& key : keys) {
            if (command == "play")
                opaque->scene->videoTexturePlayRequests.insert(key);
            else
                opaque->scene->videoTexturePlayRequests.erase(key);
            if (command == "stop") {
                // The render thread releases decoder work while preserving the image binding.
                // A later play request rebuilds playback from the beginning.
                opaque->scene->videoTexturePaused[key] = true;
                opaque->scene->videoTextureStopped.insert(key);
            } else {
                const bool paused = command == "pause";
                const auto current_it = opaque->scene->videoTexturePaused.find(key);
                if (current_it != opaque->scene->videoTexturePaused.end() &&
                    current_it->second == paused &&
                    opaque->scene->videoTextureStopped.count(key) == 0) {
                    continue;
                }
                opaque->scene->videoTextureStopped.erase(key);
                opaque->scene->videoTexturePaused[key] = paused;
            }
        }
        return JS_UNDEFINED;
    }

    if (command == "setCurrentTime") {
        double seconds = 0.0;
        if (argc < 3 || JS_ToFloat64(context, &seconds, argv[2]) != 0 ||
            ! std::isfinite(seconds)) {
            LOG_ERROR("SceneVideoTextureSeekRequest: layer=%d invalid setCurrentTime argument",
                      node_id);
            return JS_UNDEFINED;
        }

        // Video textures may not have a Vulkan cache entry while init scripts are running. Keep the
        // latest requested timestamp on Scene so the render thread can apply it after the pass that
        // owns the concrete decoder has been prepared.
        const double clamped_seconds = std::max(0.0, seconds);
        for (const auto& key : keys) {
            const auto pending_it = opaque->scene->videoTextureSeekRequests.find(key);
            if (pending_it != opaque->scene->videoTextureSeekRequests.end() &&
                std::abs(pending_it->second - clamped_seconds) <= 0.000001) {
                continue;
            }
            opaque->scene->videoTextureSeekRequests[key] = clamped_seconds;
        }
        return JS_UNDEFINED;
    }

    if (command == "isPlaying") {
        bool any_playing = false;
        for (const auto& key : keys) {
            if (const auto& state = opaque->scene->videoTextureRuntimeStates[key]) {
                any_playing = any_playing || state->isPlaying;
                continue;
            }
            if (opaque->scene->videoTextureStopped.count(key) != 0) continue;
            const auto paused_it = opaque->scene->videoTexturePaused.find(key);
            const bool paused =
                paused_it != opaque->scene->videoTexturePaused.end() ? paused_it->second : false;
            any_playing = any_playing || ! paused;
        }
        return JS_NewBool(context, any_playing);
    }

    return JS_UNDEFINED;
}

void DispatchVideoTextureCallbacks(WPSceneScriptHost::Opaque& opaque) {
    JSContext* context = opaque.runtime.context;
    std::vector<JSValue> due_callbacks;
    for (auto& [node, bindings] : opaque.video_texture_callbacks) {
        (void)node;
        for (auto& binding : bindings) {
            bool completed = false;
            for (auto& [key, serial] : binding.completion_serials) {
                const auto& state = opaque.scene->videoTextureRuntimeStates[key];
                if (!state) continue;
                completed = completed || state->completionSerial > serial;
                serial = state->completionSerial;
            }
            if (completed) due_callbacks.push_back(JS_DupValue(context, binding.callback));
        }
    }

    // Decode completion was published by the preceding render poll. Consume every cursor before
    // invoking script, and retain a dispatch snapshot: a callback may register more listeners or
    // create/destroy layers without invalidating this traversal or receiving the same event twice.
    // Layer retirement is drained at frame entry, before this batch is collected.
    ScopedSceneScriptPhase phase(opaque, SceneScriptExecutionPhase::Callback);
    for (auto& callback : due_callbacks) {
        JSValue result = JS_Call(context, callback, JS_UNDEFINED, 0, nullptr);
        if (JS_IsException(result)) LogQuickJSException(context, "videoTextureEnded");
        JS_FreeValue(context, result);
        JS_FreeValue(context, callback);
    }
}

JSValue NativeHasTextureAnimation(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_FALSE;

    int32_t node_id = 0;
    int32_t slot    = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &slot, argv[1]) != 0) {
        return JS_FALSE;
    }

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr) return JS_FALSE;
    return JS_NewBool(
        context, ResolveTextureAnimationNode(opaque, node, static_cast<usize>(slot)) != nullptr);
}

JSValue NativeGetAnimationLayerCount(JSContext* context, JSValueConst, int argc,
                                     JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 1) return JS_NewInt32(context, 0);

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_NewInt32(context, 0);

    auto*       node = ResolvePuppetLayerNode(opaque, FindNodeById(opaque, node_id));
    const auto* data = GetNodeData(opaque, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return JS_NewInt32(context, 0);
    return JS_NewInt32(context, static_cast<int32_t>(data->puppet_layer.AnimationLayerCount()));
}

JSValue NativeResolveAnimationLayer(JSContext* context, JSValueConst, int argc,
                                    JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_NewInt32(context, -1);

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_NewInt32(context, -1);

    auto* node = ResolvePuppetLayerNode(opaque, FindNodeById(opaque, node_id));
    if (node == nullptr) return JS_NewInt32(context, -1);

    const auto* data = GetNodeData(opaque, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return JS_NewInt32(context, -1);

    const auto count = data->puppet_layer.AnimationLayerCount();
    if (JS_IsNumber(argv[1])) {
        double index;
        if (JS_ToFloat64(context, &index, argv[1]) != 0) return JS_EXCEPTION;
        if (! std::isfinite(index) || index < 0 || index >= static_cast<double>(count) ||
            index != std::trunc(index) || index > std::numeric_limits<int32_t>::max())
            return JS_NewInt32(context, -1);
        return JS_NewInt32(context, static_cast<int32_t>(index));
    }

    std::string name;
    if (! JS_IsString(argv[1]) || ! ReadJSString(context, argv[1], &name) || name.empty())
        return JS_NewInt32(context, -1);

    // The same clip can back several named instances. Later names shadow earlier ones.
    for (usize i = count; i > 0; --i) {
        if (const auto* layer = data->puppet_layer.AnimationLayerState(i - 1);
            layer != nullptr && layer->name == name) {
            return JS_NewInt32(context, static_cast<int32_t>(i - 1));
        }
    }

    return JS_NewInt32(context, -1);
}

JSValue NativeHasAnimationLayer(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_FALSE;

    int32_t node_id = 0;
    int32_t index   = -1;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &index, argv[1]) != 0) {
        return JS_FALSE;
    }

    auto* node = ResolvePuppetLayerNode(opaque, FindNodeById(opaque, node_id));
    return JS_NewBool(
        context,
        FindAnimationLayerState(opaque, node, static_cast<usize>(std::max(index, 0))) != nullptr);
}

JSValue NativeHasAnimationLayerMember(JSContext* context, JSValueConst, int argc,
                                      JSValueConst* argv) {
    if (argc < 3) return JS_FALSE;

    std::string member_name;
    if (! ReadJSString(context, argv[2], &member_name)) return JS_FALSE;
    if (member_name == "play" || member_name == "stop" || member_name == "pause" ||
        member_name == "isPlaying" || member_name == "getFrame" || member_name == "setFrame" ||
        member_name == "addEndedCallback") {
        return JS_TRUE;
    }

    return JS_NewBool(context,
                      AnimationLayerValueType(member_name).supported || member_name == "fps" ||
                          member_name == "frameCount" || member_name == "duration" ||
                          member_name == "name");
}

JSValue NativeGetAnimationLayerProperty(JSContext* context, JSValueConst, int argc,
                                        JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 3) return JS_UNDEFINED;

    int32_t node_id = 0;
    int32_t index   = -1;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &index, argv[1]) != 0) {
        return JS_UNDEFINED;
    }

    std::string property_name;
    if (! ReadJSString(context, argv[2], &property_name)) return JS_UNDEFINED;

    auto* node = ResolvePuppetLayerNode(opaque, FindNodeById(opaque, node_id));
    if (node == nullptr || index < 0) return JS_UNDEFINED;

    if (property_name == "name") {
        const auto* layer = FindAnimationLayerState(opaque, node, static_cast<usize>(index));
        if (layer == nullptr) return JS_UNDEFINED;
        return JS_NewStringLen(context, layer->name.data(), layer->name.size());
    }
    if (property_name == "fps" || property_name == "frameCount" || property_name == "duration") {
        const auto* animation = FindAnimationDefinition(opaque, node, static_cast<usize>(index));
        if (animation == nullptr) return JS_UNDEFINED;
        if (property_name == "fps") return JS_NewFloat64(context, animation->fps);
        if (property_name == "frameCount") return JS_NewInt32(context, animation->length);
        if (property_name == "duration") return JS_NewFloat64(context, animation->max_time);
    }

    const auto value =
        ReadAnimationLayerPropertyValue(opaque, node, static_cast<usize>(index), property_name);
    if (! value.has_value()) return JS_UNDEFINED;
    const auto script_value = value->toScriptValue();
    return script_value.has_value() ? ScriptValueToJS(context, *script_value) : JS_UNDEFINED;
}

JSValue NativeSetAnimationLayerProperty(JSContext* context, JSValueConst, int argc,
                                        JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 4) return JS_FALSE;

    int32_t node_id = 0;
    int32_t index   = -1;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &index, argv[1]) != 0) {
        return JS_FALSE;
    }

    std::string property_name;
    if (! ReadJSString(context, argv[2], &property_name)) return JS_FALSE;

    auto* node = ResolvePuppetLayerNode(opaque, FindNodeById(opaque, node_id));
    if (node == nullptr || index < 0) return JS_FALSE;

    const auto hint = AnimationLayerValueType(property_name);
    if (! hint.supported) return JS_FALSE;

    const auto value = ReadDynamicValueFromJS(context, argv[3], hint.type);
    if (! value.has_value()) return JS_FALSE;

    return JS_NewBool(context,
                      ApplyAnimationLayerPropertyValue(
                          opaque, node, static_cast<usize>(index), property_name, *value));
}

JSValue NativeAnimationLayerCall(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 3) return JS_UNDEFINED;

    int32_t node_id = 0;
    int32_t index   = -1;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &index, argv[1]) != 0) {
        return JS_UNDEFINED;
    }

    std::string command;
    if (! ReadJSString(context, argv[2], &command)) return JS_UNDEFINED;

    auto*      node         = FindNodeById(opaque, node_id);
    const auto target_nodes = CollectPuppetLayerNodes(opaque, node);
    if (target_nodes.empty() || index < 0) return JS_UNDEFINED;

    const auto find_target_state = [&](SceneNode* target_node)
        -> std::pair<WPPuppetLayer::AnimationLayer*, const WPPuppet::Animation*> {
        auto* data = GetNodeData(opaque, target_node);
        if (data == nullptr || ! data->puppet_layer.hasPuppet()) return { nullptr, nullptr };
        auto* target_layer = data->puppet_layer.AnimationLayerState(static_cast<usize>(index));
        const auto* target_animation =
            data->puppet_layer.AnimationDefinition(static_cast<usize>(index));
        return { target_layer, target_animation };
    };

    WPPuppetLayer::AnimationLayer* layer     = nullptr;
    const WPPuppet::Animation*     animation = nullptr;
    for (auto* target_node : target_nodes) {
        auto [candidate_layer, candidate_animation] = find_target_state(target_node);
        if (candidate_layer == nullptr || candidate_animation == nullptr) continue;
        layer     = candidate_layer;
        animation = candidate_animation;
        break;
    }
    if (layer == nullptr || animation == nullptr) return JS_UNDEFINED;

    if (command == "play") {
        // Animation-layer script methods share the same duplicated-puppet problem as property
        // writes: effect-backed image layers keep a logical puppet plus one or more rendered effect
        // pass puppets. Broadcast playback commands so init/update scripts cannot restart only the
        // invisible logical copy while the visible effect copy keeps advancing.
        std::size_t applied = 0;
        for (auto* target_node : target_nodes) {
            auto [target_layer, target_animation] = find_target_state(target_node);
            if (target_layer == nullptr || target_animation == nullptr) continue;
            // Restart single-shot layers from their authored boundary every time play() is called
            // so repeated clicks reliably replay the animation instead of resuming a stale end
            // pose.
            if (target_animation->mode == WPPuppet::PlayMode::Single) {
                target_layer->cur_time =
                    target_layer->rate < 0.0 ? target_animation->EndTime() : 0.0;
            }
            target_layer->pending_ended_callback = false;
            target_layer->playing                = true;
            applied++;
        }
        LOG_INFO("SceneAnimationLayerCall: layer=%d animation-index=%zu command='play' targets=%zu "
                 "applied=%zu",
                 node_id,
                 static_cast<size_t>(index),
                 target_nodes.size(),
                 applied);
        return JS_UNDEFINED;
    }
    if (command == "stop") {
        // Stop has to reset every puppet copy, otherwise the visible effect pass can keep its old
        // animation time while the script-facing logical layer reports that playback has stopped.
        std::size_t applied = 0;
        for (auto* target_node : target_nodes) {
            auto [target_layer, target_animation] = find_target_state(target_node);
            if (target_layer == nullptr || target_animation == nullptr) continue;
            target_layer->pending_ended_callback = false;
            target_layer->playing                = false;
            target_layer->cur_time               = 0.0;
            applied++;
        }
        LOG_INFO("SceneAnimationLayerCall: layer=%d animation-index=%zu command='stop' targets=%zu "
                 "applied=%zu",
                 node_id,
                 static_cast<size_t>(index),
                 target_nodes.size(),
                 applied);
        return JS_UNDEFINED;
    }
    if (command == "pause") {
        // Pause is also broadcast because Wallpaper Engine exposes animation layers as one object
        // even when the renderer has split that layer into several runtime puppet instances.
        std::size_t applied = 0;
        for (auto* target_node : target_nodes) {
            auto [target_layer, target_animation] = find_target_state(target_node);
            if (target_layer == nullptr || target_animation == nullptr) continue;
            target_layer->pending_ended_callback = false;
            target_layer->playing                = false;
            applied++;
        }
        LOG_INFO("SceneAnimationLayerCall: layer=%d animation-index=%zu command='pause' "
                 "targets=%zu applied=%zu",
                 node_id,
                 static_cast<size_t>(index),
                 target_nodes.size(),
                 applied);
        return JS_UNDEFINED;
    }
    if (command == "isPlaying") {
        return JS_NewBool(context, layer->playing);
    }
    if (command == "getFrame") {
        const auto frame = animation->getInterpolationInfo(&layer->cur_time).frame_a;
        return JS_NewInt32(context, static_cast<int32_t>(frame));
    }
    if (command == "setFrame") {
        if (argc < 4) return JS_UNDEFINED;
        double requested_frame = 0.0;
        if (JS_ToFloat64(context, &requested_frame, argv[3]) == 0) {
            // A frame argument is a float position, so percentage-based seeks must retain the
            // fraction used to interpolate between stored poses. Frame seeks are a visible pose
            // write: every duplicate puppet copy must reach that same position before the next
            // render tick samples its skinning matrices.
            const auto frame = static_cast<float>(requested_frame);
            std::size_t applied = 0;
            for (auto* target_node : target_nodes) {
                auto [target_layer, target_animation] = find_target_state(target_node);
                if (target_layer == nullptr || target_animation == nullptr) continue;
                // Clip length counts frame intervals. The last interval starts at length - 1,
                // so using that pose index as the seek limit discards valid fractional
                // positions. Preserve the full interval and let the sampler apply its mode.
                const auto clamped_frame = std::clamp(
                    frame, 0.0f, static_cast<float>(std::max(target_animation->length, 0)));
                target_layer->cur_time =
                    target_animation->frame_time * static_cast<double>(clamped_frame);
                applied++;
            }
            LOG_INFO("SceneAnimationLayerCall: layer=%d animation-index=%zu command='setFrame' "
                     "frame=%g targets=%zu applied=%zu",
                     node_id,
                     static_cast<size_t>(index),
                     frame,
                     target_nodes.size(),
                     applied);
        }
        return JS_UNDEFINED;
    }

    return JS_UNDEFINED;
}

JSValue NativeAddAnimationLayerEndedCallback(JSContext* context, JSValueConst, int argc,
                                             JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 3 || ! JS_IsFunction(context, argv[2])) return JS_FALSE;

    int32_t node_id = 0;
    int32_t index   = -1;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &index, argv[1]) != 0) {
        return JS_FALSE;
    }

    auto* node = ResolvePuppetLayerNode(opaque, FindNodeById(opaque, node_id));
    if (node == nullptr || index < 0) return JS_FALSE;

    auto& state = opaque->animation_layer_states[node][static_cast<usize>(index)];
    state.ended_callbacks.push_back(JS_DupValue(context, argv[2]));
    return JS_TRUE;
}

JSValue NativeTextureAnimationGet(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 3) return JS_UNDEFINED;

    int32_t node_id = 0;
    int32_t slot    = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &slot, argv[1]) != 0) {
        return JS_UNDEFINED;
    }

    std::string command;
    if (! ReadJSString(context, argv[2], &command)) return JS_UNDEFINED;

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr) return JS_UNDEFINED;

    node = ResolveTextureAnimationNode(opaque, node, static_cast<usize>(slot));
    if (node == nullptr) return JS_UNDEFINED;

    auto states_it = opaque->texture_states.find(node);
    if (states_it == opaque->texture_states.end()) return JS_UNDEFINED;

    auto state_it = states_it->second.find(static_cast<usize>(slot));
    if (state_it == states_it->second.end()) return JS_UNDEFINED;

    auto& state = state_it->second;
    if (command == "frameCount")
        return JS_NewInt32(context, static_cast<int32_t>(state.playback->animation.numFrames()));
    if (command == "duration") return JS_NewFloat64(context, state.playback->animation.Duration());
    if (command == "rate") return JS_NewFloat64(context, state.playback->rate);
    return JS_UNDEFINED;
}

JSValue NativeTextureAnimationSet(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 4) return JS_FALSE;

    int32_t node_id = 0;
    int32_t slot    = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &slot, argv[1]) != 0) {
        return JS_FALSE;
    }

    std::string command;
    if (! ReadJSString(context, argv[2], &command)) return JS_FALSE;

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr) return JS_FALSE;

    node = ResolveTextureAnimationNode(opaque, node, static_cast<usize>(slot));
    if (node == nullptr) return JS_FALSE;

    auto states_it = opaque->texture_states.find(node);
    if (states_it == opaque->texture_states.end()) return JS_FALSE;

    auto state_it = states_it->second.find(static_cast<usize>(slot));
    if (state_it == states_it->second.end()) return JS_FALSE;

    auto& state = state_it->second;
    if (command == "rate") {
        double rate = 1.0;
        if (JS_ToFloat64(context, &rate, argv[3]) != 0) return JS_FALSE;
        state.Detach();
        state.playback->rate = std::max(0.0, rate);
        return JS_TRUE;
    }

    return JS_FALSE;
}

JSValue NativeTextureAnimationCall(JSContext* context, JSValueConst, int argc, JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 3) return JS_UNDEFINED;

    int32_t node_id = 0;
    int32_t slot    = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0 || JS_ToInt32(context, &slot, argv[1]) != 0) {
        return JS_UNDEFINED;
    }

    std::string command;
    if (! ReadJSString(context, argv[2], &command)) return JS_UNDEFINED;

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr) return JS_UNDEFINED;

    node = ResolveTextureAnimationNode(opaque, node, static_cast<usize>(slot));
    if (node == nullptr) return JS_UNDEFINED;

    auto states_it = opaque->texture_states.find(node);
    if (states_it == opaque->texture_states.end()) return JS_UNDEFINED;

    auto state_it = states_it->second.find(static_cast<usize>(slot));
    if (state_it == states_it->second.end()) return JS_UNDEFINED;

    auto& state = state_it->second;
    if (command == "play") {
        state.Detach();
        state.playback->animation.Play();
        return JS_UNDEFINED;
    }
    if (command == "stop") {
        state.Detach();
        state.playback->animation.Stop();
        return JS_UNDEFINED;
    }
    if (command == "pause") {
        state.Detach();
        state.playback->animation.Pause();
        return JS_UNDEFINED;
    }
    if (command == "isPlaying") {
        return JS_NewBool(context, state.playback->animation.IsPlaying());
    }
    if (command == "getFrame") {
        return JS_NewInt32(context, static_cast<int32_t>(state.playback->animation.CurrentFrameIndex()));
    }
    if (command == "setFrame") {
        if (argc < 4) return JS_UNDEFINED;
        int32_t frame = 0;
        if (JS_ToInt32(context, &frame, argv[3]) == 0) {
            state.Detach();
            state.playback->animation.SetCurrentFrame(frame);
        }
        return JS_UNDEFINED;
    }
    if (command == "join") {
        state.playback = state.shared;
        return JS_UNDEFINED;
    }
    return JS_UNDEFINED;
}

JSValue NativeRotateLayerObjectSpace(JSContext* context, JSValueConst, int argc,
                                     JSValueConst* argv) {
    auto* opaque = GetOpaque(context);
    if (opaque == nullptr || argc < 2) return JS_FALSE;

    int32_t node_id = 0;
    if (JS_ToInt32(context, &node_id, argv[0]) != 0) return JS_FALSE;

    auto* node = FindNodeById(opaque, node_id);
    if (node == nullptr) return JS_FALSE;

    const auto angles = ReadDynamicValueFromJS(context, argv[1], WPDynamicValue::Type::Float3);
    if (! angles.has_value()) return JS_FALSE;

    // rotateObjectSpace is called from authored SceneScript, where angle deltas are degrees. The
    // SceneNode rotation accumulator is radian-based, so convert before adding the delta.
    const auto runtime_angles = ConvertFloat3Scale(*angles, kSceneScriptDegreesToRadians);
    std::array<float, 3> delta {};
    if (! runtime_angles.tryGet(&delta)) return JS_FALSE;

    const auto& current = node->Rotation();
    node->SetRotation(
        Eigen::Vector3f { current.x() + delta[0], current.y() + delta[1], current.z() + delta[2] });
    return JS_TRUE;
}

void SetJSProperty(JSContext* context, JSValueConst object, const char* name,
                   const WPScriptValue& value) {
    JS_SetPropertyStr(context, object, name, ScriptValueToJS(context, value));
}

void UpdateJSNumericArray(JSContext* context, JSValueConst target,
                          const std::vector<float>& values) {
    for (uint32_t index = 0; index < values.size(); index++) {
        JS_SetPropertyUint32(
            context, target, index, JS_NewFloat64(context, values[static_cast<size_t>(index)]));
    }
}

JSValue CreateJSFloat32Array(JSContext* context, const std::vector<float>& values) {
    JSValue length_arg = JS_NewUint32(context, static_cast<uint32_t>(values.size()));
    JSValue array      = JS_NewTypedArray(context, 1, &length_arg, JS_TYPED_ARRAY_FLOAT32);
    JS_FreeValue(context, length_arg);
    if (JS_IsException(array)) return array;

    if (! values.empty() && ! UpdateJSFloat32Array(context, array, values)) {
        JS_FreeValue(context, array);
        return JS_EXCEPTION;
    }
    return array;
}

bool UpdateJSFloat32Array(JSContext* context, JSValueConst target,
                          std::span<const float> values) {
    if (JS_GetTypedArrayType(target) != JS_TYPED_ARRAY_FLOAT32) return false;

    size_t  byte_offset       = 0;
    size_t  byte_length       = 0;
    size_t  bytes_per_element = 0;
    JSValue buffer =
        JS_GetTypedArrayBuffer(context, target, &byte_offset, &byte_length, &bytes_per_element);
    if (JS_IsException(buffer)) return false;

    if (bytes_per_element != sizeof(float) || (!values.empty() && byte_length != values.size_bytes())) {
        JS_FreeValue(context, buffer);
        return false;
    }

    size_t   buffer_size = 0;
    uint8_t* raw_buffer  = JS_GetArrayBuffer(context, &buffer_size, buffer);
    if (raw_buffer == nullptr || byte_offset + byte_length > buffer_size) {
        JS_FreeValue(context, buffer);
        return false;
    }

    auto* dest = reinterpret_cast<float*>(raw_buffer + byte_offset);
    if (values.empty()) std::fill_n(dest, byte_length / sizeof(float), 0.0f);
    else std::copy(values.begin(), values.end(), dest);
    JS_FreeValue(context, buffer);
    return true;
}

void UpdateAudioBufferBindings(WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->runtime.context == nullptr) return;

    // The host has already computed all resolutions once for the frame.
    // Only the script-owned arrays need a copy of the shared spectrum.
    JSContext* context = opaque->runtime.context;
    for (const auto& binding : opaque->audio_buffers) {
        const auto spectrum = opaque->external_audio.cache.get(binding.resolution);
        UpdateJSFloat32Array(context, binding.left, spectrum.left);
        UpdateJSFloat32Array(context, binding.right, spectrum.right);
        UpdateJSFloat32Array(context, binding.average, spectrum.average);
    }
}

bool ApplyPropertyAnimationInstance(WPSceneScriptHost::Opaque* opaque,
                                    PropertyAnimationInstance& animation) {
    if (opaque == nullptr || animation.registration.animation == nullptr) return false;

    const auto raw_value = EvaluatePropertyAnimation(*animation.registration.animation,
                                                     animation.state,
                                                     animation.registration.base_value,
                                                     animation.registration.value_type);
    if (! raw_value.has_value()) return false;

    return ApplyRegistrationValue(opaque, animation.registration, *raw_value);
}

void DispatchAnimationEvent(WPSceneScriptHost::Opaque* opaque,
                            const WPPropertyAnimationTrigger& trigger) {
    const auto* animation = FindPropertyAnimation(opaque, trigger.animation_id);
    if (!animation) return;
    const auto& registration = animation->registration;
    if (!registration.animation || trigger.event_index >= registration.animation->events.size())
        return;

    const auto found = std::ranges::find_if(opaque->instances, [&](const auto& instance) {
        return instance->initialized &&
               instance->registration.property_name == registration.property_name &&
               SameRegistrationTarget(instance->registration, registration);
    });
    if (found == opaque->instances.end()) return;
    auto& instance = **found;
    auto* context = opaque->runtime.context;
    JSValue callback = JS_GetPropertyStr(context, instance.exports, "animationEvent");
    if (!JS_IsFunction(context, callback)) {
        JS_FreeValue(context, callback);
        return;
    }

    const auto instance_id = instance.instance_id;
    const auto current = ReadRegistrationValue(opaque, registration).value_or(instance.current_value);
    const auto value = ToScriptFacingRegistrationValue(registration, current).toScriptValue();
    const auto& marker = registration.animation->events[trigger.event_index];
    JSValue event = JS_NewObject(context);
    JS_SetPropertyStr(context, event, "name",
                      JS_NewStringLen(context, marker.name.data(), marker.name.size()));
    JS_SetPropertyStr(context, event, "frame", JS_NewFloat64(context, marker.frame));
    JSValue args[] { event, value ? ScriptValueToJS(context, *value) : JS_UNDEFINED };
    const auto previous = opaque->current_running_instance;
    opaque->current_running_instance = instance_id;
    JSValue result = JS_Call(context, callback, JS_UNDEFINED, 2, args);
    opaque->current_running_instance = previous;
    JS_FreeValue(context, args[0]);
    JS_FreeValue(context, args[1]);
    JS_FreeValue(context, callback);

    // The event can remove its own layer or create new timelines. None of the
    // earlier references to the instance or registration are valid across JS_Call.
    if (JS_IsException(result)) {
        LogQuickJSException(context, "animationEvent");
    } else if (auto* live = FindInstance(opaque, instance_id); live && !JS_IsUndefined(result)) {
        if (const auto updated = ReadRegistrationResult(
                context, live->registration, result, current.type())) {
            const auto runtime = FromScriptFacingRegistrationValue(live->registration, *updated);
            ApplyRegistrationValue(opaque, live->registration, runtime);
        }
    }
    JS_FreeValue(context, result);
}

void UpdatePropertyAnimations(WPSceneScriptHost::Opaque* opaque, double frame_time,
                              double time_of_day) {
    if (opaque == nullptr) return;

    std::vector<WPPropertyAnimationTrigger> triggers;
    for (auto& animation : opaque->property_animations) {
        if (animation.registration.animation == nullptr) continue;
        AdvancePropertyAnimationState(
            *animation.registration.animation, animation.state, frame_time, time_of_day, &triggers);
        ApplyPropertyAnimationInstance(opaque, animation);
    }
    // Finish advancing all clocks before allowing callbacks to seek, pause or
    // destroy them. A callback that starts another timeline takes effect next tick.
    for (const auto& trigger : triggers) DispatchAnimationEvent(opaque, trigger);
}

CursorPositionState ComputeCursorPositionState(const WPSceneScriptHost::Opaque* opaque) {
    CursorPositionState state;
    if (opaque == nullptr || opaque->scene == nullptr) return state;

    const float normalized_x = std::clamp(opaque->scene->mousePositionNormalized[0], 0.0f, 1.0f);
    const float normalized_y = std::clamp(opaque->scene->mousePositionNormalized[1], 0.0f, 1.0f);
    state.ndc_x = normalized_x * 2.0 - 1.0;
    state.ndc_y = 1.0 - normalized_y * 2.0;
    // Cursor pixels and screenResolution share the physical output coordinate frame from
    // host construction onward, including values retained by module and init callbacks.
    const float screen_w = static_cast<float>(opaque->screen_size[0]);
    const float screen_h = static_cast<float>(opaque->screen_size[1]);
    const float screen_x = normalized_x * screen_w;
    const float screen_y = normalized_y * screen_h;

    // World-space cursor defaults stay in canvas coordinates (scene ortho): orthographic layer
    // origins live in that frame, independent of the physical output size above.
    double             world_x          = normalized_x * static_cast<double>(opaque->scene->ortho[0]);
    double             world_y          = (1.0 - normalized_y) * static_cast<double>(opaque->scene->ortho[1]);
    double             world_z          = 0.0;
    const SceneCamera* view_camera      = opaque->scene->activeCamera;
    const bool         perspective_view = ! opaque->scene->cameraOrthographic &&
                                  view_camera != nullptr && view_camera->IsPerspective();
    if (perspective_view) {
        // Perspective scenes give scripts a world-space cursor by intersecting the view ray
        // with the far-clip plane: the full screen height then spans 2*tan(fov/2)*farz world
        // units, which is the range wallpaper drag scripts calibrate against.
        const double ndc_x   = normalized_x * 2.0 - 1.0;
        const double ndc_y   = 1.0 - normalized_y * 2.0;
        const double fov_rad = view_camera->Fov() * (EIGEN_PI / 180.0);
        const double tan_v   = std::tan(fov_rad * 0.5);
        const double far_z   = view_camera->FarClip();

        const Eigen::Vector3d eye     = view_camera->GetPosition();
        const Eigen::Vector3d forward = view_camera->GetDirection().normalized();
        Eigen::Vector3d       up      = view_camera->GetUp();
        Eigen::Vector3d       right   = forward.cross(up);
        if (right.squaredNorm() > 1e-12) {
            right.normalize();
            up = right.cross(forward);

            const Eigen::Vector3d world =
                eye + forward * far_z + right * (ndc_x * tan_v * view_camera->Aspect() * far_z) +
                up * (ndc_y * tan_v * far_z);
            world_x           = world.x();
            world_y           = world.y();
            world_z           = world.z();
            state.ndc_x       = ndc_x;
            state.ndc_y       = ndc_y;
            state.perspective = true;
        }
    }

    if (! state.perspective) {
        const SceneCamera* camera           = opaque->scene->activeCamera;
        const auto         global_camera_it = opaque->scene->cameras.find("global");
        if (global_camera_it != opaque->scene->cameras.end() && global_camera_it->second) {
            camera = global_camera_it->second.get();
        }
        if (camera != nullptr) {
            const Eigen::Vector3d camera_pos = camera->GetPosition();
            const double          left       = camera_pos.x() - camera->Width() / 2.0;
            const double          top        = camera_pos.y() + camera->Height() / 2.0;
            world_x                          = left + normalized_x * camera->Width();
            world_y                          = top - normalized_y * camera->Height();
        }
    }

    state.screen_x = screen_x;
    state.screen_y = screen_y;
    state.world_x  = world_x;
    state.world_y  = world_y;
    state.world_z  = world_z;
    return state;
}

void UpdateInputState(WPSceneScriptHost::Opaque* opaque) {
    if (opaque == nullptr || opaque->scene == nullptr || opaque->runtime.context == nullptr ||
        JS_IsUndefined(opaque->input)) {
        return;
    }

    JSContext* context = opaque->runtime.context;
    const auto cursor  = ComputeCursorPositionState(opaque);

    auto set_vec2 = [context](JSValueConst object, double x, double y) {
        JS_SetPropertyStr(context, object, "x", JS_NewFloat64(context, x));
        JS_SetPropertyStr(context, object, "y", JS_NewFloat64(context, y));
    };
    auto set_vec3 = [context](JSValueConst object, double x, double y, double z) {
        JS_SetPropertyStr(context, object, "x", JS_NewFloat64(context, x));
        JS_SetPropertyStr(context, object, "y", JS_NewFloat64(context, y));
        JS_SetPropertyStr(context, object, "z", JS_NewFloat64(context, z));
    };

    JSValue cursor_world  = JS_GetPropertyStr(context, opaque->input, "cursorWorldPosition");
    JSValue cursor_screen = JS_GetPropertyStr(context, opaque->input, "cursorScreenPosition");
    set_vec3(cursor_world, cursor.world_x, cursor.world_y, cursor.world_z);
    set_vec2(cursor_screen, cursor.screen_x, cursor.screen_y);
    JS_SetPropertyStr(context,
                      opaque->input,
                      "cursorLeftDown",
                      JS_NewBool(context, opaque->scene->cursorLeftDown));
    JS_FreeValue(context, cursor_world);
    JS_FreeValue(context, cursor_screen);
}

bool AreUserPropertiesEqual(const UserProperty& lhs, const UserProperty& rhs) {
    if (lhs.condition != rhs.condition || lhs.is_boolean != rhs.is_boolean) return false;

    if (const auto* lhs_string = std::get_if<std::string>(&lhs.value)) {
        if (const auto* rhs_string = std::get_if<std::string>(&rhs.value)) {
            // Notifications carry the authored string itself. Numeric coercion and
            // whitespace folding belong to expression evaluation: using them here
            // would hide a changed combo choice even though its callback value differs.
            return *lhs_string == *rhs_string;
        }
    }
    return AreUserPropertyValuesEqual(lhs.value, rhs.value);
}

void UpdateGeneralSettingsObject(JSContext* context, JSValueConst target,
                                 const std::unordered_map<std::string, std::string>& settings,
                                 std::unordered_set<std::string>&                    known_names) {
    std::vector<std::string> removed_names;
    removed_names.reserve(known_names.size());
    for (const auto& name : known_names) {
        if (settings.count(name) == 0) removed_names.push_back(name);
    }
    for (const auto& name : removed_names) {
        JSAtom atom = JS_NewAtom(context, name.c_str());
        JS_DeleteProperty(context, target, atom, 0);
        JS_FreeAtom(context, atom);
        known_names.erase(name);
    }

    for (const auto& [name, value] : settings) {
        JS_SetPropertyStr(context, target, name.c_str(), JS_NewString(context, value.c_str()));
        known_names.insert(name);
    }
}

void UpdateScriptOptions(JSContext* context, const ScriptInstance& instance,
                         const UserPropertyMap& properties, const WPScriptEvaluationContext& base) {
    const auto& options = instance.registration.setting.script_properties;
    if (options.empty() || JS_IsUndefined(instance.exports)) return;

    JSValue values = JS_NewObjectProto(context, JS_NULL);
    for (const auto& [name, option] : options) {
        // Direct bindings supply the user value without first casting it to the
        // saved literal's type. Conditional bindings still select their authored
        // branch, and disabled or missing controls restore the authored fallback.
        if (option->hasUserBinding() && option->property->condition.empty()) {
            const auto& key = option->property->name;
            const auto* entry = FindUserPropertyEntry(&properties, key);
            if (entry && IsUserPropertyEnabled(key, &properties)) {
                SetJSProperty(context, values, name.c_str(), UserPropertyToScriptValue(*entry));
                continue;
            }
        }
        const auto fallback = option->evaluate(&properties, nullptr, base).toScriptValue();
        if (fallback) SetJSProperty(context, values, name.c_str(), *fallback);
    }

    JSValue setter = JS_GetPropertyStr(context, instance.exports, "setScriptProperties");
    JSValue result = JS_Call(context, setter, JS_UNDEFINED, 1, &values);
    if (JS_IsException(result)) LogQuickJSException(context, "setScriptProperties");
    JS_FreeValue(context, result);
    JS_FreeValue(context, setter);
    JS_FreeValue(context, values);
}

void UpdateUserPropertyObject(JSContext* context, JSValueConst target,
                              const UserPropertyMap&           properties,
                              std::unordered_set<std::string>& known_names) {
    std::vector<std::string> removed_names;
    removed_names.reserve(known_names.size());
    for (const auto& name : known_names) {
        if (properties.count(name) == 0) removed_names.push_back(name);
    }
    for (const auto& name : removed_names) {
        JSAtom atom = JS_NewAtom(context, name.c_str());
        JS_DeleteProperty(context, target, atom, 0);
        JS_FreeAtom(context, atom);
        known_names.erase(name);
    }

    for (const auto& [name, property] : properties) {
        SetJSProperty(context, target, name.c_str(), UserPropertyToScriptValue(property));
        known_names.insert(name);
    }
}

JSValue MakeChangedUserProperties(JSContext* context, const UserPropertyMap& current,
                                  const UserPropertyMap* previous) {
    JSValue object = JS_NewObject(context);
    for (const auto& [name, property] : current) {
        bool changed = previous == nullptr;
        if (! changed) {
            const auto previous_it = previous->find(name);
            changed                = previous_it == previous->end() ||
                                     ! AreUserPropertiesEqual(property, previous_it->second);
        }
        if (! changed) continue;

        SetJSProperty(context, object, name.c_str(), UserPropertyToScriptValue(property));
    }
    return object;
}

JSValue MakeChangedGeneralSettings(JSContext*                                          context,
                                   const std::unordered_map<std::string, std::string>& current,
                                   const std::unordered_map<std::string, std::string>* previous) {
    JSValue object = JS_NewObject(context);
    for (const auto& [name, value] : current) {
        bool changed = previous == nullptr;
        if (! changed) {
            const auto previous_it = previous->find(name);
            changed                = previous_it == previous->end() || previous_it->second != value;
        }
        if (! changed) continue;
        JS_SetPropertyStr(context, object, name.c_str(), JS_NewString(context, value.c_str()));
    }
    return object;
}

nlohmann::json* ResolveLocalStorageBucket(WPSceneScriptHost::Opaque* opaque,
                                          LocalStorageLocation       location) {
    if (opaque == nullptr) return nullptr;
    return location == LocalStorageLocation::Global ? &opaque->local_storage_global
                                                    : &opaque->local_storage_screen;
}

bool ShouldKeepScriptAuthoredInitialValue(const WPSceneScriptRegistration& registration) {
    if (registration.target_kind != WPSceneScriptTargetKind::Layer) return false;

    constexpr std::array<std::string_view, 3> kAuthoredBaseLayerProperties {
        "visible",
        "origin",
        "scale",
    };

    // Wallpaper Engine gives property scripts their authored/user-resolved base value during
    // init(), before script updates derive the live layer value from that base.
    // Transform scripts commonly keep this init() input as their base for applyUserProperties()
    // formulas, so replacing origin/scale with renderer-resolved values makes later user-property
    // deltas accumulate from the wrong coordinate space.
    return std::any_of(kAuthoredBaseLayerProperties.begin(),
                       kAuthoredBaseLayerProperties.end(),
                       [&](std::string_view property_name) {
                           return registration.property_name == property_name;
                       });
}

void ReleaseInitialScriptPrograms(WPSceneScriptHost::Opaque& opaque) {
    for (auto& [source, program] : opaque.initial_script_programs) {
        FreeJSValue(opaque.runtime.context, program);
    }
    opaque.initial_script_programs.clear();
}

JSValue CreateScriptFactory(WPSceneScriptHost::Opaque& opaque, const ScriptInstance& instance) {
    JSContext* context = opaque.runtime.context;
    const auto& source = instance.registration.setting.script;
    std::chrono::steady_clock::time_point started;
    if constexpr (diagnostics::Enabled) started = std::chrono::steady_clock::now();

    const auto retained = opaque.initial_script_programs.find(source);
    const bool reused = retained != opaque.initial_script_programs.end();
    size_t compiled_bytes = 0;
    JSValue program;
    if (reused) {
        program = JS_DupValue(context, retained->second);
    } else {
        const auto wrapped = BuildPersistentScript(source);
        if constexpr (diagnostics::Enabled) compiled_bytes = wrapped.size();
        program = JS_Eval(context, wrapped.c_str(), wrapped.size(), "<scene-script-factory>",
                          JS_EVAL_TYPE_GLOBAL | JS_EVAL_FLAG_COMPILE_ONLY);
        if (!JS_IsException(program) && opaque.initializing) {
            opaque.initial_script_programs.emplace(source, JS_DupValue(context, program));
        }
    }

    // QuickJS consumes this program reference and creates a fresh factory function.
    // Calling that factory below still evaluates each owner's module in a new closure,
    // with its own environment, module variables, callbacks and lifecycle. Only immutable compiled
    // code is shared; failed compilations are not retained, so every owner keeps its error.
    JSValue factory = JS_IsException(program) ? program : JS_EvalFunction(context, program);
    if constexpr (diagnostics::Enabled) {
        const double duration_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
        LOG_INFO("SceneScriptCompile: instance=%u source-key=%016llx source-bytes=%zu "
                 "factory-bytes=%zu reused=%s duration=%.3fms",
                 instance.instance_id,
                 static_cast<unsigned long long>(std::hash<std::string_view>{}(source)),
                 source.size(), compiled_bytes, reused ? "true" : "false", duration_ms);
    }
    return factory;
}

bool InitializeScriptInstance(WPSceneScriptHost::Opaque* opaque, ScriptInstance& instance) {
    if (opaque == nullptr || opaque->runtime.context == nullptr || opaque->scene == nullptr)
        return false;

    JSContext* context = opaque->runtime.context;
    JSValue    global  = JS_GetGlobalObject(context);

    WPScriptEvaluationContext base_context;
    base_context.canvas_size = {
        static_cast<double>(opaque->scene->ortho[0]),
        static_cast<double>(opaque->scene->ortho[1]),
    };

    if (! opaque->initialized) {
        // During the initial scene bootstrap, Wallpaper Engine exposes the authored property value
        // to init() first and dispatches user-property overrides afterwards. Keeping that order
        // prevents init-time script side effects from seeing inactive conditional branches too
        // early, while ApplyUserProperties() below still installs the user's actual value before
        // the first frame update.
        instance.current_value = instance.registration.setting.value;
    } else if (instance.registration.setting.hasUserBinding()) {
        instance.current_value = EvaluateRegistrationSetting(
            instance.registration, &opaque->user_properties, base_context);
    } else {
        instance.current_value =
            instance.registration.setting.evaluate(&opaque->user_properties, nullptr, base_context);
    }
    const bool keep_script_base_value =
        ShouldKeepScriptAuthoredInitialValue(instance.registration);
    if (! keep_script_base_value) {
        if (const auto animated_value = ReadRegistrationValue(opaque, instance.registration);
            animated_value.has_value()) {
            instance.current_value = *animated_value;
        }
    }

    FreeJSValue(context, instance.script_properties);
    instance.script_properties = JS_NewObject(context);
    for (const auto& [name, setting] : instance.registration.setting.script_properties) {
        // Populate script options from authored values before init(). Scene bootstrap installs
        // user overrides in its later property-dispatch phase; scripts created in a running scene
        // retain these options until a real property notification. Resolving those bindings here
        // would expose them to init before that event and change init-time shared state.
        const auto script_value = setting->value.toScriptValue();
        if (! script_value.has_value()) continue;
        SetJSProperty(context, instance.script_properties, name.c_str(), *script_value);
    }

    JSValue env = JS_NewObject(context);
    JS_SetPropertyStr(context, env, "native", JS_DupValue(context, opaque->native_bridge));
    JS_SetPropertyStr(context, env, "engineBase", JS_DupValue(context, opaque->engine_base));
    JS_SetPropertyStr(context, env, "shared", JS_DupValue(context, opaque->shared));
    JS_SetPropertyStr(context, env, "console", JS_DupValue(context, opaque->console));
    JS_SetPropertyStr(context, env, "input", JS_DupValue(context, opaque->input));
    JS_SetPropertyStr(
        context, env, "generalSettings", JS_DupValue(context, opaque->general_settings_object));
    JS_SetPropertyStr(context, env, "scene", JS_DupValue(context, opaque->scene_object));
    JS_SetPropertyStr(
        context, env, "scriptProperties", JS_DupValue(context, instance.script_properties));
    JS_SetPropertyStr(context,
                      env,
                      "instanceId",
                      JS_NewInt32(context, static_cast<int32_t>(instance.instance_id)));
    JS_SetPropertyStr(
        context, env, "nodeId", JS_NewInt32(context, instance.registration.object_id));
    JS_SetPropertyStr(context,
                      env,
                      "propertyName",
                      JS_NewStringLen(context,
                                      instance.registration.property_name.data(),
                                      instance.registration.property_name.size()));
    JS_SetPropertyStr(context,
                      env,
                      "objectKind",
                      JS_NewString(context, TargetKindName(instance.registration.target_kind)));
    JS_SetPropertyStr(
        context,
        env,
        "objectIndex",
        JS_NewInt32(context, static_cast<int32_t>(instance.registration.target_index)));

    JS_SetPropertyStr(context, global, "__sceneScriptEnv", JS_DupValue(context, env));

    JSValue factory = CreateScriptFactory(*opaque, instance);
    if (JS_IsException(factory)) {
        LOG_ERROR("QuickJS compile context: %s",
                  DescribeScriptInstance(opaque, instance.instance_id).c_str());
        LogQuickJSException(context, "compile");
        JS_FreeValue(context, factory);
        JS_FreeValue(context, env);
        JS_SetPropertyStr(context, global, "__sceneScriptEnv", JS_UNDEFINED);
        JS_FreeValue(context, global);
        return false;
    }

    JSValue exports;
    {
        ScopedSceneScriptPhase phase(*opaque, SceneScriptExecutionPhase::GlobalEvaluation);
        exports = JS_Call(context, factory, JS_UNDEFINED, 1, &env);
    }
    JS_FreeValue(context, factory);
    JS_FreeValue(context, env);
    JS_SetPropertyStr(context, global, "__sceneScriptEnv", JS_UNDEFINED);
    if (JS_IsException(exports)) {
        LogQuickJSException(context, "instantiate");
        JS_FreeValue(context, exports);
        JS_FreeValue(context, global);
        return false;
    }

    FreeJSValue(context, instance.exports);
    FreeJSValue(context, instance.init_fn);
    FreeJSValue(context, instance.update_fn);
    FreeJSValue(context, instance.apply_user_properties_fn);
    FreeJSValue(context, instance.apply_general_settings_fn);
    FreeJSValue(context, instance.cursor_enter_fn);
    FreeJSValue(context, instance.cursor_leave_fn);
    FreeJSValue(context, instance.cursor_move_fn);
    FreeJSValue(context, instance.cursor_down_fn);
    FreeJSValue(context, instance.cursor_up_fn);
    FreeJSValue(context, instance.cursor_click_fn);
    FreeJSValue(context, instance.media_thumbnail_changed_fn);
    FreeJSValue(context, instance.media_properties_changed_fn);
    FreeJSValue(context, instance.media_playback_changed_fn);
    FreeJSValue(context, instance.destroy_fn);
    FreeJSValue(context, instance.resize_screen_fn);

    instance.exports                  = exports;
    instance.init_fn                  = JS_GetPropertyStr(context, exports, "init");
    instance.update_fn                = JS_GetPropertyStr(context, exports, "update");
    instance.apply_user_properties_fn = JS_GetPropertyStr(context, exports, "applyUserProperties");
    instance.apply_general_settings_fn =
        JS_GetPropertyStr(context, exports, "applyGeneralSettings");
    instance.cursor_enter_fn = JS_GetPropertyStr(context, exports, "cursorEnter");
    instance.cursor_leave_fn = JS_GetPropertyStr(context, exports, "cursorLeave");
    instance.cursor_move_fn  = JS_GetPropertyStr(context, exports, "cursorMove");
    instance.cursor_down_fn  = JS_GetPropertyStr(context, exports, "cursorDown");
    instance.cursor_up_fn    = JS_GetPropertyStr(context, exports, "cursorUp");
    instance.cursor_click_fn = JS_GetPropertyStr(context, exports, "cursorClick");
    instance.media_thumbnail_changed_fn =
        JS_GetPropertyStr(context, exports, "mediaThumbnailChanged");
    instance.media_properties_changed_fn =
        JS_GetPropertyStr(context, exports, "mediaPropertiesChanged");
    instance.media_playback_changed_fn =
        JS_GetPropertyStr(context, exports, "mediaPlaybackChanged");
    instance.destroy_fn       = JS_GetPropertyStr(context, exports, "destroy");
    instance.resize_screen_fn = JS_GetPropertyStr(context, exports, "resizeScreen");
    instance.initialized      = false;

    JS_FreeValue(context, global);
    return true;
}

bool RunScriptInstanceInit(WPSceneScriptHost::Opaque* opaque, ScriptInstance& instance) {
    if (opaque == nullptr || JS_IsUndefined(instance.exports) || instance.initialized) return true;

    ScopedSceneScriptPhase phase(*opaque, SceneScriptExecutionPhase::Callback);
    JSContext* context = opaque->runtime.context;
    if (! JS_IsUndefined(instance.init_fn)) {
        JSValue result       = JS_UNDEFINED;
        instance.initialized = true;
        const auto script_facing_value =
            ToScriptFacingRegistrationValue(instance.registration, instance.current_value);
        if (const auto script_value = script_facing_value.toScriptValue(); script_value.has_value()) {
            JSValue arg = ScriptValueToJS(context, *script_value);
            result      = JS_Call(context, instance.init_fn, JS_UNDEFINED, 1, &arg);
            JS_FreeValue(context, arg);
        } else {
            result = JS_Call(context, instance.init_fn, JS_UNDEFINED, 0, nullptr);
        }
        if (JS_IsException(result)) {
            LOG_ERROR("QuickJS init context: %s",
                      DescribeScriptInstance(opaque, instance.instance_id).c_str());
            LogQuickJSException(context, "init");
            // A failed init leaves authored module-scope state only partially assigned. Keep the
            // instance disabled after logging the real init exception so FrameBegin() does not run
            // update() against undefined setup variables and turn one root cause into per-frame
            // SceneScript noise.
            instance.initialized = false;
            JS_FreeValue(context, result);
            return false;
        } else if (! JS_IsUndefined(result)) {
            const auto value = ReadRegistrationResult(
                context, instance.registration, result, instance.current_value.type());
            if (value.has_value()) {
                const auto runtime_value =
                    FromScriptFacingRegistrationValue(instance.registration, *value);
                instance.current_value = runtime_value;
                ApplyRegistrationValue(opaque, instance.registration, runtime_value);
            }
        }
        // An undefined result does not replace the property. The init callback may have
        // written its bound property directly, so reapplying the pre-call snapshot here
        // would erase that write. FrameBegin reads the live property before the next update.
        JS_FreeValue(context, result);
        return true;
    }

    instance.initialized = true;
    ApplyRegistrationValue(opaque, instance.registration, instance.current_value);
    return true;
}

} // namespace

std::optional<std::string> ResolveSceneScriptAssetFile(const Scene* scene, JSContext* context,
                                                       JSValueConst value) {
    const auto json = JsonFromJS(context, value);
    if (! json) return std::nullopt;
    const auto handle = ReadScriptAssetHandle(*json);
    if (! handle) return std::nullopt;
    return ResolveScriptAssetFile(scene, *handle);
}

WPSceneScriptHost::WPSceneScriptHost(Scene* scene, int32_t output_width, int32_t output_height)
    : m_scene(scene), m_impl(new Opaque()) {
    m_impl->scene           = scene;
    // Modules and init callbacks can retain screen dimensions and cursor coordinates for
    // later motion/layout calculations. Publish the physical output before any script runs;
    // changing its coordinate frame after init would invent movement on the first update.
    // The authored canvas remains a separate scene-space input.
    m_impl->screen_size = { output_width, output_height };
    m_impl->runtime.runtime = JS_NewRuntime();
    if (m_impl->runtime.runtime == nullptr) {
        LOG_ERROR("failed to create SceneScript QuickJS runtime");
        return;
    }

    m_impl->runtime.context = JS_NewContext(m_impl->runtime.runtime);
    if (m_impl->runtime.context == nullptr) {
        LOG_ERROR("failed to create SceneScript QuickJS context");
        JS_FreeRuntime(m_impl->runtime.runtime);
        m_impl->runtime.runtime = nullptr;
        return;
    }

    JSContext* context = m_impl->runtime.context;
    JS_SetContextOpaque(context, m_impl);

    // Install value classes before marshalling engine fields, input state or the first script's
    // properties. Vector copy constructors distinguish actual Vec instances from ordinary
    // objects, so native values must have their final script identity from their first exposure.
    JSValue vector_prelude = JS_Eval(context,
                                    kSceneScriptVectorPrelude.data(),
                                    kSceneScriptVectorPrelude.size(),
                                    "<scene-script-vectors>",
                                    JS_EVAL_TYPE_GLOBAL);
    if (JS_IsException(vector_prelude)) LogQuickJSException(context, "vector-prelude");
    JS_FreeValue(context, vector_prelude);

    // Install the shared matrix types once per realm, before compiling callbacks or creating
    // native query results. Its methods must remain independent of any one layer's closure.
    JSValue matrix_prelude = JS_Eval(context,
                                    kSceneScriptMat3Prelude.data(),
                                    kSceneScriptMat3Prelude.size(),
                                    "<scene-script-mat3>",
                                    JS_EVAL_TYPE_GLOBAL);
    if (JS_IsException(matrix_prelude)) LogQuickJSException(context, "matrix-prelude");
    JS_FreeValue(context, matrix_prelude);

    JSValue matrix4_prelude = JS_Eval(context,
                                     kSceneScriptMat4Prelude.data(),
                                     kSceneScriptMat4Prelude.size(),
                                     "<scene-script-mat4>",
                                     JS_EVAL_TYPE_GLOBAL);
    if (JS_IsException(matrix4_prelude)) LogQuickJSException(context, "matrix4-prelude");
    JS_FreeValue(context, matrix4_prelude);

    if (determinism::FixedEpoch() || determinism::RandomSeed()) {
        // Install the pinned Date/performance/Math.random replacements before any wallpaper
        // script is compiled so every script observes the same built-ins from its first statement.
        const std::string prelude =
            BuildDeterministicPrelude(determinism::FixedEpoch(), determinism::RandomSeed());
        JSValue result = JS_Eval(context,
                                 prelude.c_str(),
                                 prelude.size(),
                                 "<scene-script-deterministic-prelude>",
                                 JS_EVAL_TYPE_GLOBAL);
        if (JS_IsException(result)) LogQuickJSException(context, "deterministic-prelude");
        JS_FreeValue(context, result);
    }

    m_impl->shared                  = JS_NewObject(context);
    m_impl->engine_base             = JS_NewObject(context);
    m_impl->console                 = JS_NewObject(context);
    m_impl->input                   = JS_NewObject(context);
    m_impl->general_settings_object = JS_NewObject(context);
    m_impl->scene_object            = JS_NewObject(context);
    m_impl->native_bridge           = JS_NewObject(context);
    m_impl->user_properties_object  = JS_NewObject(context);
    RegisterSceneModelDataBindings(*m_impl);
    RegisterSceneMaterialObjectBindings(*m_impl);
    m_impl->user_properties = m_scene != nullptr ? m_scene->userProperties : UserPropertyMap {};
    m_impl->dispatched_user_properties  = m_impl->user_properties;
    m_impl->general_settings            = BuildInitialGeneralSettings();
    m_impl->dispatched_general_settings = m_impl->general_settings;

    JS_SetPropertyStr(
        context, m_impl->console, "log", JS_NewCFunction(context, NativeConsoleLog, "log", 1));
    JS_SetPropertyStr(
        context, m_impl->console, "info", JS_NewCFunction(context, NativeConsoleLog, "info", 1));
    JS_SetPropertyStr(
        context, m_impl->console, "warn", JS_NewCFunction(context, NativeConsoleError, "warn", 1));
    JS_SetPropertyStr(
        context, m_impl->console, "error", JS_NewCFunction(context, NativeConsoleError, "error", 1));

    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getLayerPropertyById",
                      JS_NewCFunction(context, NativeGetLayerProperty, "getLayerPropertyById", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "setLayerPropertyById",
                      JS_NewCFunction(context, NativeSetLayerProperty, "setLayerPropertyById", 3));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "hasLayerMember",
                      JS_NewCFunction(context, NativeHasLayerMember, "hasLayerMember", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "hasEffect",
                      JS_NewCFunction(context, NativeHasEffect, "hasEffect", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "hasEffectMember",
                      JS_NewCFunction(context, NativeHasEffectMember, "hasEffectMember", 3));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getEffectProperty",
                      JS_NewCFunction(context, NativeGetEffectProperty, "getEffectProperty", 3));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "setEffectProperty",
                      JS_NewCFunction(context, NativeSetEffectProperty, "setEffectProperty", 4));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "effectCall",
                      JS_NewCFunction(context, NativeEffectCall, "effectCall", 3));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "hasEffectMaterial",
                      JS_NewCFunction(context, NativeHasEffectMaterial, "hasEffectMaterial", 3));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "getEffectMaterialPropertyNames",
        JS_NewCFunction(context, NativeGetEffectMaterialPropertyNames, "getEffectMaterialPropertyNames", 3));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "hasEffectMaterialMember",
        JS_NewCFunction(context, NativeHasEffectMaterialMember, "hasEffectMaterialMember", 4));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "getEffectMaterialProperty",
        JS_NewCFunction(context, NativeGetEffectMaterialProperty, "getEffectMaterialProperty", 4));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "setEffectMaterialProperty",
        JS_NewCFunction(context, NativeSetEffectMaterialProperty, "setEffectMaterialProperty", 5));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getScriptMaterialPropertyNames",
                      JS_NewCFunction(context, NativeGetScriptMaterialPropertyNames, "getScriptMaterialPropertyNames", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getScriptMaterialProperty",
                      JS_NewCFunction(context, NativeGetScriptMaterialProperty, "getScriptMaterialProperty", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "setScriptMaterialProperty",
                      JS_NewCFunction(context, NativeSetScriptMaterialProperty, "setScriptMaterialProperty", 3));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getLayerRelation",
                      JS_NewCFunction(context, NativeGetLayerRelation, "getLayerRelation", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getLayerChildren",
                      JS_NewCFunction(context, NativeGetLayerChildren, "getLayerChildren", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getSceneProperty",
                      JS_NewCFunction(context, NativeGetSceneProperty, "getSceneProperty", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "setSceneProperty",
                      JS_NewCFunction(context, NativeSetSceneProperty, "setSceneProperty", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "hasSceneMember",
                      JS_NewCFunction(context, NativeHasSceneMember, "hasSceneMember", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getSceneLayerCount",
                      JS_NewCFunction(context, NativeGetSceneLayerCount, "getSceneLayerCount", 0));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "enumerateSceneLayers",
        JS_NewCFunction(context, NativeEnumerateSceneLayers, "enumerateSceneLayers", 0));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getSceneLayer",
                      JS_NewCFunction(context, NativeGetSceneLayer, "getSceneLayer", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "destroySceneLayer",
                      JS_NewCFunction(context, NativeDestroySceneLayer, "destroySceneLayer", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "createSceneLayer",
                      JS_NewCFunction(context, NativeCreateSceneLayer, "createSceneLayer", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "sortSceneLayer",
                      JS_NewCFunction(context, NativeSortSceneLayer, "sortSceneLayer", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "getSceneLayerIndex",
                      JS_NewCFunction(context, NativeGetSceneLayerIndex, "getSceneLayerIndex", 1));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "getInitialSceneLayerConfig",
        JS_NewCFunction(
            context, NativeGetInitialSceneLayerConfig, "getInitialSceneLayerConfig", 1));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "resolveSceneAnimation",
        JS_NewCFunction(context, NativeResolveSceneAnimation, "resolveSceneAnimation", 1));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "resolveLayerAnimation",
        JS_NewCFunction(context, NativeResolveLayerAnimation, "resolveLayerAnimation", 2));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "resolvePropertyAnimation",
        JS_NewCFunction(context, NativeResolvePropertyAnimation, "resolvePropertyAnimation", 2));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "getPropertyAnimationProperty",
        JS_NewCFunction(
            context, NativeGetPropertyAnimationProperty, "getPropertyAnimationProperty", 2));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "setPropertyAnimationProperty",
        JS_NewCFunction(
            context, NativeSetPropertyAnimationProperty, "setPropertyAnimationProperty", 3));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "propertyAnimationCall",
        JS_NewCFunction(context, NativePropertyAnimationCall, "propertyAnimationCall", 3));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "setTimer",
                      JS_NewCFunction(context, NativeSetTimer, "setTimer", 4));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "clearTimer",
                      JS_NewCFunction(context, NativeClearTimer, "clearTimer", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "localStorageGet",
                      JS_NewCFunction(context, NativeLocalStorageGet, "localStorageGet", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "localStorageSet",
                      JS_NewCFunction(context, NativeLocalStorageSet, "localStorageSet", 3));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "localStorageClear",
                      JS_NewCFunction(context, NativeLocalStorageClear, "localStorageClear", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "localStorageDelete",
                      JS_NewCFunction(context, NativeLocalStorageDelete, "localStorageDelete", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "layerCall",
                      JS_NewCFunction(context, NativeLayerCall, "layerCall", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "hasVideoTexture",
                      JS_NewCFunction(context, NativeHasVideoTexture, "hasVideoTexture", 1));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "videoTextureCall",
                      JS_NewCFunction(context, NativeVideoTextureCall, "videoTextureCall", 2));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "hasTextureAnimation",
        JS_NewCFunction(context, NativeHasTextureAnimation, "hasTextureAnimation", 2));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "getAnimationLayerCount",
        JS_NewCFunction(context, NativeGetAnimationLayerCount, "getAnimationLayerCount", 1));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "resolveAnimationLayer",
        JS_NewCFunction(context, NativeResolveAnimationLayer, "resolveAnimationLayer", 2));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "hasAnimationLayer",
                      JS_NewCFunction(context, NativeHasAnimationLayer, "hasAnimationLayer", 2));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "hasAnimationLayerMember",
        JS_NewCFunction(context, NativeHasAnimationLayerMember, "hasAnimationLayerMember", 3));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "getAnimationLayerProperty",
        JS_NewCFunction(context, NativeGetAnimationLayerProperty, "getAnimationLayerProperty", 3));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "setAnimationLayerProperty",
        JS_NewCFunction(context, NativeSetAnimationLayerProperty, "setAnimationLayerProperty", 4));
    JS_SetPropertyStr(context,
                      m_impl->native_bridge,
                      "animationLayerCall",
                      JS_NewCFunction(context, NativeAnimationLayerCall, "animationLayerCall", 4));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "addAnimationLayerEndedCallback",
        JS_NewCFunction(
            context, NativeAddAnimationLayerEndedCallback, "addAnimationLayerEndedCallback", 3));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "textureAnimationGet",
        JS_NewCFunction(context, NativeTextureAnimationGet, "textureAnimationGet", 3));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "textureAnimationSet",
        JS_NewCFunction(context, NativeTextureAnimationSet, "textureAnimationSet", 4));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "textureAnimationCall",
        JS_NewCFunction(context, NativeTextureAnimationCall, "textureAnimationCall", 4));
    JS_SetPropertyStr(
        context,
        m_impl->native_bridge,
        "rotateLayerObjectSpace",
        JS_NewCFunction(context, NativeRotateLayerObjectSpace, "rotateLayerObjectSpace", 2));

    JS_SetPropertyStr(context,
                      m_impl->engine_base,
                      "userProperties",
                      JS_DupValue(context, m_impl->user_properties_object));
    JS_SetPropertyStr(context, m_impl->engine_base, "canvasSize",
                      NumericVectorToJS(context, { 0.0, 0.0 }));
    JS_SetPropertyStr(context, m_impl->engine_base, "screenResolution",
                      NumericVectorToJS(context, { 0.0, 0.0 }));
    JS_SetPropertyStr(
        context, m_impl->engine_base, "frametime", JS_NewFloat64(context, 1.0 / 60.0));
    JS_SetPropertyStr(context, m_impl->engine_base, "runtime", JS_NewFloat64(context, 0.0));
    JS_SetPropertyStr(
        context, m_impl->engine_base, "timeOfDay", JS_NewFloat64(context, ComputeTimeOfDay(0.0)));
    JS_SetPropertyStr(
        context, m_impl->engine_base, "AUDIO_RESOLUTION_16", JS_NewInt32(context, 16));
    JS_SetPropertyStr(
        context, m_impl->engine_base, "AUDIO_RESOLUTION_32", JS_NewInt32(context, 32));
    JS_SetPropertyStr(
        context, m_impl->engine_base, "AUDIO_RESOLUTION_64", JS_NewInt32(context, 64));
    JS_SetPropertyStr(
        context,
        m_impl->engine_base,
        "registerAudioBuffers",
        JS_NewCFunction(context, NativeRegisterAudioBuffers, "registerAudioBuffers", 1));
    JS_SetPropertyStr(context, m_impl->input, "cursorWorldPosition",
                      NumericVectorToJS(context, { 0.0, 0.0, 0.0 }));
    JS_SetPropertyStr(context, m_impl->input, "cursorScreenPosition",
                      NumericVectorToJS(context, { 0.0, 0.0 }));
    JS_SetPropertyStr(context, m_impl->input, "cursorLeftDown", JS_FALSE);

    auto set_vec2 = [context](JSValueConst object, double x, double y) {
        JS_SetPropertyStr(context, object, "x", JS_NewFloat64(context, x));
        JS_SetPropertyStr(context, object, "y", JS_NewFloat64(context, y));
    };

    JSValue canvas_size = JS_GetPropertyStr(context, m_impl->engine_base, "canvasSize");
    JSValue screen_size = JS_GetPropertyStr(context, m_impl->engine_base, "screenResolution");
    if (m_scene != nullptr) {
        set_vec2(canvas_size, m_scene->ortho[0], m_scene->ortho[1]);
    }
    set_vec2(screen_size, output_width, output_height);
    JS_FreeValue(context, canvas_size);
    JS_FreeValue(context, screen_size);

    UpdateInputState(m_impl);
    UpdateGeneralSettingsObject(context,
                                m_impl->general_settings_object,
                                m_impl->general_settings,
                                m_impl->general_setting_names);
    UpdateUserPropertyObject(context,
                             m_impl->user_properties_object,
                             m_impl->user_properties,
                             m_impl->user_property_names);
    LoadLocalStorage(m_impl);
}

WPSceneScriptHost::~WPSceneScriptHost() {
    if (m_impl == nullptr) return;

    if (m_impl->runtime.context != nullptr) {
        for (auto& instance : m_impl->instances) {
            if (instance->initialized && ! JS_IsUndefined(instance->destroy_fn)) {
                JSValue result = JS_Call(
                    m_impl->runtime.context, instance->destroy_fn, JS_UNDEFINED, 0, nullptr);
                if (JS_IsException(result)) {
                    LogQuickJSException(m_impl->runtime.context, "destroy");
                }
                JS_FreeValue(m_impl->runtime.context, result);
            }

            FreeJSValue(m_impl->runtime.context, instance->script_properties);
            FreeJSValue(m_impl->runtime.context, instance->exports);
            FreeJSValue(m_impl->runtime.context, instance->init_fn);
            FreeJSValue(m_impl->runtime.context, instance->update_fn);
            FreeJSValue(m_impl->runtime.context, instance->apply_user_properties_fn);
            FreeJSValue(m_impl->runtime.context, instance->apply_general_settings_fn);
            FreeJSValue(m_impl->runtime.context, instance->cursor_enter_fn);
            FreeJSValue(m_impl->runtime.context, instance->cursor_leave_fn);
            FreeJSValue(m_impl->runtime.context, instance->cursor_move_fn);
            FreeJSValue(m_impl->runtime.context, instance->cursor_down_fn);
            FreeJSValue(m_impl->runtime.context, instance->cursor_up_fn);
            FreeJSValue(m_impl->runtime.context, instance->cursor_click_fn);
            FreeJSValue(m_impl->runtime.context, instance->media_thumbnail_changed_fn);
            FreeJSValue(m_impl->runtime.context, instance->media_properties_changed_fn);
            FreeJSValue(m_impl->runtime.context, instance->media_playback_changed_fn);
            FreeJSValue(m_impl->runtime.context, instance->destroy_fn);
            FreeJSValue(m_impl->runtime.context, instance->resize_screen_fn);
        }

        for (auto& timer : m_impl->timers) {
            FreeJSValue(m_impl->runtime.context, timer.callback);
        }

        for (auto& binding : m_impl->audio_buffers) {
            FreeJSValue(m_impl->runtime.context, binding.object);
            FreeJSValue(m_impl->runtime.context, binding.left);
            FreeJSValue(m_impl->runtime.context, binding.right);
            FreeJSValue(m_impl->runtime.context, binding.average);
        }

        for (auto& [node, layers] : m_impl->animation_layer_states) {
            (void)node;
            for (auto& [index, state] : layers) {
                (void)index;
                for (auto& callback : state.ended_callbacks) {
                    FreeJSValue(m_impl->runtime.context, callback);
                }
            }
        }

        for (auto& [node, bindings] : m_impl->video_texture_callbacks) {
            (void)node;
            for (auto& binding : bindings) FreeJSValue(m_impl->runtime.context, binding.callback);
        }

        FreeJSValue(m_impl->runtime.context, m_impl->shared);
        FreeJSValue(m_impl->runtime.context, m_impl->engine_base);
        FreeJSValue(m_impl->runtime.context, m_impl->console);
        FreeJSValue(m_impl->runtime.context, m_impl->input);
        FreeJSValue(m_impl->runtime.context, m_impl->general_settings_object);
        FreeJSValue(m_impl->runtime.context, m_impl->scene_object);
        FreeJSValue(m_impl->runtime.context, m_impl->native_bridge);
        FreeJSValue(m_impl->runtime.context, m_impl->user_properties_object);
        ReleaseInitialScriptPrograms(*m_impl);
        JS_FreeContext(m_impl->runtime.context);
    }

    if (m_impl->runtime.runtime != nullptr) {
        JS_FreeRuntime(m_impl->runtime.runtime);
    }

    delete m_impl;
}

bool WPSceneScriptHost::Ready() const noexcept {
    return m_impl != nullptr && m_impl->runtime.runtime != nullptr &&
           m_impl->runtime.context != nullptr;
}

namespace
{
bool RegistrationTargetExists(const Scene& scene, const WPSceneScriptRegistration& registration) {
    if (registration.target_kind == WPSceneScriptTargetKind::Scene) return true;
    if (registration.target_kind == WPSceneScriptTargetKind::Sound) {
        return scene.GetLayerSoundHandle(registration.object_id).has_value();
    }
    if (registration.target_kind == WPSceneScriptTargetKind::MaterialUniform) {
        return registration.material != nullptr;
    }
    const auto* object = scene.FindSceneObject(registration.object_id);
    return object != nullptr && object->RuntimeTransform() != nullptr;
}
} // namespace

bool WPSceneScriptHost::RegisterPropertyBinding(WPSceneScriptRegistration registration) {
    if (! Ready() || ! RegistrationTargetExists(*m_scene, registration) ||
        ! registration.setting.hasUserBinding()) {
        return false;
    }

    if (m_impl->initialized) {
        WPScriptEvaluationContext base_context;
        base_context.canvas_size = {
            m_scene != nullptr ? static_cast<double>(m_scene->ortho[0]) : 0.0,
            m_scene != nullptr ? static_cast<double>(m_scene->ortho[1]) : 0.0,
        };
        const auto value =
            EvaluateRegistrationSetting(registration, &m_impl->user_properties, base_context);
        ApplyRegistrationValue(m_impl, registration, value);
    }

    m_impl->property_bindings.push_back(std::move(registration));
    return true;
}

bool WPSceneScriptHost::RegisterPropertyScript(WPSceneScriptRegistration registration) {
    if (! Ready() || ! RegistrationTargetExists(*m_scene, registration) ||
        ! registration.setting.hasScript())
        return false;

    auto instance           = std::make_unique<ScriptInstance>();
    instance->instance_id   = m_impl->next_instance_id++;
    instance->registration  = std::move(registration);
    instance->current_value = instance->registration.setting.value;
    m_impl->instances.push_back(std::move(instance));
    auto& registered_instance = *m_impl->instances.back();

    // Registration observes the existing shared texture timeline without detaching it.
    // Resolve the current resource without retaining its drawing node in the script
    // descriptor; material scripts can target an effect pass or a model chunk.
    const auto& target = registered_instance.registration;
    if (target.target_kind == WPSceneScriptTargetKind::MaterialUniform) {
        auto prepare = [&](SceneMaterial& material, SceneNode* node) {
            if (&material == target.material) EnsureTextureAnimationStatesForNode(m_impl, node);
        };
        ForEachBaseLayerMaterial(m_impl, target.object_id, prepare);
        ForEachEffectLayerMaterial(m_impl, target.object_id,
                                   [&](SceneMaterial& material, SceneNode* node,
                                       const std::string&) {
                                       prepare(material, node);
                                   });
    } else if (target.target_kind != WPSceneScriptTargetKind::Scene) {
        EnsureTextureAnimationStatesForNode(m_impl, FindNodeById(m_impl, target.object_id));
    }

    if (m_impl->initialized || m_impl->initializing) {
        // Creating an owner from another script's module or init callback still requires a
        // complete instance before createLayer returns. Retain this particular instance across
        // compilation: its module can itself append instances, changing the registry's tail.
        InitializeScriptInstance(m_impl, registered_instance);
        RunScriptInstanceInit(m_impl, registered_instance);
    }

    return true;
}

bool WPSceneScriptHost::RegisterPropertyAnimation(WPSceneScriptRegistration registration) {
    if (! Ready() || ! RegistrationTargetExists(*m_scene, registration) ||
        registration.animation == nullptr ||
        ! registration.animation->valid()) {
        return false;
    }

    if (m_impl->initialized && registration.setting.hasUserBinding()) {
        WPScriptEvaluationContext base_context;
        base_context.canvas_size = {
            m_scene != nullptr ? static_cast<double>(m_scene->ortho[0]) : 0.0,
            m_scene != nullptr ? static_cast<double>(m_scene->ortho[1]) : 0.0,
        };
        registration.base_value =
            EvaluateRegistrationSetting(registration, &m_impl->user_properties, base_context);
    }

    PropertyAnimationInstance animation;
    animation.registration       = std::move(registration);
    animation.animation_id       = m_impl->next_property_animation_id++;
    animation.state.animation_id = animation.animation_id;
    const auto& definition = *animation.registration.animation;
    const double time_of_day = definition.mode == WPPropertyAnimationMode::TimeOfDay
        ? ComputeTimeOfDay(m_impl->runtime_seconds) : 0.0;
    InitializePropertyAnimationState(definition, animation.state, time_of_day);
    m_impl->property_animations.push_back(std::move(animation));
    ApplyPropertyAnimationInstance(m_impl, m_impl->property_animations.back());
    return true;
}

void WPSceneScriptHost::Initialize() {
    if (! Ready()) return;

    // Keep bootstrap value semantics until its final user-property dispatch, while allowing
    // nested creation to initialize its new scripts immediately. The growing registry is
    // stable; instances compiled by nested creation must not evaluate their modules twice
    // when the outer bootstrap walk subsequently reaches them.
    m_impl->initializing = true;
    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (JS_IsUndefined(instance.exports)) InitializeScriptInstance(m_impl, instance);
    }

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        RunScriptInstanceInit(m_impl, instance);
    }

    m_impl->initializing = false;
    m_impl->initialized = true;
    ApplyGeneralSettings(m_impl->general_settings, true);
    ApplyUserProperties(m_impl->user_properties, true);
    ApplyMediaState(m_impl->media_state, true);
    LOG_INFO("SceneScriptPrograms: bootstrap-complete programs=%zu",
             m_impl->initial_script_programs.size());
    ReleaseInitialScriptPrograms(*m_impl);
}


void WPSceneScriptHost::FrameBegin(double frame_time) {
    if (m_impl != nullptr) {
        // Scene audio is the capture snapshot only. Advance the envelope at the render cadence
        // even before the script runtime is ready so particles and shaders read the same filtered
        // bands, including a silent capture.
        AdvanceExternalSceneAudio(&m_impl->external_audio, frame_time);
    }
    if (! Ready()) return;

    ProcessPendingSceneLayerDestroy(m_impl);
    ProcessPendingSceneModelRefresh(*m_impl);
    m_impl->runtime_seconds += std::max(0.0, frame_time);

    JSContext* context = m_impl->runtime.context;
    JS_SetPropertyStr(
        context, m_impl->engine_base, "frametime", JS_NewFloat64(context, frame_time));
    JS_SetPropertyStr(
        context, m_impl->engine_base, "runtime", JS_NewFloat64(context, m_impl->runtime_seconds));
    const double time_of_day = ComputeTimeOfDay(m_impl->runtime_seconds);
    JS_SetPropertyStr(context, m_impl->engine_base, "timeOfDay", JS_NewFloat64(context, time_of_day));
    if (determinism::FixedEpoch()) {
        // Feed the pinned Date/performance replacements installed by the deterministic prelude.
        JSValue global = JS_GetGlobalObject(context);
        JS_SetPropertyStr(context,
                          global,
                          "__wesceneClockMs",
                          JS_NewFloat64(context, m_impl->runtime_seconds * 1000.0));
        JS_FreeValue(context, global);
    }
    UpdateInputState(m_impl);
    UpdateAudioBufferBindings(m_impl);
    UpdatePropertyAnimations(m_impl, frame_time, time_of_day);
    DispatchVideoTextureCallbacks(*m_impl);

    const double             frame_ms = std::max(0.0, frame_time * 1000.0);
    std::vector<ScriptTimer> due_timers;
    due_timers.reserve(m_impl->timers.size());

    for (auto it = m_impl->timers.begin(); it != m_impl->timers.end();) {
        it->remaining_ms -= frame_ms;
        if (it->remaining_ms > 0.0) {
            ++it;
            continue;
        }

        ScriptTimer timer = *it;
        timer.callback    = JS_DupValue(context, it->callback);

        if (it->repeat) {
            it->remaining_ms += std::max(0.0, it->interval_ms);
            ++it;
        } else {
            FreeJSValue(context, it->callback);
            it = m_impl->timers.erase(it);
        }

        due_timers.push_back(std::move(timer));
    }

    for (auto& timer : due_timers) {
        JSValue result = JS_Call(context, timer.callback, JS_UNDEFINED, 0, nullptr);
        if (JS_IsException(result)) {
            LOG_ERROR("QuickJS timer context: %s, timerId=%llu, repeat=%s, intervalMs=%.3f",
                      DescribeScriptInstance(m_impl, timer.owner_instance_id).c_str(),
                      static_cast<unsigned long long>(timer.id),
                      timer.repeat ? "true" : "false",
                      timer.interval_ms);
            LogQuickJSException(context, "timer");
        }
        JS_FreeValue(context, result);
        JS_FreeValue(context, timer.callback);
        timer.callback = JS_UNDEFINED;
    }

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (! instance.initialized || JS_IsUndefined(instance.update_fn)) continue;

        m_impl->current_running_instance = instance.instance_id;
        ScopedSceneScriptPhase phase(*m_impl, SceneScriptExecutionPhase::Update);

        if (const auto node_value = ReadRegistrationValue(m_impl, instance.registration);
            node_value.has_value()) {
            instance.current_value = *node_value;
        }

        JSValue result = JS_UNDEFINED;
        const auto script_facing_value =
            ToScriptFacingRegistrationValue(instance.registration, instance.current_value);
        if (const auto script_value = script_facing_value.toScriptValue(); script_value.has_value()) {
            JSValue arg = ScriptValueToJS(context, *script_value);
            result      = JS_Call(context, instance.update_fn, JS_UNDEFINED, 1, &arg);
            JS_FreeValue(context, arg);
        } else {
            result = JS_Call(context, instance.update_fn, JS_UNDEFINED, 0, nullptr);
        }

        if (JS_IsException(result)) {
            // Scripts can recover when a layer appears or a property changes.
            // Keep updating, but report a repeated failure only once per script.
            auto error = TakeQuickJSException(context);
            if (!instance.last_update_error || *instance.last_update_error != error) {
                LOG_ERROR("QuickJS update failed: %s\n%s",
                          DescribeScriptInstance(m_impl, instance.instance_id).c_str(), error.c_str());
                instance.last_update_error = std::make_unique<std::string>(std::move(error));
            }
            JS_FreeValue(context, result);
            continue;
        }
        if (instance.last_update_error) instance.last_update_error.reset();

        if (! JS_IsUndefined(result)) {
            const auto value = ReadRegistrationResult(
                context, instance.registration, result, instance.current_value.type());
            if (value.has_value()) {
                const auto runtime_value =
                    FromScriptFacingRegistrationValue(instance.registration, *value);
                // The Wallpaper Engine script convention is often "return the current value" from
                // every update tick. Avoid re-entering the registration writer for identical
                // values; the writer still performs its own guard for external callers, but
                // skipping here removes a full property read/compare/apply round from every
                // steady-state script.
                if (instance.current_value.equals(runtime_value)) {
                    JS_FreeValue(context, result);
                    continue;
                }
                instance.current_value = runtime_value;

                ApplyRegistrationValue(m_impl, instance.registration, runtime_value);
            }
        }

        JS_FreeValue(context, result);
    }
    m_impl->current_running_instance = 0;
    // Timers and nested initialization can replace models during this frame. Drain only after
    // all script iterators and callback references have left scope, before render preparation.
    ProcessPendingSceneModelRefresh(*m_impl);
}

void WPSceneScriptHost::ApplyAudioSamples(const std::vector<float>& audio_samples) {
    StoreExternalSceneAudioSnapshot(&m_impl->external_audio, audio_samples);
}

SceneAudioSpectrum WPSceneScriptHost::GetAudioSpectrum(uint32_t resolution) const {
    return m_impl->external_audio.cache.get(resolution);
}

void WPSceneScriptHost::ApplyUserProperties(const UserPropertyMap& user_properties,
                                            bool                   initial_dispatch) {
    if (! Ready()) return;

    const bool was_applying_user_properties = m_impl->applying_user_properties;
    m_impl->applying_user_properties = true;
    m_impl->user_properties = user_properties;

    JSContext* context = m_impl->runtime.context;
    UpdateUserPropertyObject(context,
                             m_impl->user_properties_object,
                             m_impl->user_properties,
                             m_impl->user_property_names);

    WPScriptEvaluationContext base_context;
    base_context.canvas_size = {
        m_scene != nullptr ? static_cast<double>(m_scene->ortho[0]) : 0.0,
        m_scene != nullptr ? static_cast<double>(m_scene->ortho[1]) : 0.0,
    };

    const UserPropertyMap* previous_properties =
        initial_dispatch ? nullptr : &m_impl->dispatched_user_properties;
    JSValue changed = MakeChangedUserProperties(context, user_properties, previous_properties);

    for (auto& registration : m_impl->property_bindings) {
        if (! registration.setting.hasUserBinding()) continue;
        const auto value =
            EvaluateRegistrationSetting(registration, &m_impl->user_properties, base_context);
        ApplyRegistrationValue(m_impl, registration, value);
    }

    for (auto& animation : m_impl->property_animations) {
        if (! animation.registration.setting.hasUserBinding()) continue;
        animation.registration.base_value = EvaluateRegistrationSetting(
            animation.registration, &m_impl->user_properties, base_context);
        ApplyPropertyAnimationInstance(m_impl, animation);
    }

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (instance.registration.setting.hasUserBinding()) {
            // Script init() intentionally saw the authored value during bootstrap. Apply every
            // user-bound script property here, not only visibility, so the post-init user override
            // phase remains complete for origin, scale, uniforms, and any future script target.
            const auto resolved = EvaluateRegistrationSetting(
                instance.registration, &m_impl->user_properties, base_context);
            instance.current_value = resolved;
            ApplyRegistrationValue(m_impl, instance.registration, resolved);
        }

        UpdateScriptOptions(context, instance, m_impl->user_properties, base_context);
    }

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (! instance.initialized || JS_IsUndefined(instance.apply_user_properties_fn)) continue;

        JSValue arg    = JS_DupValue(context, changed);
        JSValue result = JS_Call(context, instance.apply_user_properties_fn, JS_UNDEFINED, 1, &arg);
        JS_FreeValue(context, arg);
        if (JS_IsException(result)) {
            LOG_ERROR("QuickJS applyUserProperties context: %s",
                      DescribeScriptInstance(m_impl, instance.instance_id).c_str());
            LogQuickJSException(context, "applyUserProperties");
        }
        JS_FreeValue(context, result);
    }
    m_impl->dispatched_user_properties = user_properties;
    JS_FreeValue(context, changed);

    m_impl->applying_user_properties = was_applying_user_properties;
    if (! m_impl->applying_user_properties) {
        FlushPendingSceneRegistrationRanges(m_impl);
    }
}

void WPSceneScriptHost::ApplyGeneralSettings(
    const std::unordered_map<std::string, std::string>& general_settings, bool initial_dispatch) {
    if (! Ready()) return;

    m_impl->general_settings = general_settings;

    JSContext* context = m_impl->runtime.context;
    UpdateGeneralSettingsObject(context,
                                m_impl->general_settings_object,
                                m_impl->general_settings,
                                m_impl->general_setting_names);

    const auto* previous_settings =
        initial_dispatch ? nullptr : &m_impl->dispatched_general_settings;
    JSValue changed =
        MakeChangedGeneralSettings(context, m_impl->general_settings, previous_settings);

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (! instance.initialized || JS_IsUndefined(instance.apply_general_settings_fn)) continue;

        JSValue arg = JS_DupValue(context, changed);
        JSValue result =
            JS_Call(context, instance.apply_general_settings_fn, JS_UNDEFINED, 1, &arg);
        JS_FreeValue(context, arg);
        if (JS_IsException(result)) {
            LogQuickJSException(context, "applyGeneralSettings");
        }
        JS_FreeValue(context, result);
    }

    m_impl->dispatched_general_settings = m_impl->general_settings;
    JS_FreeValue(context, changed);
}

void WPSceneScriptHost::ApplyMediaState(const WPSceneScriptMediaState& media_state,
                                        bool                           initial_dispatch) {
    if (! Ready()) return;

    const bool texture_pixels_changed =
        m_impl->media_state.thumbnail_width != media_state.thumbnail_width ||
        m_impl->media_state.thumbnail_height != media_state.thumbnail_height ||
        m_impl->media_state.thumbnail_rgba != media_state.thumbnail_rgba ||
        m_impl->media_state.previous_thumbnail_width != media_state.previous_thumbnail_width ||
        m_impl->media_state.previous_thumbnail_height != media_state.previous_thumbnail_height ||
        m_impl->media_state.previous_thumbnail_rgba != media_state.previous_thumbnail_rgba;
    m_impl->media_state = media_state;
    if (texture_pixels_changed) {
        // Register current and previous images as one logical media update. Each key also marks the
        // prepared passes that sample it for a resource-only refresh, so a dimension change cannot
        // leave those passes holding a VkImageView destroyed by TextureCache::CreateTex().
        UpdateMediaThumbnailTexture(m_impl, media_state);
    }

    JSContext* context = m_impl->runtime.context;
    const auto& previous = m_impl->dispatched_media_state;
    /*
     * Initialization replays populated cached media fields, rather than inventing changes for the
     * empty initial state. Sending an empty thumbnail here would overwrite authored script colors
     * before any media source exists. These presence predicates belong only to initial replay: a
     * later thumbnail removal, empty title or zero playback state is a real change that must
     * still reach listeners.
     */
    const bool thumbnail_changed = initial_dispatch
        ? media_state.has_thumbnail
        : previous.has_thumbnail != media_state.has_thumbnail ||
          previous.primary_color != media_state.primary_color ||
          previous.secondary_color != media_state.secondary_color ||
          previous.tertiary_color != media_state.tertiary_color ||
          previous.text_color != media_state.text_color ||
          previous.high_contrast_color != media_state.high_contrast_color ||
          previous.thumbnail_width != media_state.thumbnail_width ||
          previous.thumbnail_height != media_state.thumbnail_height ||
          previous.thumbnail_rgba != media_state.thumbnail_rgba ||
          previous.previous_thumbnail_width != media_state.previous_thumbnail_width ||
          previous.previous_thumbnail_height != media_state.previous_thumbnail_height ||
          previous.previous_thumbnail_rgba != media_state.previous_thumbnail_rgba;
    const bool properties_changed = initial_dispatch
        ? ! media_state.title.empty()
        : previous.title != media_state.title || previous.artist != media_state.artist ||
          previous.album_title != media_state.album_title ||
          previous.album_artist != media_state.album_artist ||
          previous.sub_title != media_state.sub_title || previous.genres != media_state.genres ||
          previous.content_type != media_state.content_type;
    const bool playback_changed = initial_dispatch
        ? media_state.playback_state != 0
        : previous.playback_state != media_state.playback_state;

    const bool trace_media = wallpaper::diagnostics::Options().trace_media_state;
    if (trace_media &&
        (initial_dispatch || thumbnail_changed || properties_changed || playback_changed)) {
        // Correlate received media snapshots with the scene clock and the actual draw trace.
        // A thumbnail-removal event and a valid replacement whose GPU pass is skipped have
        // the same visible symptom, so retain both image extents and byte counts here.
        LOG_INFO("SceneMediaDispatch: time=%.6f initial=%s thumbnail_changed=%s properties_changed=%s "
                 "playback_changed=%s has_thumbnail=%s primary=(%.6g,%.6g,%.6g) "
                 "playback=%d thumbnail=%dx%d bytes=%zu previous_thumbnail=%dx%d "
                 "previous_bytes=%zu texture_pixels_changed=%s title='%s'",
                 m_scene != nullptr ? m_scene->elapsingTime : 0.0,
                 initial_dispatch ? "true" : "false",
                 thumbnail_changed ? "true" : "false",
                 properties_changed ? "true" : "false",
                 playback_changed ? "true" : "false",
                 media_state.has_thumbnail ? "true" : "false",
                 media_state.primary_color[0], media_state.primary_color[1],
                 media_state.primary_color[2], media_state.playback_state,
                 media_state.thumbnail_width, media_state.thumbnail_height,
                 media_state.thumbnail_rgba.size(),
                 media_state.previous_thumbnail_width, media_state.previous_thumbnail_height,
                 media_state.previous_thumbnail_rgba.size(),
                 texture_pixels_changed ? "true" : "false",
                 media_state.title.c_str());
    }

    JSValue thumbnail_event  = JS_UNDEFINED;
    JSValue properties_event = JS_UNDEFINED;
    JSValue playback_event   = JS_UNDEFINED;
    if (thumbnail_changed) thumbnail_event = MakeMediaThumbnailEvent(context, media_state);
    if (properties_changed) properties_event = MakeMediaPropertiesEvent(context, media_state);
    if (playback_changed) playback_event = MakeMediaPlaybackEvent(context, media_state);

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (! instance.initialized) continue;

        if (thumbnail_changed && ! JS_IsUndefined(instance.media_thumbnail_changed_fn)) {
            if (trace_media) {
                LOG_INFO("SceneMediaThumbnailReceiver: %s",
                         DescribeScriptInstance(m_impl, instance.instance_id).c_str());
            }
            JSValue arg = JS_DupValue(context, thumbnail_event);
            CallScriptEvent(
                context, instance, instance.media_thumbnail_changed_fn, arg, "mediaThumbnailChanged");
            JS_FreeValue(context, arg);
        }
        if (properties_changed && ! JS_IsUndefined(instance.media_properties_changed_fn)) {
            JSValue arg = JS_DupValue(context, properties_event);
            CallScriptEvent(
                context, instance, instance.media_properties_changed_fn, arg, "mediaPropertiesChanged");
            JS_FreeValue(context, arg);
        }
        if (playback_changed && ! JS_IsUndefined(instance.media_playback_changed_fn)) {
            JSValue arg = JS_DupValue(context, playback_event);
            CallScriptEvent(
                context, instance, instance.media_playback_changed_fn, arg, "mediaPlaybackChanged");
            JS_FreeValue(context, arg);
        }
    }

    if (! JS_IsUndefined(thumbnail_event)) JS_FreeValue(context, thumbnail_event);
    if (! JS_IsUndefined(properties_event)) JS_FreeValue(context, properties_event);
    if (! JS_IsUndefined(playback_event)) JS_FreeValue(context, playback_event);
    m_impl->dispatched_media_state = media_state;
}

void WPSceneScriptHost::HandleCursorMove() {
    RefreshCursorHover(true);
}

void WPSceneScriptHost::RefreshCursorHover(bool send_move) {
    if (! Ready() || m_impl->scene == nullptr) return;

    UpdateInputState(m_impl);
    JSContext* context   = m_impl->runtime.context;
    const auto cursor    = ComputeCursorPositionState(m_impl);
    const bool left_down = m_impl->scene->cursorLeftDown;

    // While the left button is held on script layers the pointer is captured by the pressed set:
    // drag handlers (panel bars, sliders) keep receiving cursorMove even when the cursor slides
    // off the pressed layer's small bounds, and no enter/leave transitions fire mid-drag. WE
    // panel scripts end a drag from cursorLeave, so a hover-based leave here would silently
    // truncate every drag to a few pixels.
    if (left_down && ! m_impl->pressed_instances.empty()) {
        for (const auto& instance_ptr : m_impl->instances) {
            auto& instance = *instance_ptr;
            if (! instance.initialized ||
                ! m_impl->pressed_instances.contains(instance.instance_id) ||
                JS_IsUndefined(instance.cursor_move_fn)) {
                continue;
            }

            JSValue event = MakeCursorEventObject(context, cursor, left_down);
            CallScriptEvent(context, instance, instance.cursor_move_fn, event, "cursorMove");
            JS_FreeValue(context, event);
        }
        return;
    }

    auto* updater = GetShaderUpdater(m_impl);
    if (updater == nullptr) return;
    std::unordered_set<uint32_t> next_hovered;
    {
        // The hit-test phase is read-only. Project each layer once and share ancestor
        // transforms across siblings, then discard both caches before invoking JavaScript.
        // A hidden image can still define a hit region, including when its
        // parent is hidden or the handler belongs to an opacity script.
        WPTransformCache transforms;
        auto resolver = updater->CreateTransformResolver(&transforms);
        std::unordered_map<int32_t, bool> hits;
        for (const auto& instance_ptr : m_impl->instances) {
            const auto& instance = *instance_ptr;
            const auto& target = instance.registration;
            if (!instance.initialized || target.target_kind != WPSceneScriptTargetKind::Layer ||
                !HasCursorHandler(instance)) continue;
            const auto [hit, first] = hits.try_emplace(target.object_id, false);
            if (first) hit->second = CursorHitsLayer(m_impl, resolver, target.object_id, cursor);
            if (hit->second) next_hovered.insert(instance.instance_id);
        }
    }

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (! instance.initialized) continue;

        const bool was_hovered = m_impl->hovered_instances.contains(instance.instance_id);
        const bool is_hovered  = next_hovered.contains(instance.instance_id);
        if (was_hovered == is_hovered) continue;

        JSValue event = MakeCursorEventObject(context, cursor, left_down);
        if (is_hovered && ! JS_IsUndefined(instance.cursor_enter_fn)) {
            CallScriptEvent(context, instance, instance.cursor_enter_fn, event, "cursorEnter");
        } else if (! is_hovered && ! JS_IsUndefined(instance.cursor_leave_fn)) {
            CallScriptEvent(context, instance, instance.cursor_leave_fn, event, "cursorLeave");
        }
        JS_FreeValue(context, event);
    }

    m_impl->hovered_instances = std::move(next_hovered);
    if (!send_move) return;

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (! instance.initialized || ! m_impl->hovered_instances.contains(instance.instance_id) ||
            JS_IsUndefined(instance.cursor_move_fn)) {
            continue;
        }

        JSValue event = MakeCursorEventObject(context, cursor, left_down);
        CallScriptEvent(context, instance, instance.cursor_move_fn, event, "cursorMove");
        JS_FreeValue(context, event);
    }
}

void WPSceneScriptHost::HandleCursorButton(bool down) {
    if (! Ready() || m_impl->scene == nullptr) return;

    m_impl->scene->cursorLeftDown = down;
    // A new press replaces any stale capture from a missed release. Refresh
    // enter/leave before delivering buttons without synthesizing cursorMove.
    if (down) m_impl->pressed_instances.clear();
    RefreshCursorHover(false);

    JSContext* context = m_impl->runtime.context;
    const auto cursor  = ComputeCursorPositionState(m_impl);

    if (down) {
        // Every hovered layer shares the press: dragging a panel also feeds the fullscreen
        // camera-rotation surface below it, and celestial labels rely on their own drag
        // thresholds to suppress clicks during a rotation drag. The press is not exclusive to
        // the top-most layer.
        m_impl->pressed_instances = m_impl->hovered_instances;
        for (const auto& instance_ptr : m_impl->instances) {
            auto& instance = *instance_ptr;
            if (! instance.initialized ||
                ! m_impl->pressed_instances.contains(instance.instance_id) ||
                JS_IsUndefined(instance.cursor_down_fn)) {
                continue;
            }

            JSValue event = MakeCursorEventObject(context, cursor, true);
            CallScriptEvent(context, instance, instance.cursor_down_fn, event, "cursorDown");
            JS_FreeValue(context, event);
        }
        return;
    }

    // Drag origin and release target both receive cursorUp exactly once.
    // A click requires both ends of the gesture to hit the same script.
    const auto pressed = std::exchange(m_impl->pressed_instances, {});
    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (!instance.initialized) continue;
        const bool origin = pressed.contains(instance.instance_id);
        const bool target = m_impl->hovered_instances.contains(instance.instance_id);
        if (!origin && !target) continue;

        JSValue event = MakeCursorEventObject(context, cursor, false);
        if (! JS_IsUndefined(instance.cursor_up_fn)) {
            CallScriptEvent(context, instance, instance.cursor_up_fn, event, "cursorUp");
        }
        if (origin && target && !JS_IsUndefined(instance.cursor_click_fn)) {
            CallScriptEvent(context, instance, instance.cursor_click_fn, event, "cursorClick");
        }
        JS_FreeValue(context, event);
    }
}

void WPSceneScriptHost::ResizeScreen(int32_t width, int32_t height) {
    if (! Ready()) return;

    // Only engine.screenResolution tracks the physical wallpaper output. engine.canvasSize is the
    // authored scene canvas (scene ortho): widget layout scripts multiply configured percentages
    // by canvasSize to produce origins in canvas coordinates, so resizing it to the display would
    // re-layout every widget against the wrong frame (and pull authored-offscreen text on screen).
    m_impl->screen_size = { width, height };
    JSContext* context = m_impl->runtime.context;
    JSValue    screen  = JS_GetPropertyStr(context, m_impl->engine_base, "screenResolution");
    JS_SetPropertyStr(context, screen, "x", JS_NewFloat64(context, width));
    JS_SetPropertyStr(context, screen, "y", JS_NewFloat64(context, height));
    JS_FreeValue(context, screen);

    for (const auto& instance_ptr : m_impl->instances) {
        auto& instance = *instance_ptr;
        if (! instance.initialized || JS_IsUndefined(instance.resize_screen_fn)) continue;

        JSValue arg =
            NumericVectorToJS(context, { static_cast<double>(width), static_cast<double>(height) });
        JSValue result = JS_Call(context, instance.resize_screen_fn, JS_UNDEFINED, 1, &arg);
        JS_FreeValue(context, arg);
        if (JS_IsException(result)) {
            LogQuickJSException(context, "resizeScreen");
        }
        JS_FreeValue(context, result);
    }
}

void WPSceneScriptHost::ApplyTextureAnimations(SceneNode* node, sprite_map_t& sprites,
                                               double frame_time) {
    if (sprites.empty()) return;

    // Resolve every sprite consumer, including owners without property scripts, against
    // the scene texture's live shared clock. Rebinding a texture changes that identity.
    // Shared clocks already advanced at the scene boundary; detached clocks advance
    // here, with the same serial guard for multiple passes of an owner.
    if (Ready()) EnsureTextureAnimationStatesForNode(m_impl, node);
    for (auto& [slot, sprite] : sprites) {
        if (Ready() && node != nullptr) {
            const auto states_it = m_impl->texture_states.find(node);
            if (states_it != m_impl->texture_states.end()) {
                const auto state_it = states_it->second.find(slot);
                if (state_it != states_it->second.end()) {
                    auto& state = state_it->second;
                    state.playback->Advance(frame_time, m_scene->frameSerial);
                    sprite = state.playback->animation;
                    continue;
                }
            }
        }
        sprite.GetAnimateFrame(frame_time);
    }
}

void WPSceneScriptHost::NotifyAnimationLayersAdvanced(SceneNode* node) {
    if (! Ready() || node == nullptr) return;

    auto* data = GetNodeData(m_impl, node);
    if (data == nullptr || ! data->puppet_layer.hasPuppet()) return;

    JSContext* context = m_impl->runtime.context;
    auto&      states  = m_impl->animation_layer_states[node];

    for (usize index = 0; index < data->puppet_layer.AnimationLayerCount(); index++) {
        auto* layer = data->puppet_layer.AnimationLayerState(index);
        if (layer == nullptr || data->puppet_layer.AnimationDefinition(index) == nullptr) continue;

        auto& state = states[index];
        if (! state.seen) {
            state.last_time = layer->cur_time;
            state.seen      = true;
            continue;
        }

        const bool wrapped = layer->playing && layer->cur_time < state.last_time;
        // Single-shot layers do not wrap, so they arm an explicit completion latch when the
        // update step stops them on their final authored frame.
        const bool completed_single = layer->pending_ended_callback;
        state.last_time             = layer->cur_time;
        if (! wrapped && ! completed_single) continue;

        for (const auto& callback : state.ended_callbacks) {
            JSValue result = JS_Call(context, callback, JS_UNDEFINED, 0, nullptr);
            if (JS_IsException(result)) {
                LogQuickJSException(context, "animationLayerEnded");
            }
            JS_FreeValue(context, result);
        }
        layer->pending_ended_callback = false;
    }
}

} // namespace wallpaper
