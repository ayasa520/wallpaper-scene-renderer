#include "WPSceneParser.hpp"
#include "WPSceneParserShared.hpp"
#include "BuiltinImageShaders.hpp"
#include "BuiltinClassicShaders.hpp"
#include "BuiltinPrograms.hpp"
#include "wpscene/WPMaterial.h"
#include "WPJson.hpp"
#include "WPUserProperties.hpp"

#include "Utils/String.h"
#include "Utils/Logging.h"
#include "Utils/Algorism.h"
#include "Utils/Eigen.h"
#include "Core/Visitors.hpp"
#include "Core/StringHelper.hpp"
#include "Core/ArrayHelper.hpp"
#include "SpecTexs.hpp"
#include "VulkanRender/Msaa.hpp"
#include "Scene/ShadowAtlas.hpp"
#include "Scene/LightingV1.hpp"
#include "Scene/SceneImageEffectLayer.h"
#include "Scene/SceneImageSource.h"
#include "Scene/ImageCard.hpp"
#include "Scene/SceneTexture.h"

#include "WPShaderParser.hpp"
#include "WPTexImageParser.hpp"
#include "WPSyntheticImageParser.hpp"
#include "WPParticleParser.hpp"
#include "WPSoundParser.hpp"
#include "WPMdlParser.hpp"
#include "WPPropertyAnimation.hpp"
#include "WPSceneScriptMedia.hpp"
#include "WPTextLayer.hpp"
#include "WPUserSetting.hpp"
#include "WPImageAlignment.hpp"

#include "Particle/ParticleRenderPlan.h"
#include "Particle/WPParticleRawGener.h"
#include "Particle/ParticleSystem.h"

#include "WPShaderValueUpdater.hpp"
#include "Scene/SceneDestinationTarget.h"
#include "Scene/SceneShapeGeometry.h"
#include "wpscene/WPImageObject.h"
#include "wpscene/WPParallaxDepth.hpp"
#include "wpscene/WPParticleObject.h"
#include "wpscene/WPSoundObject.h"
#include "wpscene/WPLightObject.hpp"
#include "wpscene/WPScene.h"

#include "Fs/VFS.h"
#include "Audio/SoundManager.h"

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <cctype>
#include <random>
#include <cmath>
#include <functional>
#include <regex>
#include <optional>
#include <type_traits>
#include <variant>
#include <limits>
#include <cstring>
#include <span>
#include <Eigen/Dense>

using namespace wallpaper;
using namespace Eigen;

// Cameras remain per authored layer because they carry that layer's transform. Render targets do
// not: destination targets intern globally by their generated string, and effect FBOs intern by
// authored name. Keeping target identity out of EffectCameraName is what lets repeated language
// branches share the same backing images while every object remains fully materialized.
std::string EffectCameraName(int32_t layer_id) {
    return "__hanabi_effect_camera_" + std::to_string(layer_id);
}

// A fullscreen layer samples the output framebuffer, so its effect targets take that framebuffer's
// pixel size. The renderer hands the parser its live output extent at load; a scene parsed without
// a live output (tests, tooling) falls back to the authored canvas.
std::array<float, 2> OutputFramebufferEffectTargetSize(const ParseContext& context) {
    if (context.scene != nullptr) {
        const auto& extent = context.scene->physicalOutputExtent;
        if (extent[0] > 0u && extent[1] > 0u) {
            return { static_cast<float>(extent[0]), static_cast<float>(extent[1]) };
        }
    }
    return { static_cast<float>(std::max(1, context.ortho_w)),
             static_cast<float>(std::max(1, context.ortho_h)) };
}

struct ImageDestinationExtent {
    std::array<int32_t, 2> extent { 0, 0 };
    // 'n' when the layer's source texture is point-sampled, otherwise 'b'.
    char                   suffix { 'b' };
    const char*            policy { "" };
    bool                   uses_card_size { false };
};

// The pixel extent of an effect-backed image layer's destination targets and effect FBOs.
//
// It is the content size of the layer's first material texture: one frame for a sprite sheet,
// the output framebuffer for a fullscreen layer (its texture is the framebuffer itself), the
// content rectangle for a texture or a named render target. Two cases use the card size
// (ceil of the authored size) instead: a layer without a texture, and a passthrough or solid
// layer that is not fullscreen and not instanced. Shapes arrive with an already resolved pixel
// extent. The value is not scaled by the scene camera or the canvas density.
ImageDestinationExtent ResolveImageDestinationExtent(const ParseContext&           context,
                                                     const ImageDestinationPolicy& policy,
                                                     const SceneMaterial&          material,
                                                     const std::array<float, 2>&   card_size) {
    ImageDestinationExtent result;
    const auto use_card = [&](const char* policy) {
        result.extent = ResolveCardDestinationExtent(card_size);
        result.policy = policy;
        result.uses_card_size = true;
        return result;
    };
    if (policy.fullscreen || (!policy.card_sized && !material.textures.empty() &&
                              material.Texture(0) == SpecTex_Default)) {
        const auto output = OutputFramebufferEffectTargetSize(context);
        result.extent     = { static_cast<int32_t>(std::lround(output[0])),
                              static_cast<int32_t>(std::lround(output[1])) };
        result.policy     = "output-framebuffer";
        return result;
    }
    if (material.textures.empty() || material.Texture(0).empty() ||
        context.scene == nullptr) {
        return use_card("card-no-texture");
    }
    const auto& texture_name = material.Texture(0);

    if (const auto texture_it = context.scene->textures.find(texture_name);
        texture_it != context.scene->textures.end()) {
        const auto& texture = texture_it->second;
        result.suffix = texture.sample.magFilter == TextureFilter::NEAREST ? 'n' : 'b';
        if (texture.isSprite) {
            const auto& frames = texture.spriteAnim.Frames();
            if (! frames.empty() && frames.front().width > 0.0f && frames.front().height > 0.0f) {
                result.extent = { static_cast<int32_t>(std::lround(frames.front().width)),
                                  static_cast<int32_t>(std::lround(frames.front().height)) };
            } else {
                result.extent = { texture.mapWidth, texture.mapHeight };
            }
            result.policy = "sprite-frame";
        } else if (policy.card_sized) {
            return use_card("card-passthrough");
        } else {
            result.extent = { texture.mapWidth, texture.mapHeight };
            result.policy = "texture-content";
        }
    } else if (const auto target_it = context.scene->renderTargets.find(texture_name);
               target_it != context.scene->renderTargets.end()) {
        const auto& target = target_it->second;
        result.suffix = target.sample.magFilter == TextureFilter::NEAREST ? 'n' : 'b';
        if (policy.card_sized) return use_card("card-passthrough");
        result.extent = { target.ContentWidth(), target.ContentHeight() };
        result.policy = "render-target-content";
    } else {
        return use_card("card-unresolved-texture");
    }
    if (result.extent[0] <= 0 || result.extent[1] <= 0) return use_card("card-empty-texture");
    return result;
}

std::string EffectFboRenderTargetName(const wpscene::WPEffectFbo& fbo, int32_t effect_id) {
    if (! fbo.unique) return fbo.name;
    return fbo.name + "_" + std::to_string(effect_id);
}

void LoadEffectCommands(const wpscene::WPImageEffect& source, SceneImageEffect& effect,
                        const std::unordered_map<std::string, std::string>& declared_fbos) {
    // Command indices are looked up exclusively in the effect's declared FBO array. The
    // material-only `previous` alias is inserted by callers after this step; an undeclared
    // command name must retain the -1 value.
    const auto resolve_fbo = [&](const std::string& name) -> std::optional<std::string> {
        const auto found = declared_fbos.find(name);
        if (found == declared_fbos.end()) return std::nullopt;
        return found->second;
    };
    // FBO declaration order belongs to function execution. The lookup table resolves names for
    // commands, but its hash iteration order must never replace the authored record sequence.
    for (const auto& fbo : source.fbos) {
        effect.RegisterFbo(declared_fbos.at(fbo.name), fbo.clear_color, fbo.clear_on_setup);
    }
    for (const auto& [name, count] : source.clear_functions) {
        effect.RegisterClearFunction(name, count);
    }
    for (const auto& command : source.commands) {
        if (command.command != "copy" && command.command != "swap") {
            LOG_ERROR("Unknown effect command: %s", command.command.c_str());
            continue;
        }
        effect.commands.push_back({ .cmd = command.command == "swap"
                                        ? SceneImageEffect::CmdType::Swap
                                        : SceneImageEffect::CmdType::Copy,
                                    .authored_dst = resolve_fbo(command.target),
                                    .authored_src = resolve_fbo(command.source),
                                    .afterpos = command.afterpos,
                                    .advances_composition = command.compose });
    }
}

uint32_t HashParticleFrameU32(uint32_t seed, uint32_t bits) {
    seed ^= bits + 0x9e3779b9u + (seed << 6u) + (seed >> 2u);
    return seed;
}

uint32_t HashParticleFrameFloat(uint32_t seed, float value) {
    uint32_t bits { 0 };
    std::memcpy(&bits, &value, sizeof(bits));
    return HashParticleFrameU32(seed, bits);
}

float RandomParticleFrameLifetime(const Particle& p, float sprite_frame_count_value) {
    const auto sprite_frame_count =
        static_cast<uint32_t>(std::max(1.0f, std::round(sprite_frame_count_value)));
    if (sprite_frame_count <= 1u) return 0.0f;

    // The shader only receives one float named "lifetime", so randomframe encodes a stable
    // atlas cell into that float. Hash spawn-time identity rather than live velocity, which
    // changes every operator tick.
    uint32_t seed = 2166136261u;
    seed          = HashParticleFrameFloat(seed, p.init.lifetime);
    seed          = HashParticleFrameFloat(seed, p.init.size);
    seed          = HashParticleFrameFloat(seed, p.init.color.x());
    seed          = HashParticleFrameFloat(seed, p.init.color.y());
    seed          = HashParticleFrameFloat(seed, p.init.color.z());
    seed          = HashParticleFrameU32(seed, static_cast<uint32_t>(p.spawnSequence));
    seed          = HashParticleFrameU32(seed, static_cast<uint32_t>(p.spawnSequence >> 32));

    const uint32_t frame = seed % sprite_frame_count;
    return (static_cast<float>(frame) + 0.5f) / static_cast<float>(sprite_frame_count);
}

std::string DescribeIndexVec(const std::vector<usize>& values) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < values.size(); i++) {
        if (i != 0) oss << ", ";
        oss << values[i];
    }
    oss << "]";
    return oss.str();
}

std::optional<std::string_view> TextureFormatShaderDefine(TextureFormat format) {
    // Wallpaper Engine's stock shader headers use TEXnFORMAT preprocessor symbols to choose the
    // correct channel layout for compressed normal maps, R/RG masks, and light-gradient textures.
    // The old path only populated TEX0FORMAT, which left later slots such as normal maps
    // (TEX1FORMAT), PBR gradients (TEX4FORMAT), and fur/detail masks (TEX8FORMAT) to compile as
    // the implicit RGBA default under DXC. Keep the policy here at the material/texture binding
    // boundary: the shader remains authored WE code, while the parser supplies the real texture
    // metadata for every bound slot.
    switch (format) {
    case TextureFormat::RGBA8: return "FORMAT_RGBA8888";
    case TextureFormat::RGB8: return "FORMAT_RGB888";
    case TextureFormat::BC1: return "FORMAT_DXT1";
    case TextureFormat::BC2: return "FORMAT_DXT3";
    case TextureFormat::BC3: return "FORMAT_DXT5";
    case TextureFormat::RG8: return "FORMAT_RG88";
    case TextureFormat::R8: return "FORMAT_R8";
    }
    return std::nullopt;
}

void SetTextureFormatShaderDefine(WPShaderInfo& shader_info, usize slot, TextureFormat format) {
    const auto define = TextureFormatShaderDefine(format);
    if (! define.has_value()) return;
    shader_info.combos["TEX" + std::to_string(slot) + "FORMAT"] = std::string(*define);
}

// Text-layer bindings span authored JSON, runtime state, and script registration data. Keeping
// this predicate centralized avoids duplicating the identification rule across parser entry points.
bool IsTextLayerObjectJson(const nlohmann::json& object_json) {
    return object_json.contains("text") && ! object_json.at("text").is_null();
}

const char* DynamicValueTypeName(WPDynamicValue::Type hint) {
    switch (hint) {
    case WPDynamicValue::Type::Null: return "null";
    case WPDynamicValue::Type::Boolean: return "bool";
    case WPDynamicValue::Type::Int32: return "int32";
    case WPDynamicValue::Type::UInt32: return "uint32";
    case WPDynamicValue::Type::Float: return "float";
    case WPDynamicValue::Type::Double: return "double";
    case WPDynamicValue::Type::String: return "string";
    case WPDynamicValue::Type::FloatVector: return "floatVector";
    case WPDynamicValue::Type::Int3: return "int3";
    case WPDynamicValue::Type::Float2: return "float2";
    case WPDynamicValue::Type::Float3: return "float3";
    case WPDynamicValue::Type::Float4: return "float4";
    }
    return "unknown";
}

bool IsParserOpacityUniformName(std::string_view uniform_name) {
    return uniform_name == "alpha" || uniform_name == "g_Alpha" ||
           uniform_name == "g_UserAlpha";
}

float ClampParserOpacityScalar(float opacity) {
    if (! std::isfinite(opacity)) return 0.0f;
    return std::clamp(opacity, 0.0f, 1.0f);
}

std::array<i32, 4> ResolvePaddedSpriteSheetResolution(const ImageHeader& texh,
                                                       const SpriteFrame& frame) {
    const auto physical_width  = texh.width > 0 ? texh.width : texh.mapWidth;
    const auto physical_height = texh.height > 0 ? texh.height : texh.mapHeight;
    auto       content_width   = texh.mapWidth > 0 ? texh.mapWidth : physical_width;
    auto       content_height  = texh.mapHeight > 0 ? texh.mapHeight : physical_height;

    const auto frame_width = static_cast<i32>(std::lround(frame.width));
    if (frame_width > 0) content_width -= content_width % frame_width;
    const auto frame_height = static_cast<i32>(std::lround(frame.height));
    if (frame_height > 0) content_height -= content_height % frame_height;

    return { physical_width, physical_height, content_width, content_height };
}

ShaderValue ClampParserOpacityUniformValue(std::string_view uniform_name,
                                           const ShaderValue& value) {
    if (! IsParserOpacityUniformName(uniform_name) || value.size() == 0) return value;

    // Parser-time material constants can be consumed before the script host advances animations.
    // Clamp only normalized opacity uniforms here so cold-start alpha writes match the runtime
    // registration boundary without flattening intentionally overshooting non-opacity curves.
    ShaderValue clamped = value;
    clamped[0]          = ClampParserOpacityScalar(clamped[0]);
    return clamped;
}

void LogTextLayerRegistration(const char* event_name, int32_t object_id,
                              const std::string& object_name, std::string_view property_name,
                              WPDynamicValue::Type hint, const WPUserSetting& setting,
                              const std::optional<WPDynamicValue>& base_value) {}



std::array<float, 2> ImageObjectParallaxDepth(const wpscene::WPImageObject& object) {
    return { object.parallaxDepth[0], object.parallaxDepth[1] };
}

std::array<float, 2> TextObjectParallaxDepth(const wpscene::WPTextObject& object) {
    return { object.parallaxDepth[0], object.parallaxDepth[1] };
}

bool LayerUsesRoutedParent(int32_t parent_id, std::string_view attachment) {
    return parent_id != 0 && attachment.empty();
}

struct WPEmptyObject {
    int32_t              id { 0 };
    std::string          name;
    std::array<float, 3> origin { 0.0f, 0.0f, 0.0f };
    std::array<float, 3> scale { 1.0f, 1.0f, 1.0f };
    std::array<float, 3> angles { 0.0f, 0.0f, 0.0f };
    std::array<float, 2> parallaxDepth { wpscene::kDefaultParallaxDepth };
    bool                 parallaxDepthAuthored { false };
    bool                 visible { true };
    VisibleBinding       visible_binding;
    int32_t              parent { 0 };
    std::string          attachment;
    bool                 is_camera_layer { false };
    std::string          camera_name;
    std::string          camera_path;
    float                fov { 50.0f };
    float                zoom { 1.0f };

    bool FromJson(const nlohmann::json& json, fs::VFS&) {
        GET_JSON_NAME_VALUE_NOWARN(json, "name", name);
        GET_JSON_NAME_VALUE_NOWARN(json, "id", id);
        GET_JSON_NAME_VALUE_NOWARN(json, "origin", origin);
        GET_JSON_NAME_VALUE_NOWARN(json, "scale", scale);
        GET_JSON_NAME_VALUE_NOWARN(json, "angles", angles);
        parallaxDepthAuthored =
            json.contains("parallaxDepth") && ! json.at("parallaxDepth").is_null();
        GET_JSON_NAME_VALUE_NOWARN(json, "parallaxDepth", parallaxDepth);
        GET_JSON_NAME_VALUE_NOWARN(json, "visible", visible);
        if (json.contains("visible")) {
            GET_JSON_NAME_VALUE_NOWARN(json.at("visible"), "value", visible_binding.value);
            if (json.at("visible").contains("user") && ! json.at("visible").at("user").is_null()) {
                const auto& user = json.at("visible").at("user");
                if (user.is_string()) {
                    GET_JSON_VALUE(user, visible_binding.user.name);
                } else if (user.is_object()) {
                    GET_JSON_NAME_VALUE_NOWARN(user, "name", visible_binding.user.name);
                    GET_JSON_NAME_VALUE_NOWARN(user, "condition", visible_binding.user.condition);
                }
            }
        }
        GET_JSON_NAME_VALUE_NOWARN(json, "parent", parent);
        GET_JSON_NAME_VALUE_NOWARN(json, "attachment", attachment);
        if (json.contains("camera") && json.at("camera").is_string()) {
            // Camera assets do not have an image/particle/text discriminator, so they otherwise
            // arrive here as empty layers. Preserve their camera marker and authored projection
            // values so ParseEmptyObj can register a runtime camera target instead of a harmless
            // transform-only placeholder.
            GET_JSON_NAME_VALUE_NOWARN(json, "camera", camera_name);
            is_camera_layer = true;
        }
        if (json.contains("path") && json.at("path").is_string()) {
            GET_JSON_NAME_VALUE_NOWARN(json, "path", camera_path);
            if (camera_path.find("scripts/camera_paths_") == 0) {
                is_camera_layer = true;
            }
        }
        GET_JSON_NAME_VALUE_NOWARN(json, "fov", fov);
        GET_JSON_NAME_VALUE_NOWARN(json, "zoom", zoom);
        return true;
    }
};

struct WPShapeObject {
    int32_t                             id { 0 };
    std::string                         name;
    std::string                         shape;
    std::array<float, 3>                origin { 0.0f, 0.0f, 0.0f };
    std::array<float, 3>                scale { 1.0f, 1.0f, 1.0f };
    std::array<float, 3>                angles { 0.0f, 0.0f, 0.0f };
    std::array<float, 2>                size { 0.0f, 0.0f };
    std::array<float, 2>                parallaxDepth { wpscene::kDefaultParallaxDepth };
    bool                                parallaxDepthAuthored { false };
    std::array<float, 3>                color { 1.0f, 1.0f, 1.0f };
    float                               alpha { 1.0f };
    float                               brightness { 1.0f };
    bool                                visible { true };
    bool                                has_size { false };
    VisibleBinding                      visible_binding;
    int32_t                             parent { 0 };
    std::string                         attachment;
    std::vector<wpscene::WPImageEffect> effects;

    bool FromJson(const nlohmann::json& json, fs::VFS& vfs) {
        GET_JSON_NAME_VALUE_NOWARN(json, "name", name);
        GET_JSON_NAME_VALUE_NOWARN(json, "id", id);
        GET_JSON_NAME_VALUE_NOWARN(json, "shape", shape);
        GET_JSON_NAME_VALUE_NOWARN(json, "origin", origin);
        GET_JSON_NAME_VALUE_NOWARN(json, "scale", scale);
        GET_JSON_NAME_VALUE_NOWARN(json, "angles", angles);
        if (json.contains("size") && ! json.at("size").is_null()) {
            GET_JSON_NAME_VALUE_NOWARN(json, "size", size);
            has_size = size[0] > 0.0f && size[1] > 0.0f;
        }
        parallaxDepthAuthored =
            json.contains("parallaxDepth") && ! json.at("parallaxDepth").is_null();
        GET_JSON_NAME_VALUE_NOWARN(json, "parallaxDepth", parallaxDepth);
        GET_JSON_NAME_VALUE_NOWARN(json, "color", color);
        GET_JSON_NAME_VALUE_NOWARN(json, "alpha", alpha);
        GET_JSON_NAME_VALUE_NOWARN(json, "brightness", brightness);

        if (json.contains("visible") && ! json.at("visible").is_null()) {
            const auto& visible_json = json.at("visible");
            if (visible_json.is_boolean()) {
                GET_JSON_VALUE_NOWARN(visible_json, visible);
                visible_binding.value = visible;
            } else if (visible_json.is_object()) {
                // Shape layers can be driven by the same user/script visibility contracts as image
                // layers. Preserve the authored fallback and binding instead of treating the whole
                // object as a boolean, otherwise direct-draw effects would materialize with the
                // wrong initial visibility and runtime toggles would have no stable target.
                GET_JSON_NAME_VALUE_NOWARN(visible_json, "value", visible_binding.value);
                visible = visible_binding.value;
                if (visible_json.contains("user") && ! visible_json.at("user").is_null()) {
                    const auto& user = visible_json.at("user");
                    if (user.is_string()) {
                        GET_JSON_VALUE(user, visible_binding.user.name);
                    } else if (user.is_object()) {
                        GET_JSON_NAME_VALUE_NOWARN(user, "name", visible_binding.user.name);
                        GET_JSON_NAME_VALUE_NOWARN(
                            user, "condition", visible_binding.user.condition);
                    }
                }
            }
        }

        GET_JSON_NAME_VALUE_NOWARN(json, "parent", parent);
        GET_JSON_NAME_VALUE_NOWARN(json, "attachment", attachment);

        if (json.contains("effects") && json.at("effects").is_array()) {
            for (const auto& effect_json : json.at("effects")) {
                wpscene::WPImageEffect effect;
                if (effect.FromJson(effect_json, vfs)) {
                    effects.push_back(std::move(effect));
                } else {
                    LOG_ERROR(
                        "ShapeObject: effect parse failed, layer=%d name='%s'", id, name.c_str());
                }
            }
        }
        return true;
    }
};

// WPModelObject's definition lives in the shared header so both parser units see
// the same type; the JSON loader stays here beside the other FromJson loaders.
bool WPModelObject::FromJson(const nlohmann::json& json, fs::VFS&) {
        GET_JSON_NAME_VALUE_NOWARN(json, "name", name);
        GET_JSON_NAME_VALUE_NOWARN(json, "id", id);
        GET_JSON_NAME_VALUE_NOWARN(json, "origin", origin);
        GET_JSON_NAME_VALUE_NOWARN(json, "scale", scale);
        GET_JSON_NAME_VALUE_NOWARN(json, "angles", angles);
        GET_JSON_NAME_VALUE_NOWARN(json, "visible", visible);
        if (json.contains("visible") && json.at("visible").is_object()) {
            GET_JSON_NAME_VALUE_NOWARN(json.at("visible"), "value", visible_binding.value);
            if (json.at("visible").contains("user") && ! json.at("visible").at("user").is_null()) {
                const auto& user = json.at("visible").at("user");
                if (user.is_string()) {
                    GET_JSON_VALUE(user, visible_binding.user.name);
                } else if (user.is_object()) {
                    GET_JSON_NAME_VALUE_NOWARN(user, "name", visible_binding.user.name);
                    GET_JSON_NAME_VALUE_NOWARN(user, "condition", visible_binding.user.condition);
                }
            }
        }
        GET_JSON_NAME_VALUE_NOWARN(json, "parent", parent);
        GET_JSON_NAME_VALUE_NOWARN(json, "attachment", attachment);
        if (const auto source = json.find("model"); source != json.end()) {
            if (source->is_string()) {
                model = source->get<std::string>();
            } else if (source->is_number_integer() && *source > 0 &&
                       *source <= std::numeric_limits<uint32_t>::max()) {
                model_token = source->get<uint32_t>();
            }
        }
        GET_JSON_NAME_VALUE_NOWARN(json, "perspective", perspective);
        GET_JSON_NAME_VALUE_NOWARN(json, "skin", skin);
        // This field is a literal boolean, not a script/user property. Missing and non-boolean
        // values both retain the default inclusion in the reflected-owner list.
        reflected = ReadJsonLiteralBoolean(json, "reflected", true);
        GET_JSON_NAME_VALUE_NOWARN(json, "castshadow", castshadow);
        if (json.contains("animationlayers") && json.at("animationlayers").is_array()) {
            for (const auto& animation_json : json.at("animationlayers")) {
                WPPuppetLayer::AnimationLayer layer;
                GET_JSON_NAME_VALUE(animation_json, "animation", layer.id);
                GET_JSON_NAME_VALUE_NOWARN(animation_json, "name", layer.name);
                GET_JSON_NAME_VALUE(animation_json, "blend", layer.blend);
                GET_JSON_NAME_VALUE(animation_json, "rate", layer.rate);
                GET_JSON_NAME_VALUE_NOWARN(animation_json, "additive", layer.additive);
                GET_JSON_NAME_VALUE_NOWARN(animation_json, "visible", layer.visible);
                animation_layers.push_back(layer);
            }
        }
        return ! model.empty() || model_token != 0;
}


using WPObjectVar =
    std::variant<wpscene::WPImageObject, wpscene::WPParticleObject, wpscene::WPSoundObject,
                 wpscene::WPLightObject, wpscene::WPTextObject, WPModelObject, WPShapeObject,
                 WPEmptyObject>;




namespace
{

bool UsesShaderColorBlendMode(int32_t color_blend_mode) {
    return color_blend_mode >= 1 && color_blend_mode <= 30;
}

BlendMode ResolveObjectFinalBlend(BlendMode authored_blend, int32_t color_blend_mode) {
    return color_blend_mode == 31 ? BlendMode::Additive : authored_blend;
}

bool ResolveObjectVisibility(bool raw_visible, const VisibleBinding& binding,
                             const UserPropertyMap* user_properties) {
    if (! binding.hasUserBinding()) return raw_visible;
    return EvaluateVisibleBinding(binding, user_properties);
}

bool EffectVisibilityCanChangeAtRuntime(const wpscene::WPImageEffect& effect) {
    if (! effect.visible_json.is_object()) return false;

    // These are the three runtime producers consumed by WPSceneParserBindings. A plain object with
    // only `value` is static, while any non-null producer requires a stable effect target and a
    // conditional execution route for the lifetime of the already-built graph.
    for (std::string_view producer : { "user", "script", "animation" }) {
        const std::string key(producer);
        if (effect.visible_json.contains(key) && ! effect.visible_json.at(key).is_null()) {
            return true;
        }
    }
    return false;
}

bool ResolveEffectVisibility(const wpscene::WPImageEffect& effect,
                             const UserPropertyMap*        user_properties) {
    return ResolveObjectVisibility(effect.visible, effect.visible_binding, user_properties);
}

// Shared with WPSceneParserBindings.cpp (declared in WPSceneParserShared.hpp).
} // namespace

bool IsCameraLayerObjectJson(const nlohmann::json& object_json) {
    if (! object_json.is_object()) return false;
    if (object_json.contains("camera") && object_json.at("camera").is_string()) return true;
    if (! object_json.contains("path") || ! object_json.at("path").is_string()) return false;

    // Camera assets can be serialized as otherwise-empty objects that only carry a camera path.
    // Treat those as camera layers too, because their zoom/origin properties still drive the
    // active view even when the path file itself contains no authored points.
    const auto path = object_json.at("path").get<std::string>();
    return path.find("scripts/camera_paths_") == 0;
}

bool IsCameraLayerRuntimeProperty(std::string_view property_name) {
    return property_name == "visible" || property_name == "origin" || property_name == "angles" ||
           property_name == "zoom" || property_name == "fov";
}

namespace
{

void PopulateGlobalBaseUniforms(ParseContext& context, const Scene& scene) {
    auto& gb                   = context.global_base_uniforms;
    gb["g_ViewUp"]             = std::array { 0.0f, 1.0f, 0.0f };
    gb["g_ViewRight"]          = std::array { 1.0f, 0.0f, 0.0f };
    gb["g_ViewForward"]        = std::array { 0.0f, 0.0f, -1.0f };
    gb["g_TexelSize"]          = std::array { 1.0f / 1920.0f, 1.0f / 1080.0f };
    gb["g_TexelSizeHalf"]      = std::array { 1.0f / 1920.0f / 2.0f, 1.0f / 1080.0f / 2.0f };
    gb["g_LightAmbientColor"]  = scene.ambientColor;
    gb["g_LightSkylightColor"] = scene.skylightColor;
    gb["g_NormalModelMatrix"]  = ShaderValue::fromMatrix(Matrix4f::Identity());

    if (context.ortho_w > 0 && context.ortho_h > 0) {
        gb["g_TexelSize"]     = std::array { 1.0f / static_cast<float>(context.ortho_w),
                                             1.0f / static_cast<float>(context.ortho_h) };
        gb["g_TexelSizeHalf"] = std::array { 1.0f / static_cast<float>(context.ortho_w) / 2.0f,
                                             1.0f / static_cast<float>(context.ortho_h) / 2.0f };
    }
}

void CollectSceneNodeRefs(const std::shared_ptr<SceneNode>&                           node,
                          std::unordered_map<SceneNode*, std::shared_ptr<SceneNode>>& refs) {
    if (! node) return;
    refs[node.get()] = node;
    for (const auto& child : node->GetChildren()) {
        CollectSceneNodeRefs(child, refs);
    }
}

int32_t AllocateDynamicLayerId(const Scene& scene) {
    int32_t max_id = 0;
    for (const auto layer_id : scene.layerOrder) {
        max_id = std::max(max_id, layer_id);
    }
    // Every registered layer-node slot lives on a SceneObject, so scanning the identity map covers
    // the former layerNodes keys (and any identity-bearing id beyond them, which only makes the
    // allocated id safer against reuse).
    for (const auto& [layer_id, _] : scene.sceneObjects) {
        (void)_;
        max_id = std::max(max_id, layer_id);
    }
    // Runtime-node records live on SceneObjects, so the identity scan above already covers every
    // id the former objectRuntimeNodes key scan contributed.
    return max_id + 1;
}

void GenCardMesh(SceneMesh& mesh, const std::array<uint16_t, 2> size,
                 const std::array<float, 8>& texCoord = ImageCardTexCoords()) {
    SceneVertexArray vertex(
        {
            { WE_IN_POSITION.data(), VertexType::FLOAT3 },
            { WE_IN_TEXCOORD.data(), VertexType::FLOAT2 },
        },
        4);
    vertex.SetVertex(WE_IN_POSITION, ImageCardPositions(size[0], size[1]));
    vertex.SetVertex(WE_IN_TEXCOORD, texCoord);
    mesh.AddVertexArray(std::move(vertex));
    SceneIndexArray indices(2);
    indices.AssignHalf(0, ImageCardIndices);
    mesh.AddIndexArray(std::move(indices));
}

void CompleteImageSourceMappings(ParseContext& context) {
    // Resource metadata and painter order are independent. An earlier reader may sample a
    // later source's previous contents, but its geometry must already use that source's real
    // physical/content extent before the first upload. Finish only the mappings deferred by
    // materialization; do not issue source draws, change layer order or rewrite imported UVs.
    for (const auto& pending : context.pending_image_source_mappings) {
        auto& material = *pending.material;
        const auto& name = material.Texture(0);
        const auto target = context.scene->renderTargets.find(name);
        if (target == context.scene->renderTargets.end()) {
            LOG_ERROR("SceneImageSourceMapping: layer=%d texture='%s' remains unregistered "
                      "after resource initialization", pending.layer_id, name.c_str());
            continue;
        }
        const auto resolution = array_cast<float>(target->second.ResolutionVector());
        material.customShader.constValues[WE_GLTEX_RESOLUTION_NAMES[0]] = resolution;
        LOG_INFO("SceneImageSourceMappingReady: layer=%d texture='%s' "
                 "physical=[%.0f %.0f] content=[%.0f %.0f]",
                 pending.layer_id, name.c_str(), resolution[0], resolution[1],
                 resolution[2], resolution[3]);
        // Source dimensions may have been unresolved while this owner was constructed. Complete
        // its display size before selecting card-derived destinations or remembering the source
        // descriptor, including direct images without an effect bridge.
        context.scene->FindSceneObject(pending.layer_id)->ImageSource()->CompleteInitialTexture(
            *context.scene);
        if (pending.destination_policy) {
            // Completing the source wrapper also completes this reader's resource setup.
            // Reuse the same sizing rules as an immediately available texture, then re-intern
            // the destination pair and resize authored FBOs before any graph is prepared.
            // This updates retained bindings without recreating materials, resetting scripts
            // or moving the source draw ahead of the reader in the authored painter order.
            auto& layer = *context.scene->FindImageEffectLayer(pending.layer_id);
            const auto& policy = *pending.destination_policy;
            const auto resolved = ResolveImageDestinationExtent(
                context, policy, material, layer.CardSize());
            const std::array<int32_t, 2> extent {
                ClampDestinationRenderTargetExtent(resolved.extent[0]),
                ClampDestinationRenderTargetExtent(resolved.extent[1]),
            };
            const auto sampler = DestinationRenderTargetSampler(
                policy.force_point_sampling || resolved.suffix == 'n', policy.clamp_uvs);
            layer.SetDestinationUsesCardSize(resolved.uses_card_size);
            layer.RefreshDestinationTargets(*context.scene, extent, sampler);
            LOG_INFO("SceneImageSourceDestinationReady: layer=%d texture='%s' extent=%dx%d "
                     "policy=%s filter=%s wrap=%s",
                     pending.layer_id, name.c_str(), extent[0], extent[1], resolved.policy,
                     TextureFilterName(sampler.magFilter).data(),
                     TextureWrapName(sampler.wrapS).data());
        }
    }
    context.pending_image_source_mappings.clear();
}


void ParseSpecTexName(std::string& name, const Scene* scene, bool skip_blend_background) {
    if (name == "_alias_lightCookie") {
        name = scene && !scene->lighting.cookie_texture.empty() ? scene->lighting.cookie_texture
                                                               : "cookie/flashlight1";
    }
    if (IsSpecTex(name)) {
        if (name == "_rt_FullFrameBuffer") {
            name = skip_blend_background ? std::string_view {} : SpecTex_Default;
        } else if (IsImageLayerCompositeTex(name)) {
            // The private slot is registered under its complete authored name and sampled through
            // ordinary named texture lookup. Rewriting it to a layer id loses the physical slot
            // and can make the consumer sample a later screen publication instead of the private
            // result.
        } else if (name == SpecTex_DefaultPingPong) {
        } else if (sstart_with(name, WE_MIP_MAPPED_FRAME_BUFFER)) {
        } else if (sstart_with(name, WE_EFFECT_PPONG_PREFIX)) {
        } else if (sstart_with(name, WE_HALF_COMPO_BUFFER_PREFIX)) {
        } else if (sstart_with(name, WE_QUARTER_COMPO_BUFFER_PREFIX)) {
        } else if (sstart_with(name, WE_FULL_COMPO_BUFFER_PREFIX)) {
        } else if (name == "_rt_shadowAtlas") {
        } else if (name == kModelReflectionTargetName) {
            // The name can come from a shader's default texture, before model setup has
            // classified its active samplers. Only that classification allocates the target; an
            // unused authored slot does not.
        } else if (scene != nullptr && scene->renderTargets.count(name) != 0) {
            // Effect-local feedback buffers such as `_rt_EightBuffer1_<effect-layer-address>` are
            // registered dynamically from the authored FBO table. They still use Wallpaper Engine's
            // `_rt_` prefix, so the generic special-texture parser sees them, but the scene render
            // target table is the authoritative contract for whether they are valid runtime FBOs.
        } else {
            LOG_ERROR("unknown tex \"%s\"", name.c_str());
        }
    }
}

void ApplyKnownShaderSourceFixes(std::string_view shader_name, ShaderType stage,
                                 std::string& source) {
    if (stage == ShaderType::FRAGMENT && shader_name == "editor/lightclusters" &&
        source.find("g_LClusterData[") != source.npos &&
        source.find("StructuredBuffer<") == source.npos) {
        source.insert(0, "[[vk::binding(30, 0)]] StructuredBuffer<uint> g_LClusterData;\n"
                         "#if LIGHTS_DIRECTIONAL\n"
                         "uniform vec4 g_LDirectional_Color[LIGHTS_DIRECTIONAL];\n#endif\n");
    }

    // Image layers index the columns of the tangent frame. DXC indexes
    // its rows, even when the underlying matrix storage is column-major.
    if (stage == ShaderType::VERTEX &&
        (shader_name == "genericimage3" || shader_name == "genericimage4") &&
        source.find("BuildTangentSpace(") != std::string::npos) {
        constexpr std::string_view read = "normalize(tangentSpace[";
        constexpr std::string_view column = "normalize(transpose(tangentSpace)[";
        for (auto pos = source.find(read); pos != std::string::npos;
             pos = source.find(read, pos + column.size()))
            source.replace(pos, read.size(), column);
    }

    // Wallpaper Engine's stock `genericropeparticle.vert` expands the ribbon with
    // `position += right * uvs.x * 2.0 - 1.0;`, which offsets the whole rope instead
    // of scaling `right` symmetrically around the centerline.
    if (shader_name == "genericropeparticle" && stage == ShaderType::VERTEX) {
        const std::string_view broken = "position += right * uvs.x * 2.0 - 1.0;";
        const auto             pos    = source.find(broken);
        if (pos != std::string::npos) {
            source.replace(pos, broken.size(), "position += right * (uvs.x * 2.0 - 1.0);");
        }
    }

    // Stock volumetricsback.frag is empty. The engine writes window Z into a
    // depth RT and volumetricsfront samples it with texSample2DBackBuffer.
    // This renderer exposes RTs as color images, so publish the same gl_FragCoord.z into .r.
    // The Steam copy is CRLF (`void main() {\r\n}`), so a LF-only search never matched and the
    // empty main left glOutColor at 0 — every ray then had length 0.
    if (shader_name == "volumetricsback" && stage == ShaderType::FRAGMENT &&
        source.find("gl_FragCoord") == std::string::npos) {
        source = "void main() {\n"
                 "\tgl_FragColor = vec4(gl_FragCoord.z, gl_FragCoord.z, gl_FragCoord.z, 1.0);\n"
                 "}\n";
        LOG_INFO("SceneVolumetrics: rewrote volumetricsback.frag to publish window Z");
    }

}

bool IsMaterialRuntimeRenderTarget(const Scene* scene, const std::string& name) {
    // Wallpaper Engine effect FBOs are runtime render targets even when their authored names do not
    // use the `_rt_` prefix. Checking the scene table keeps names like `blur_start_2_<addr>` on the
    // render-target path instead of probing `/assets/materials/<name>.tex` and logging false VFS
    // errors.
    return scene != nullptr && scene->renderTargets.count(name) != 0;
}

void SelectCompiledMaterialDescriptors(SceneMaterialCustomShader& material_shader,
                                       WPShaderInfo& info,
                                       const Set<std::string>& accessed_uniforms) {
    // Raw metadata describes every authored combo. Publish a separate runtime view containing
    // only controls consumed by at least one compiled stage, without pruning the raw aliases,
    // types or defaults that the metadata cache stores. Remove inactive material defaults and
    // base constants together: either map alone would otherwise make the script proxy report
    // a property that the selected program does not own. Unrelated engine defaults stay intact.
    info.activeMaterialAliases.clear();
    auto& defaults = material_shader.shader->default_uniforms;
    defaults       = info.svs;
    const bool trace = wallpaper::diagnostics::Options().trace_material_types;
    for (const auto& [material_name, uniform_name] : info.alias) {
        const bool active = accessed_uniforms.contains(uniform_name);
        if (active) {
            info.activeMaterialAliases.emplace(material_name, uniform_name);
        } else {
            defaults.erase(uniform_name);
            material_shader.constValues.erase(uniform_name);
        }
        if (trace) {
            LOG_INFO("SceneMaterialDescriptorUsage: shader='%s' material-value='%s' uniform='%s' "
                     "active=%s",
                     material_shader.shader->name.c_str(), material_name.c_str(),
                     uniform_name.c_str(), active ? "true" : "false");
        }
    }
}

std::optional<std::array<float, 2>> ResolveSystemTextureReferenceSize(
    const Scene& scene, const wpscene::WPMaterial& material, std::string_view authored_texture) {
    std::array<int32_t, 2> size {};
    const auto& reference = material.usertexturereference;
    if (reference.is_object()) {
        const auto width = reference.find("width");
        const auto height = reference.find("height");
        if (width != reference.end() && width->is_number() &&
            height != reference.end() && height->is_number()) {
            size = { width->get<int32_t>(), height->get<int32_t>() };
        }
    }
    // Both explicit dimensions must remain nonzero after integer conversion. Otherwise the
    // material takes its authored texture's logical size, including sprite reference geometry.
    // Keep the material's two 16-bit dimensions separate from the full-resolution texture
    // descriptor: media artwork resolution must not silently become the layer's display size.
    if (size[0] == 0 || size[1] == 0) {
        const auto metadata = SceneImageSource::ResolveMetadata(scene, authored_texture);
        if (!metadata) return std::nullopt;
        size = { static_cast<int32_t>(metadata->content_size[0]),
                 static_cast<int32_t>(metadata->content_size[1]) };
    }
    if (size[0] == 0 || size[1] == 0) return std::nullopt;
    return std::array { static_cast<float>(static_cast<uint16_t>(size[0])),
                        static_cast<float>(static_cast<uint16_t>(size[1])) };
}

// LoadMaterial is shared with WPSceneParserPostFx.cpp (declared in
// WPSceneParserShared.hpp), so it needs external linkage; the anonymous
// namespace resumes right after it.
} // namespace

std::optional<MaterialLoadResult>
LoadMaterial(fs::VFS& vfs, const wpscene::WPMaterial& wpmat, Scene* pScene,
             SceneMaterial* pMaterial, WPShaderValueData* pSvData,
             const UserPropertyMap* user_properties,
             WPShaderInfo*          pWPShaderInfo,
             GeometryStagePolicy geometry_stage) {
    MaterialLoadResult result;

    auto& svData   = *pSvData;
    auto& material = *pMaterial;

    std::unique_ptr<WPShaderInfo> upWPShaderInfo(nullptr);
    if (pWPShaderInfo == nullptr) {
        upWPShaderInfo = std::make_unique<WPShaderInfo>();
        pWPShaderInfo  = upWPShaderInfo.get();
    }

    SceneMaterialCustomShader materialShader;

    auto& shader = materialShader.shader;
    shader       = std::make_shared<SceneShader>();
    shader->name = wpmat.shader;

    auto textures = wpmat.textures;
    if (wpmat.usertextures.size() > textures.size()) {
        textures.resize(wpmat.usertextures.size());
    }
    if (textures.size() > kMaterialTextureCount) {
        LOG_ERROR("SceneMaterial: shader '%s' exceeds the texture slot limit", wpmat.shader.c_str());
        return std::nullopt;
    }
    const auto authored_textures = textures;
    for (usize i = 0; i < wpmat.usertextures.size(); i++) {
        const auto& binding = wpmat.usertextures[i];
        if (binding.empty()) continue;
        if (binding.type == "system") {
            // Keep the authored input intact when the system property has no value. The live
            // handle is resolved by every texture consumer, after effect aliases have selected
            // their current targets.
            material.systemTextureBindings.emplace(
                i, pScene->GetSystemTextureBinding(binding.name));
            if (wallpaper::diagnostics::Options().trace_media_state) {
                LOG_INFO("SceneMaterialSystemTexture: shader='%s' slot=%zu property='%s' "
                         "authored='%s' override='%s'",
                         wpmat.shader.c_str(), i, binding.name.c_str(), textures[i].c_str(),
                         material.systemTextureBindings.at(i)->c_str());
            }
            continue;
        }

        const auto* property = LookupUserPropertyString(user_properties, binding.name);
        if (property == nullptr || property->empty()) continue;

        textures[i] = *property;
    }

    std::vector<WPShaderTexInfo>                 texinfos;
    std::unordered_map<std::string, ImageHeader> texHeaders;
    // The shader parser uses this effective texture list to decide whether a texture-driven combo
    // may expose a sampler branch. User texture bindings must be resolved before this point so a
    // real selected texture still enables its combo, while an empty optional mask slot stays off.
    for (const auto& el : textures) {
        if (el.empty()) {
            texinfos.push_back({ false });
        } else if (! IsSpecTex(el) && ! IsMaterialRuntimeRenderTarget(pScene, el)) {
            const auto& texh = pScene->imageParser->ParseHeader(el, ImageRead::Probe);
            texHeaders[el]   = texh;
            if (texh.count == 0) {
                // Keep the authored sampler enabled. Disabling it here would
                // hide a missing texture behind its own conditional branch.
                texinfos.push_back({ true });
                continue;
            }
            if (texh.extraHeader.count("compo1") == 0) {
                texinfos.push_back({ false });
                continue;
            }
            const auto compo_flag = [&texh](const char* key) {
                const auto it = texh.extraHeader.find(key);
                return it != texh.extraHeader.end() && it->second.val != 0;
            };
            texinfos.push_back({ true,
                                 {
                                     compo_flag("compo1"),
                                     compo_flag("compo2"),
                                     compo_flag("compo3"),
                                     compo_flag("compo4"),
                                 } });
        } else {
            // Runtime render targets should expose sampler metadata to the shader preprocessor just
            // like `_rt_` textures. Their exact dimensions are resolved below from
            // SceneRenderTarget, so no material header lookup is needed here.
            WPShaderTexInfo texinfo { .enabled = true };
            if (pScene != nullptr) {
                const auto rt_it = pScene->renderTargets.find(el);
                if (rt_it != pScene->renderTargets.end()) {
                    // Render-target sampling conventions travel with the bound texture slot. This
                    // keeps screen-space reflection correction generic and avoids changing the
                    // producer pass viewport, which would also affect geometry and culling.
                    texinfo.screenSpaceSampleYFlip = rt_it->second.screenSpaceSampleYFlip;
                }
            }
            texinfos.push_back(texinfo);
        }
    }

    const bool uses_geometry = wpmat.shader != "HLSL/dx11playlisttransition" ||
        (wpmat.combos.contains("FADEEFFECT") && wpmat.combos.at("FADEEFFECT") == 16);
    const bool allow_geometry = geometry_stage == GeometryStagePolicy::MatchMaterial &&
                                pScene->geometryShadersEnabled && uses_geometry;
    const auto& lights = pScene->lighting;
    const auto header = [&](size_t slot) -> const ImageHeader* {
        if (slot >= textures.size()) return nullptr;
        const auto it = texHeaders.find(textures[slot]);
        return it == texHeaders.end() ? nullptr : &it->second;
    };
    const auto* texture = header(0);
    std::optional<BuiltinShaderProgram> builtin;
    if ((wpmat.shader == "genericparticle" || wpmat.shader == "genericropeparticle") &&
        allow_geometry) {
        builtin = FindBuiltinParticleShader(vfs, wpmat, texture, pWPShaderInfo->combos, header(1));
    } else if (wpmat.shader.starts_with("effects/")) {
        builtin = FindBuiltinEffectShader(vfs, wpmat);
    } else if (wpmat.shader == "generic4") {
        builtin = FindBuiltinModelShader(vfs, wpmat, texture, pWPShaderInfo->combos);
    } else if ((wpmat.shader == "genericimage4" || wpmat.shader == "genericimage3" ||
                wpmat.shader == "genericimage2") && wpmat.combos.contains("LIGHTING") &&
               wpmat.combos.at("LIGHTING") == 1 && pWPShaderInfo->combos.empty()) {
        builtin = FindBuiltinLitLayer(vfs, wpmat, texture);
    } else {
        // An unlit layer remains unlit even in a scene with other illuminated
        // layers. Select it using pass-local features, including the inputs
        // produced by effect publication and text capture.
        const bool target = textures.size() == 1 &&
            (textures.front() == "_rt_FullFrameBuffer" ||
             IsMaterialRuntimeRenderTarget(pScene, textures.front()));
        builtin = FindBuiltinImageShader(vfs, wpmat, texture,
                                         target && !texinfos.front().screenSpaceSampleYFlip,
                                         pWPShaderInfo->combos);
        if (!builtin && pWPShaderInfo->combos.empty()) {
            builtin = FindBuiltinVolumeShader(vfs, wpmat);
            if (!builtin) builtin = FindBuiltinClassicShader(vfs, wpmat, texture);
        }
    }
    if (!builtin) builtin = FindBuiltinProgram(vfs, wpmat.shader);
    if (builtin && builtin->framebuffer_slot)
        pWPShaderInfo->defTexs.emplace_back(*builtin->framebuffer_slot, "_rt_FullFrameBuffer");
    if (builtin && wallpaper::diagnostics::Options().trace_material_state)
        LOG_INFO("SceneBuiltinShader: name='%s'", wpmat.shader.c_str());

    const std::string shaderPath("/assets/shaders/" + wpmat.shader);

    const bool use_vertex = builtin && !builtin->vertex.empty();
    const bool use_fragment = builtin && !builtin->fragment.empty();
    // Project programs can override a standard name, its includes or a
    // single stage. Do not assume such a shader uses normalized color UVs.
    shader->supportsColorUpscale = use_vertex && use_fragment &&
        (wpmat.shader == "genericimage" || wpmat.shader == "genericimage2" ||
         wpmat.shader == "genericimage3" || wpmat.shader == "genericimage4");
    if (vfs.UsesBuiltinShaders() &&
        ((!use_vertex && !vfs.Contains(shaderPath + ".vert")) ||
         (!use_fragment && !vfs.Contains(shaderPath + ".frag")))) {
        pScene->failedMaterialShaders.insert(wpmat.shader);
        LOG_ERROR("Unavailable built-in shader or incomplete project program: %s",
                  wpmat.shader.c_str());
        return std::nullopt;
    }

    std::vector<WPShaderUnit> sd_units;
    const auto append_stage = [&](ShaderType type, std::string_view suffix, std::string_view source) {
        const auto name = wpmat.shader + std::string(suffix);
        const auto file = "/assets/shaders/" + name;
        std::string content = source.empty() ? fs::GetFileContent(vfs, file) : std::string(source);
        if (content.empty()) {
            if (source.empty()) vfs.ReportInvalidFile(file);
            if (pScene->failedMaterialShaders.insert(wpmat.shader).second)
                LOG_ERROR("SceneMaterial: missing shader stage '%s'", name.c_str());
            return false;
        }
        if (source.empty()) ApplyKnownShaderSourceFixes(wpmat.shader, type, content);
        sd_units.push_back(WPShaderUnit {
            .stage = type,
            .src = std::move(content),
            .preprocess_info = {},
            .debug_name = name,
        });
        return true;
    };
    if (!append_stage(ShaderType::VERTEX, ".vert", builtin ? builtin->vertex : std::string_view {}))
        return std::nullopt;
    if (allow_geometry) {
        const auto geometry = builtin ? builtin->geometry : std::string_view {};
        if (!geometry.empty() || vfs.Contains(shaderPath + ".geom")) {
            if (!append_stage(ShaderType::GEOMETRY, ".geom", geometry)) return std::nullopt;
            result.geometry_stage_loaded = true;
        }
    }
    if (!append_stage(ShaderType::FRAGMENT, ".frag", builtin ? builtin->fragment : std::string_view {}))
        return std::nullopt;

    for (auto& unit : sd_units) {
        unit.src = WPShaderParser::PreShaderSrc(vfs, unit.src, pWPShaderInfo, texinfos);
    }

    bool lighting_v1 { false };
    if (pScene != nullptr) {
        const auto lighting_desc = LightingDescFromScene(*pScene);
        for (auto& unit : sd_units) {
            if (ExpandRequireLightingV1(unit.src, lighting_desc)) lighting_v1 = true;
        }
        if (lighting_v1) {
            LOG_INFO("SceneLightingExpand: shader='%s' point=%d spot=%d directional=%d tube=%d "
                     "shadows=%s",
                     wpmat.shader.c_str(),
                     lighting_desc.point,
                     lighting_desc.spot,
                     lighting_desc.directional,
                     lighting_desc.tube,
                     lighting_desc.shadows ? "true" : "false");
        }
    }

    for (const auto& el : wpmat.combos) {
        pWPShaderInfo->combos[el.first] = std::to_string(el.second);
    }
    if (builtin && wpmat.shader == "genericimage2" && wpmat.combos.contains("LIGHTING") &&
        wpmat.combos.at("LIGHTING") == 1)
        pWPShaderInfo->combos["VIVID_PACKED_LIGHTS"] = "1";
    // Legacy surface programs declare one uniform array per light type.
    // Its extent is part of the executable, independent of live visibility.
    if (wpmat.shader == "genericimage3" || wpmat.shader == "generic3") {
        const auto count = [&](const char* name, int n) {
            if (n > 0) pWPShaderInfo->combos[name] = std::to_string(n);
            else pWPShaderInfo->combos.erase(name);
        };
        count("LIGHTS_POINT", lights.point);
        count("LIGHTS_SPOT", lights.spot);
        count("LIGHTS_TUBE", lights.tube);
        count("LIGHTS_DIRECTIONAL", lights.directional);
    }
    if (builtin && wpmat.shader.starts_with("effects/")) {
        if (UseLegacyBuiltinEffect(vfs, wpmat.shader))
            pWPShaderInfo->combos["VIVID_LEGACY_EFFECTS"] = "1";
        else
            pWPShaderInfo->combos.erase("VIVID_LEGACY_EFFECTS");
    }
    // The compiled stages and the mesh must agree even when an authored combo
    // requests geometry expansion on a device without geometry shaders.
    if (result.geometry_stage_loaded)
        pWPShaderInfo->combos["GS_ENABLED"] = "1";
    else if (geometry_stage != GeometryStagePolicy::Disabled)
        pWPShaderInfo->combos.erase("GS_ENABLED");

    // This host-owned compile flag is not a request for HDR bloom or float output storage.
    // Inject it after authored combinations so every ordinary material loader, including
    // script-created layers and private effect materials, sees the same selected family.
    // The combo list is part of the prepared-shader key; the selected executable also owns
    // descriptor membership, rather than mutating controls on an already compiled program.
    if (pScene->UsesHdrMaterials()) pWPShaderInfo->combos["HDR"] = "1";
    // In a 2D scene every point on a lit layer has the same direction to
    // the viewer. Keep the flag out of unrelated materials' cache keys.
    if (std::any_of(sd_units.begin(), sd_units.end(), [](const WPShaderUnit& unit) {
            return unit.src.find("SCENE_ORTHO") != std::string::npos;
        })) {
        if (pScene->cameraOrthographic) pWPShaderInfo->combos["SCENE_ORTHO"] = "1";
        else pWPShaderInfo->combos.erase("SCENE_ORTHO");
    }

    if (wpmat.shader == "editor/lightclusters") {
        // LightingV1 supplies all non-directional lights to every draw.
        // Describe this single grid cell in pages of at most 63 lights
        // per type, using the same compact header as the debug shader.
        const auto cones = static_cast<uint32_t>(lights.point + lights.spot);
        const auto tubes = static_cast<uint32_t>(lights.tube);
        const auto count = cones + tubes;
        const auto pages = std::max(1u, (std::max(cones, tubes) + 62u) / 63u);
        auto& grid = shader->storage_words;
        grid.resize(pages + count);
        uint32_t index = 0;
        for (uint32_t page = 0; page < pages; ++page) {
            const auto portion = [page](uint32_t n) {
                return n > page * 63 ? std::min(63u, n - page * 63) : 0u;
            };
            const uint32_t a = portion(cones), b = portion(tubes);
            grid[page] = (pages + index) | (a << 20u) | (b << 26u);
            index += a + b;
        }
        for (uint32_t i = 0; i < count; ++i) grid[pages + i] = i;
        pWPShaderInfo->combos["LIGHTS_MAX"] = std::to_string(std::max(count, 1u));
        pWPShaderInfo->combos["LIGHTS_DIRECTIONAL"] = std::to_string(lights.directional);
        pWPShaderInfo->baseConstSvs["g_LCluster_GridParams"] = std::array { 1.f, 1.f, 1.f, 1.f };
        pWPShaderInfo->baseConstSvs["g_LCluster_ZParams"] =
            std::array { 0.f, 0.f, static_cast<float>(pages - 1), 0.f };
    }

    if (lighting_v1 && pScene != nullptr) {
        if (!lights.cookie_texture.empty()) pWPShaderInfo->combos["LIGHTS_COOKIE"] = "1";
        if (pScene->shadows.quality != 0 && SceneHasShadowLights(*pScene)) {
            pWPShaderInfo->combos["LIGHTS_SHADOW_MAPPING"]         = "1";
            pWPShaderInfo->combos["LIGHTS_SHADOW_MAPPING_QUALITY"] =
                std::to_string(pScene->shadows.quality);
        }
    }

    const auto feature = [&](const char* key) {
        const auto flag = pWPShaderInfo->combos.find(key);
        return flag != pWPShaderInfo->combos.end() && flag->second != "0";
    };
    if (feature("LIGHTS_SHADOW_MAPPING_QUALITY") && feature("SHADOW_PCSS_ENABLED"))
        pWPShaderInfo->defTexs.emplace_back(kShadowDepthSlot, SpecTex_ShadowAtlas);
    const auto version = pWPShaderInfo->combos.find("SHADERVERSION");
    if (version != pWPShaderInfo->combos.end() &&
        BuiltinComboNumber(version->second).value_or(0) >= 70) {
        if (feature("LIGHTS_SHADOW_MAPPING_QUALITY"))
            pWPShaderInfo->defTexs.emplace_back(kShadowCompareSlot, SpecTex_ShadowAtlas);
        if (feature("LIGHTS_COOKIE"))
            pWPShaderInfo->defTexs.emplace_back(kLightCookieSlot, "_alias_lightCookie");
    }

    // Both generations prepare opacity before the rasterizer selects samples.
    // Keep the material program independent of live sample-count changes.
    if (wpmat.blending == "alphatocoverage") {
        pWPShaderInfo->combos["NATIVEBLENDPREP"] = "2";
        pWPShaderInfo->combos["ALPHATOCOVERAGE"] = "1";
        // These layers share a program for ordinary draws. Only their coverage
        // ramps differ, and genericimage2 passes its opacity through unchanged.
        if (builtin && (wpmat.shader == "genericimage3" || wpmat.shader == "genericimage4"))
            pWPShaderInfo->combos["VIVID_IMAGE_COVERAGE"] = wpmat.shader.back();
    }

    std::array<std::optional<TextureFormat>, WE_GLTEX_NAMES.size()> deferred_formats {};
    bool has_deferred_formats = false;
    if (pWPShaderInfo->defTexs.size() > 0) {
        for (const auto& t : pWPShaderInfo->defTexs) {
            const auto slot = static_cast<usize>(t.first);
            if (slot >= deferred_formats.size()) continue;
            if (textures.size() > t.first) {
                if (! textures.at(t.first).empty()) continue;
            } else {
                textures.resize(t.first + 1);
            }
            textures[t.first] = t.second;
            // Metadata includes defaults from inactive branches. Preserve
            // their sampler formats in the compile key and open them only
            // if the compiled stages access a sampler or its dimensions.
            // Project overrides still need full header and sprite handling.
            const auto& key = t.second;
            const bool cookie = key == "_alias_lightCookie" && lights.cookie_texture.empty();
            const bool single_channel = key == "gradient/gradient_toon_smooth";
            if (!cookie && !single_channel && key != "util/noise" && key != "util/clouds_256" &&
                key != "gradient/gradient_fire" && key != "gradient/gradient_iridescent")
                continue;
            if (slot < wpmat.usertextures.size() && !wpmat.usertextures[slot].empty()) continue;
            const auto file = cookie ? "/assets/materials/cookie/flashlight1.tex" :
                                       "/assets/materials/" + key + ".tex";
            if (vfs.ContainsBeforeMount(file, "assets")) continue;
            deferred_formats[slot] = single_channel ? TextureFormat::R8 : TextureFormat::RGBA8;
            has_deferred_formats = true;
        }
    }

    // genericimage2 declares a background sampler for its optional blend operation.
    // A framebuffer selected as the actual layer image is independent of that sampler.
    const bool no_blend_background = wpmat.shader == "genericimage2" &&
        !exists(pWPShaderInfo->combos, "BLENDMODE");
    for (usize i = 0; i < textures.size(); i++) {
        const auto resolve_texture_key = [skip = i == 4 && no_blend_background]
            (Scene& scene, std::string key) {
                ParseSpecTexName(key, &scene, skip);
                return key;
            };
        std::string name = textures.at(i);
        name = resolve_texture_key(*pScene, std::move(name));
        const auto* binding = i < wpmat.usertextures.size() ? &wpmat.usertextures[i] : nullptr;
        if (binding != nullptr && !binding->empty() && binding->type != "system") {
            // The initial override must not replace the material's authored input. Apply shader
            // defaults to that input independently, so a later empty property resolves exactly
            // as a cold material with no override. Only the selected texture is loaded now.
            auto authored = authored_textures.at(i);
            if (authored.empty()) {
                for (const auto& [slot, key] : pWPShaderInfo->defTexs) {
                    if (slot == static_cast<int>(i) && !key.empty()) {
                        authored = key;
                        break;
                    }
                }
            }
            authored = resolve_texture_key(*pScene, std::move(authored));
            material.textures.push_back(authored);
            const auto* property = LookupUserPropertyString(user_properties, binding->name);
            const auto selected = property != nullptr && !property->empty()
                ? std::optional<std::string>(name) : std::nullopt;
            material.userTextureBindings.emplace(i, SceneMaterial::UserTextureSlot {
                pScene->RegisterUserTextureBinding(binding->name, std::move(authored), selected,
                                                   resolve_texture_key, !authored_textures[i].empty())
            });
        } else {
            material.textures.push_back(name);
        }
        material.defines.push_back("g_Texture" + std::to_string(i));
        if (name.empty()) {
            continue;
        }
        if (i < deferred_formats.size() && deferred_formats[i]) {
            SetTextureFormatShaderDefine(*pWPShaderInfo, i, *deferred_formats[i]);
            continue;
        }

        std::array<i32, 4> resolution {};
        if (IsSpecTex(name) || IsMaterialRuntimeRenderTarget(pScene, name)) {
            if (pScene->renderTargets.count(name) != 0) {
                const auto& rt = pScene->renderTargets.at(name);
                // Runtime render targets may keep a larger physical allocation than the logical
                // content they currently store. Forwarding the authored content extent through
                // `.zw` preserves Wallpaper Engine's original "sample area" contract for effects
                // that distinguish between allocated size and meaningful image size.
                resolution = rt.ResolutionVector();
            } else if (name == kModelReflectionTargetName) {
                // Receiver detection follows compilation. Seed its screen-sized resolution
                // without allocating a target for every material mentioning the name. The
                // live updater reads the registered receiver target after model setup.
                resolution = pScene->renderTargets.at(std::string(SpecTex_Default))
                                 .ResolutionVector();
            } else if (!IsImageLayerCompositeTex(name)) {
                LOG_ERROR("%s not found in render targets", name.c_str());
            }
        } else {
            auto [entry, inserted] = texHeaders.try_emplace(name);
            if (inserted) entry->second = pScene->imageParser->ParseHeader(name, ImageRead::Probe);
            const auto& texh = entry->second;
            SetTextureFormatShaderDefine(*pWPShaderInfo, i, texh.format);
            if (texh.count == 0) {
                // Both explicit slots and defaults can come from an inactive
                // shader branch. Only a live sampler or dimension needs the file.
                deferred_formats[i] = texh.format;
                has_deferred_formats = true;
                continue;
            }
            if (texh.mipmap_larger) {
                resolution = { texh.width, texh.height, texh.mapWidth, texh.mapHeight };
            } else {
                resolution = { texh.mapWidth, texh.mapHeight, texh.mapWidth, texh.mapHeight };
            }
            // Parse-time values use the authored header. After GPU upload the
            // shader updater overwrites g_TextureNResolution from
            // EffectiveImportedTextureResolution() so half/auto follow the
            // bind-path GPU extent.

            pScene->RegisterTextureFromHeader(name, texh);
            if (i == 0) result.primary_sprite = pScene->textures.at(name).isSprite;
            if ((pScene->textures.at(name)).isSprite) {
                material.hasSprite = true;
                const auto& f1     = texh.spriteAnim.GetCurFrame();
                if (wpmat.shader == "genericparticle" || wpmat.shader == "genericropeparticle") {
                    pWPShaderInfo->combos["SPRITESHEET"] = "1";
                    pWPShaderInfo->combos["THICKFORMAT"] = "1";
                    if (algorism::IsPowOfTwo((u32)texh.width) &&
                        algorism::IsPowOfTwo((u32)texh.height)) {
                        pWPShaderInfo->combos["SPRITESHEETBLENDNPOT"] = "1";
                        resolution = ResolvePaddedSpriteSheetResolution(texh, f1);
                    }
                    materialShader.constValues["g_RenderVar1"] = std::array {
                        f1.xAxis[0], f1.yAxis[1], (float)(texh.spriteAnim.numFrames()), f1.rate
                    };
                }
            }
        }
        if (! resolution.empty()) {
            const std::string gResolution = WE_GLTEX_RESOLUTION_NAMES[i];

            materialShader.constValues[gResolution] = array_cast<float>(resolution);
        }
    }
    Set<std::string> accessed_uniforms;
    Set<uint> accessed_slots;
    const auto uses_default = [&](uint i) {
        return accessed_slots.contains(i) ||
               accessed_uniforms.contains(WE_GLTEX_RESOLUTION_NAMES[i]) ||
               accessed_uniforms.contains(WE_GLTEX_TEXEL_NAMES[i]) ||
               accessed_uniforms.contains(WE_GLTEX_ROTATION_NAMES[i]) ||
               accessed_uniforms.contains(WE_GLTEX_TRANSLATION_NAMES[i]) ||
               accessed_uniforms.contains(WE_GLTEX_MIPMAPINFO_NAMES[i]);
    };
    const auto deferred_name = [&](uint i) -> const std::string& {
        // A user selection replaces the file. A system image retains
        // the authored file's reference extent.
        return material.userTextureBindings.contains(i)
            ? material.Texture(i) : material.textures[i];
    };

    // A shared library can supply a different texture format from the
    // default. Resolve only the slots reached by the compiled program.
    // Each retry fixes at least one slot to its actual header and may
    // expose another sampler in a previously inactive branch. Compilation
    // rewrites the stages, so restart from the unprocessed sources.
    std::vector<WPShaderUnit> original_units;
    if (has_deferred_formats) original_units = sd_units;
    for (;;) {
        if (!WPShaderParser::CompileToSpv(
                pScene->scene_id, sd_units, shader->codes, vfs, pWPShaderInfo, texinfos)) {
            if (pScene->failedMaterialShaders.insert(wpmat.shader).second)
                LOG_ERROR("SceneMaterial: shader '%s' compilation failed", wpmat.shader.c_str());
            return std::nullopt;
        }
        if (!WPShaderParser::ReflectUniforms(shader->codes, accessed_uniforms,
                                             has_deferred_formats ? &accessed_slots : nullptr))
            return std::nullopt;
        if (!has_deferred_formats) break;
        bool recompile = false;
        for (uint i = 0; i < material.textures.size(); ++i) {
            if (i >= deferred_formats.size() || !deferred_formats[i] || !uses_default(i)) continue;
            const auto& name = deferred_name(i);
            auto& header = texHeaders[name];
            if (header.count <= 0) header = pScene->imageParser->ParseHeader(name);
            if (header.count <= 0) return std::nullopt;
            if (*deferred_formats[i] == header.format) continue;
            deferred_formats[i] = header.format;
            SetTextureFormatShaderDefine(*pWPShaderInfo, i, header.format);
            recompile = true;
        }
        if (!recompile) break;
        sd_units = original_units;
    }

    if (wallpaper::diagnostics::Options().trace_material_state) {
        const auto hdr = pWPShaderInfo->combos.find("HDR");
        LOG_INFO("SceneMaterialQuality: shader='%s' postprocessing=%d host-hdr=%s hdr-combo='%s'",
                 wpmat.shader.c_str(), pScene->bloom.quality,
                 pScene->UsesHdrMaterials() ? "true" : "false",
                 hdr != pWPShaderInfo->combos.end() ? hdr->second.c_str() : "unset");
    }

    material.blenmode = ParseBlendMode(wpmat.blending);
    material.cullMode = wpmat.cullmode == "nocull" ? SceneCullMode::None : SceneCullMode::Back;
    material.alphaWriting = wpmat.alphawriting == "enabled" ? SceneAlphaWriting::Enabled
        : wpmat.alphawriting == "disabled" ? SceneAlphaWriting::Disabled
        : SceneAlphaWriting::Default;
    material.depthTest = wpmat.depthtest == "enabled";
    material.depthWrite = wpmat.depthwrite == "enabled";

    for (uint i = 0; i < material.textures.size(); i++) {
        // A material texture can deform vertices before the fragment stage runs. Retain slots
        // referenced by any active stage; descriptor reflection below remains the final authority
        // for the selected compiled program, including samplers optimized out by the compiler.
        const bool deferred = i < deferred_formats.size() && deferred_formats[i].has_value();
        const bool active = deferred ? uses_default(i) :
            std::any_of(sd_units.begin(), sd_units.end(), [i](const auto& unit) {
                return exists(unit.preprocess_info.active_tex_slots, i);
            });
        if (!active) {
            material.textures[i].clear();
            material.systemTextureBindings.erase(i);
            material.systemTextureReferences.erase(i);
            // An optional sampler can be absent from the current program.
            // Keep the property observer alive without retaining its image.
            if (auto user = material.userTextureBindings.find(i);
                user != material.userTextureBindings.end()) user->second.active = false;
        } else if (deferred) {
            const auto& name = deferred_name(i);
            const auto& header = texHeaders.at(name);
            pScene->RegisterTextureFromHeader(name, header);
            const std::array<i32, 4> resolution {
                header.mipmap_larger ? header.width : header.mapWidth,
                header.mipmap_larger ? header.height : header.mapHeight,
                header.mapWidth, header.mapHeight
            };
            materialShader.constValues[WE_GLTEX_RESOLUTION_NAMES[i]] = array_cast<float>(resolution);
        } else if (material.systemTextureBindings.contains(i)) {
            if (const auto size = ResolveSystemTextureReferenceSize(*pScene, wpmat, material.textures[i])) {
                const bool keep_aspect = wpmat.usertextures.at(i).keepaspect;
                material.systemTextureReferences.emplace(i, SceneMaterial::TextureReference {
                    .size = *size, .keepAspect = keep_aspect,
                });
                if (wallpaper::diagnostics::Options().trace_media_state) {
                    LOG_INFO("SceneMaterialSystemTextureReference: shader='%s' slot=%u "
                             "authored='%s' reference=[%.3f %.3f] keep-aspect=%s",
                             wpmat.shader.c_str(), i, material.textures[i].c_str(),
                             (*size)[0], (*size)[1], keep_aspect ? "true" : "false");
                }
            }
        }
    }

    for (const auto& el : pWPShaderInfo->baseConstSvs) {
        materialShader.constValues[el.first] = el.second;
    }
    SelectCompiledMaterialDescriptors(materialShader, *pWPShaderInfo, accessed_uniforms);
    material.customShader = materialShader;
    material.name         = wpmat.shader;
    // Runtime proxies, cold constants and dynamic registrations share the selected descriptor
    // view. A metadata declaration excluded by the compiled program must not recreate a member
    // through an authored script, animation or user binding after material construction.
    material.uniformAliases = pWPShaderInfo->activeMaterialAliases;
    material.uniformScalarDegrees.clear();
    for (const auto& [property_name, uniform_name] : material.uniformAliases) {
        const auto conversion = pWPShaderInfo->materialConversions.find(uniform_name);
        material.uniformScalarDegrees[uniform_name] =
            conversion != pWPShaderInfo->materialConversions.end() && conversion->second == "rad2deg";
    }

    return result;
}

namespace
{

const char* EffectPublicationMaterialPath(uint32_t scene_version) {
    // The scene's top-level JSON version selects the utility program for private publication,
    // using the unsigned version >= 3 boundary. This decision is independent of the authored
    // source shader, its lighting combos and the renderer's graphics capabilities.
    return scene_version >= 3 ? "/assets/materials/util/effectpassthrough_4.json"
                              : "/assets/materials/util/effectpassthrough.json";
}

bool LoadEffectPublicationSource(ParseContext& context, wpscene::WPMaterial& material) {
    return wpscene::LoadMaterialAsset(*context.vfs, EffectPublicationMaterialPath(context.scene->authoredVersion),
                               material);
}

void SetNeutralPublicationModulation(ShaderValueMap& values) {
    // Publication uses neutral color and alpha when sampling the resolved slot. It preserves
    // those pixels without applying the authored source's tint, opacity or brightness again.
    values["g_Color4"] = std::array<float, 4> { 1.0f, 1.0f, 1.0f, 1.0f };
    values["g_Color"] = std::array<float, 3> { 1.0f, 1.0f, 1.0f };
    values["g_Alpha"] = 1.0f;
    values["g_UserAlpha"] = 1.0f;
    values["g_Brightness"] = 1.0f;
}

void MergeImageSourceProgramBindings(SceneMaterial&, const SceneMaterial&);

bool ConfigureEffectFinalComposite(ParseContext& context, SceneImageEffectLayer& effect_layer,
                                   std::string_view initial_source, int32_t owner_layer_id,
                                   std::string_view         owner_name,
                                   int32_t                  color_blend_mode,
                                   const WPShaderValueData* final_transform_data = nullptr,
                                   const WPMdl* puppet = nullptr,
                                   const SceneMaterial* clipped_material = nullptr) {
    auto& vfs = *context.vfs;

    wpscene::WPMaterial composite_source;
    if (!LoadEffectPublicationSource(context, composite_source)) {
        LOG_ERROR(
            "SceneEffectFinalComposite: layer=%d name='%.*s' failed to load passthrough material",
            owner_layer_id,
            static_cast<int>(owner_name.size()),
            owner_name.data());
        return false;
    }

    if (composite_source.textures.empty()) composite_source.textures.resize(1);
    composite_source.textures[0] = std::string(initial_source);
    // Modes 1..30 are framebuffer-aware shader blend equations. Modes 0 and 31 use the neutral
    // shader variant; mode 31 is expressed by the final fixed-function additive state instead.
    composite_source.combos["BLENDMODE"] =
        UsesShaderColorBlendMode(color_blend_mode) ? color_blend_mode : 0;
    if (puppet != nullptr) {
        // The restored destination receives the imported mesh with this utility program. Skinning
        // samples the owner's current pose at uniform upload; it does not require another local
        // render target or a second animation runtime on this drawing phase.
        WPMdlParser::AddPuppetMatInfo(composite_source, *puppet);
        composite_source.combos["LIGHTING"] = 0;
        composite_source.combos["REFLECTION"] = 0;
    }

    WPShaderInfo composite_shader_info;
    composite_shader_info.baseConstSvs = context.global_base_uniforms;
    SetNeutralPublicationModulation(composite_shader_info.baseConstSvs);

    SceneMaterial     composite_material;
    WPShaderValueData composite_data;
    if (! LoadMaterial(vfs,
                       composite_source,
                       context.scene.get(),
                       &composite_material,
                       &composite_data,
                       context.user_properties,
                       &composite_shader_info)) {
        LOG_ERROR("SceneEffectFinalComposite: layer=%d name='%.*s' material compile failed",
                  owner_layer_id,
                  static_cast<int>(owner_name.size()),
                  owner_name.data());
        return false;
    }
    if (clipped_material != nullptr) {
        // A masked range uses the clipped source executable even when ordinary ranges use
        // the utility publication program. Retain its extra texture dependencies on this
        // invocation, without replacing the resolved slot zero or its neutral modulation.
        MergeImageSourceProgramBindings(composite_material, *clipped_material);
    }
    if (final_transform_data != nullptr) {
        // Publication evaluates the owner's raw transform through the layer binding below.
        // Its destination displacement remains phase-specific: inheriting the owner's parent
        // binding here would apply the hierarchy twice when resolving this draw handle.
        composite_data.CopyParallaxContractFrom(*final_transform_data);
    }
    composite_data.SetEffectLayerProjection(&effect_layer);

    auto composite_mesh = std::make_shared<SceneMesh>();
    composite_mesh->AddMaterial(std::move(composite_material));

    auto& publication = effect_layer.FinalCompositeDraw();
    publication.SetName(std::string(owner_name) + "::publication");
    publication.SetMesh(std::move(composite_mesh));
    context.shader_updater->SetNodeData(&publication, composite_data);
    // Publication stores only its raster resources and projection selection. Its owner reference
    // supplies identity, visibility and placement; no SceneNode is created or registered here.
    effect_layer.SetFinalCompositeSource(std::string(initial_source));
    return true;
}

std::string_view ImageEffectSourcePolicyName(SceneImageEffectLayer::SourcePolicy policy) {
    switch (policy) {
    case SceneImageEffectLayer::SourcePolicy::None: return "none";
    case SceneImageEffectLayer::SourcePolicy::OwnerNode: return "owner-node";
    case SceneImageEffectLayer::SourcePolicy::OwnerNodeAndProxyChildren:
        return "owner-node-and-proxy-children";
    case SceneImageEffectLayer::SourcePolicy::ProxyChildrenOnly: return "proxy-children-only";
    }
    return "unknown";
}

struct ImageEffectCameraClipRange {
    float near_clip { -1.0f };
    float far_clip { 1.0f };
};

PuppetBounds3D TransformPuppetBounds(const PuppetBounds3D& bounds,
                                     const Eigen::Affine3f& transform) {
    PuppetBounds3D result;
    if (!bounds.IsFiniteAndOrdered()) return result;
    for (int x = 0; x < 2; x++) {
        for (int y = 0; y < 2; y++) {
            for (int z = 0; z < 2; z++) {
                result.Include(transform * Eigen::Vector3f {
                    x == 0 ? bounds.min.x() : bounds.max.x(),
                    y == 0 ? bounds.min.y() : bounds.max.y(),
                    z == 0 ? bounds.min.z() : bounds.max.z(),
                });
            }
        }
    }
    return result;
}

TextureSample ResolvePrimaryMaterialSampler(const Scene& scene, const SceneMaterial& material) {
    if (material.textures.empty() || material.Texture(0).empty()) return {};
    const auto& texture_name = material.Texture(0);
    if (const auto texture_it = scene.textures.find(texture_name);
        texture_it != scene.textures.end()) {
        return texture_it->second.sample;
    }
    if (const auto target_it = scene.renderTargets.find(texture_name);
        target_it != scene.renderTargets.end()) {
        return target_it->second.sample;
    }
    return {};
}

void MergeImageSourceProgramBindings(SceneMaterial& material, const SceneMaterial& variant) {
    // Both executables address the same authored bindings. Install additional reflected
    // slots once, before script registration, then leave their live values untouched during
    // program switches. Per-program default uniforms remain owned by each compiled shader.
    material.customShader.constValues.insert(variant.customShader.constValues.begin(),
                                             variant.customShader.constValues.end());
    material.uniformAliases.insert(variant.uniformAliases.begin(), variant.uniformAliases.end());
    material.uniformScalarDegrees.insert(variant.uniformScalarDegrees.begin(),
                                         variant.uniformScalarDegrees.end());
    material.systemTextureBindings.insert(variant.systemTextureBindings.begin(),
                                           variant.systemTextureBindings.end());
    material.systemTextureReferences.insert(variant.systemTextureReferences.begin(),
                                             variant.systemTextureReferences.end());
    for (const auto& [slot, binding] : variant.userTextureBindings) {
        auto [it, inserted] = material.userTextureBindings.emplace(slot, binding);
        if (!inserted && !it->second.active && binding.active) it->second = binding;
    }
    for (size_t slot = 0; slot < variant.textures.size(); ++slot) {
        if (slot >= material.textures.size()) {
            material.textures.push_back(variant.textures[slot]);
            material.defines.push_back(variant.defines[slot]);
        } else if (material.textures[slot].empty()) {
            material.textures[slot] = variant.textures[slot];
        }
    }
}

bool LoadImageMaskedDrawMaterials(
    ParseContext& context, const wpscene::WPImageObject& image, const WPMdl& puppet,
    const WPShaderInfo& source_info, SceneMaterial& material,
    std::shared_ptr<const SceneMesh::MaskedDrawMaterials>& result) {
    auto programs = std::make_shared<SceneMesh::MaskedDrawMaterials>();
    auto clipped_source = image.material;
    WPMdlParser::AddPuppetMatInfo(clipped_source, puppet);
    clipped_source.combos["CLIPPINGUVS"] = 1;
    clipped_source.combos["CLIPPINGTARGET"] = 1;
    constexpr auto coverage_slot = SceneMesh::MaskedDrawMaterials::CoverageTextureSlot;
    clipped_source.textures.resize(std::max(clipped_source.textures.size(), coverage_slot + 1));
    clipped_source.textures[coverage_slot].clear();
    if (clipped_source.usertextures.size() > coverage_slot) {
        clipped_source.usertextures[coverage_slot] = {};
    }
    // Coverage is a draw-local Vulkan image, not a scene texture alias. Compile its sampler
    // through the clipping combos and bind it when the command executes. Other authored
    // inputs retain their usual material resolution and render-graph dependencies.
    WPShaderInfo clipped_info;
    clipped_info.baseConstSvs = source_info.baseConstSvs;
    WPShaderValueData clipped_values;
    if (!LoadMaterial(*context.vfs, clipped_source, context.scene.get(), &programs->clipped,
                      &clipped_values, context.user_properties, &clipped_info)) {
        LOG_ERROR("SceneImageMaskedMaterial: layer=%d name='%s' clipped shader load failed",
                  image.id, image.name.c_str());
        return false;
    }
    LoadConstvalue(programs->clipped, image.material, clipped_info);
    LoadUserShaderValue(programs->clipped, image.material, clipped_info, context.user_properties);

    wpscene::WPMaterial mask_source;
    if (!wpscene::LoadMaterialAsset(*context.vfs, "/assets/materials/util/clippingmaskimage4.json",
                             mask_source)) {
        LOG_ERROR("SceneImageMaskedMaterial: layer=%d name='%s' mask material load failed",
                  image.id, image.name.c_str());
        return false;
    }
    WPMdlParser::AddPuppetMatInfo(mask_source, puppet);
    mask_source.textures = {material.Texture(0), puppet.masks.front().material};
    WPShaderInfo mask_info;
    mask_info.baseConstSvs = context.global_base_uniforms;
    WPShaderValueData mask_values;
    if (!LoadMaterial(*context.vfs, mask_source, context.scene.get(), &programs->mask,
                      &mask_values, context.user_properties, &mask_info)) {
        LOG_ERROR("SceneImageMaskedMaterial: layer=%d name='%s' mask shader load failed",
                  image.id, image.name.c_str());
        return false;
    }
    MergeImageSourceProgramBindings(material, programs->clipped);
    LOG_INFO("SceneImageMaskedMaterial: layer=%d name='%s' mask='%s' clipped='%s' groups=%zu",
             image.id, image.name.c_str(), programs->mask.name.c_str(),
             programs->clipped.name.c_str(), puppet.masks.size());
    result = std::move(programs);
    return true;
}

bool LoadImageDirectPuppetSource(
    ParseContext& context, const wpscene::WPImageObject& image, const WPMdl& puppet,
    const WPShaderInfo& source_info, SceneMaterial& material,
    SceneImageEffectLayer::DirectPuppetSource& result) {
    // Direct skinning uses the original image material, including authored lighting and
    // reflection. The parser supplies only owners eligible for this branch; live visible-effect
    // state decides whether it executes before private publication has been selected for the
    // owner.
    WPShaderInfo skinned_info = source_info;
    WPMdlParser::AddPuppetShaderInfo(skinned_info, puppet);
    SceneMaterial skinned_material;
    WPShaderValueData skinned_values;
    if (!LoadMaterial(*context.vfs, image.material, context.scene.get(), &skinned_material,
                      &skinned_values, context.user_properties, &skinned_info)) {
        LOG_ERROR("SceneImageDirectPuppetMaterial: layer=%d name='%s' shader='%s' load failed",
                  image.id, image.name.c_str(), image.material.shader.c_str());
        return false;
    }
    result.ordinary_shader = material.customShader.shader;
    result.direct_shader = skinned_material.customShader.shader;
    MergeImageSourceProgramBindings(material, skinned_material);
    LOG_INFO("SceneImageDirectPuppetMaterial: layer=%d name='%s' shader='%s' chunk-info=0x%x",
             image.id, image.name.c_str(), image.material.shader.c_str(), puppet.chunk_info);
    return true;
}

bool LoadImagePrelightingSource(
    ParseContext& context, const wpscene::WPImageObject& image, const WPMdl* puppet,
    const WPShaderInfo& source_info, SceneMaterial& material,
    std::optional<SceneImageEffectLayer::PrelightingSource>& result) {
    const auto combo_enabled = [&](std::string_view name) {
        const auto it = source_info.combos.find(std::string(name));
        return it != source_info.combos.end() && it->second != "0";
    };
    const bool lighting = combo_enabled("LIGHTING");
    const bool reflection = combo_enabled("REFLECTION");
    if ((!lighting && !reflection) || material.textures.empty() ||
        material.Texture(0).empty()) return true;

    // Derive the source variant from the complete authored material, preserving its feature
    // combos and property inputs. This prepares an executable; visible-effect/private/sprite
    // state selects it at graph construction, so a runtime visibility change never reloads a
    // material over script edits.
    auto authored = image.material;
    authored.combos["LIGHTING"] = lighting ? 1 : 0;
    authored.combos["REFLECTION"] = reflection ? 1 : 0;
    authored.combos["PRELIGHTING"] = 1;
    const bool skinned = puppet != nullptr && puppet->HasImageSkinning();
    if (skinned) {
        WPMdlParser::AddPuppetMatInfo(authored, *puppet,
                                     WPMdlParser::PuppetShaderRole::PrelightingSource);
        authored.combos["PRELIGHTINGDUALVERTEX"] = 1;
    }
    WPShaderInfo prelighting_info;
    prelighting_info.baseConstSvs = source_info.baseConstSvs;
    SceneMaterial prelighting_material;
    WPShaderValueData prelighting_values;
    if (!LoadMaterial(*context.vfs, authored, context.scene.get(), &prelighting_material,
                       &prelighting_values, context.user_properties, &prelighting_info)) {
        LOG_ERROR("SceneImagePrelightingMaterial: layer=%d name='%s' shader='%s' load failed",
                  image.id, image.name.c_str(), authored.shader.c_str());
        return false;
    }

    const auto& scene = *context.scene;
    const auto& texture_name = material.Texture(0);
    std::array<int32_t, 2> allocation;
    std::array<float, 2> content;
    bool sprite = false;
    if (const auto it = scene.textures.find(texture_name); it != scene.textures.end()) {
        const auto& texture = it->second;
        allocation = {texture.width, texture.height};
        sprite = texture.isSprite;
        if (sprite) {
            const auto& frame = texture.spriteAnim.Frames().front();
            content = {frame.width, frame.height};
        } else {
            content = {static_cast<float>(texture.mapWidth),
                       static_cast<float>(texture.mapHeight)};
        }
    } else {
        const auto& texture = scene.renderTargets.at(texture_name);
        allocation = {texture.width, texture.height};
        content = {static_cast<float>(texture.ContentWidth()),
                   static_cast<float>(texture.ContentHeight())};
    }

    auto source_mesh = std::make_shared<SceneMesh>();
    if (skinned) {
        // The primary position and tangent basis are skinned for lighting; the unskinned
        // auxiliary position rasterizes into the source texture. Do not apply the display-card
        // calibration or the animated publication envelope here.
        WPMdlParser::GenPuppetMesh(*source_mesh, *puppet);
    } else {
        // Private source geometry uses the physical texture extent and full UVs. Logical content
        // determines its half-size I translation; target extent independently determines
        // projection.
        GenCardMesh(*source_mesh, {static_cast<uint16_t>(allocation[0]),
                                   static_cast<uint16_t>(allocation[1])});
    }
    result = SceneImageEffectLayer::PrelightingSource {
        .ordinary_shader = material.customShader.shader,
        .prelighting_shader = prelighting_material.customShader.shader,
        .mesh = std::move(source_mesh),
        .texture_card = !skinned,
        .sprite = sprite,
        .instanced = image.instanced,
    };

    MergeImageSourceProgramBindings(material, prelighting_material);
    LOG_INFO("SceneImagePrelightingMaterial: layer=%d name='%s' shader='%s' lighting=%s "
             "reflection=%s dual-position=%s allocation=[%d %d] content=[%.3f %.3f]",
             image.id, image.name.c_str(), authored.shader.c_str(), lighting ? "true" : "false",
             reflection ? "true" : "false", skinned ? "true" : "false",
             allocation[0], allocation[1], content[0], content[1]);
    return true;
}

ImageEffectCameraClipRange ResolveImageEffectCameraClipRange(bool has_animated_puppet_mesh) {
    if (! has_animated_puppet_mesh) return {};

    // Animated puppet meshes are still rendered by 2D image-effect cameras, but their bone
    // animation is not limited to the flat source-card z range. Keep ordinary non-puppet effects on
    // the tight range and widen only puppet-capable layer-surface paths that need authored z to
    // survive the final synthetic writer.
    return { -1024.0f, 1024.0f };
}

void LoadAlignment(SceneNode& node, std::string_view align, Vector2f size) {
    // Alignment changes where the centered quad is drawn relative to the authored origin. Store it
    // as a local mesh offset instead of mutating translation, because translation is the pivot that
    // Wallpaper Engine scripts read and rotate around.
    node.SetAlignmentOffset(ResolveImageAlignmentOffset(align, size));
}

std::shared_ptr<SceneNode> FindParentNode(ParseContext& context, int32_t parent_id) {
    auto it = context.object_nodes.find(parent_id);
    return it == context.object_nodes.end() ? nullptr : it->second;
}

// Render-order proxy routing is derived from authored parent bindings at query time
// (Scene::IsRenderOrderProxyNode / RenderOrderProxyChildrenOf), so no separate parse-time proxy
// node table is required.

struct AttachmentBinding {
    uint32_t        bone_index { 0xFFFFFFFFu };
    Eigen::Affine3f transform { Eigen::Affine3f::Identity() };
};

std::optional<AttachmentBinding> ResolveAttachmentBinding(const ParseContext& context,
                                                          int32_t             parent_id,
                                                          std::string_view    attachment) {
    auto pit = context.object_puppets.find(parent_id);
    if (pit == context.object_puppets.end() || pit->second == nullptr) return std::nullopt;

    const auto& puppet = *pit->second;
    if (const auto* named_attachment = puppet.FindAttachment(attachment)) {
        return AttachmentBinding {
            .bone_index = named_attachment->bone_index,
            .transform  = named_attachment->bind_transform,
        };
    }

    auto bone_index = puppet.FindBoneIndex(attachment);
    if (bone_index == 0xFFFFFFFFu) return std::nullopt;
    return AttachmentBinding {
        .bone_index = bone_index,
        .transform  = Eigen::Affine3f::Identity(),
    };
}

// Shared with WPSceneParserModel.cpp (declared in WPSceneParserShared.hpp).
} // namespace

bool ConfigureBoneAttachment(ParseContext& context, int32_t parent_id, std::string_view attachment,
                             std::string_view object_kind,
                             std::string_view object_name, WPShaderValueData& node_data) {
    if (parent_id == 0 || attachment.empty()) return false;

    auto parent_node = FindParentNode(context, parent_id);
    if (! parent_node) {
        LOG_ERROR("parent id %d for %s '%s' not found while resolving attachment '%s'",
                  (int)parent_id,
                  std::string(object_kind).c_str(),
                  std::string(object_name).c_str(),
                  std::string(attachment).c_str());
        return false;
    }

    auto attachment_binding = ResolveAttachmentBinding(context, parent_id, attachment);
    if (! attachment_binding.has_value()) {
        LOG_ERROR("attachment '%s' not found for %s '%s'",
                  std::string(attachment).c_str(),
                  std::string(object_kind).c_str(),
                  std::string(object_name).c_str());
        return false;
    }

    node_data.AttachToBone(parent_node.get(),
                           attachment_binding->bone_index,
                           attachment_binding->transform);
    return true;
}

void AttachNodeToScene(ParseContext& context, const std::shared_ptr<SceneNode>& node,
                       int32_t parent_id, const std::string& object_name) {
    if (parent_id == 0) {
        context.scene->sceneGraph->AppendChild(node);
        return;
    }

    auto parent = FindParentNode(context, parent_id);
    if (! parent) {
        LOG_ERROR("parent id %d for object '%s' not found, attaching to scene root",
                  (int)parent_id,
                  object_name.c_str());
        context.scene->sceneGraph->AppendChild(node);
        return;
    }

    parent->AppendChild(node);

}

void ConfigureInheritedParentBinding(ParseContext& context, int32_t parent_id,
                                     WPShaderValueData& node_data) {
    if (auto parent = FindParentNode(context, parent_id)) {
        node_data.InheritParentTransform(parent.get());
    }
}

namespace
{

struct EffectWriterTransformContract {
    std::array<float, 2>       parallax_depth { 0.0f, 0.0f };
    SceneImageEffectLayer*     projection_layer { nullptr };
    bool suppress_own_model_parallax { false };
};

void ApplyEffectWriterTransformContract(ParseContext& context,
                                        const EffectWriterTransformContract& contract,
                                        WPShaderValueData& data) {
    data.SetParallaxContract(contract.parallax_depth);

    if (contract.projection_layer != nullptr) {
        data.SetEffectLayerProjection(contract.projection_layer);
    }


    if (contract.suppress_own_model_parallax) {
        data.SuppressOwnModelParallax();
    }
}

WPShaderValueData BuildEffectWriterTransformData(ParseContext& context,
                                                 const EffectWriterTransformContract& contract) {
    WPShaderValueData data;
    ApplyEffectWriterTransformContract(context, contract, data);
    return data;
}

EffectWriterTransformContract BuildImageEffectFinalCompositeContract(
    const wpscene::WPImageObject& image) {
    EffectWriterTransformContract contract;
    contract.parallax_depth = ImageObjectParallaxDepth(image);
    return contract;
}

EffectWriterTransformContract BuildTextEffectFinalCompositeContract(
    const wpscene::WPTextObject& text) {
    EffectWriterTransformContract contract;
    contract.parallax_depth = TextObjectParallaxDepth(text);
    return contract;
}

EffectWriterTransformContract BuildImageEffectMaterialContract(
    const wpscene::WPImageObject& image, SceneImageEffectLayer& effect_layer) {
    // The authored last material and a layer blend stage publish the same object. Both must
    // use the same parent/attachment parallax contract on the raw object transform. Intermediate
    // effect draws select local projection separately and do not apply scene parallax.
    auto contract = BuildImageEffectFinalCompositeContract(image);
    contract.projection_layer        = &effect_layer;
    return contract;
}

EffectWriterTransformContract BuildTextEffectMaterialContract(
    const wpscene::WPTextObject& text, SceneImageEffectLayer& effect_layer) {
    // Text re-layout synchronizes an unmodified object transform. The material that publishes
    // the shaped card therefore owns the same single parallax application as direct text or
    // the layer blend stage, including the authored parent anchor.
    auto contract = BuildTextEffectFinalCompositeContract(text);
    contract.projection_layer        = &effect_layer;
    return contract;
}

// Shared with WPSceneParserModel.cpp (declared in WPSceneParserShared.hpp).
} // namespace

void RegisterLayerSceneState(ParseContext& context, int32_t layer_id, int32_t parent_id,
                             std::string_view attachment, bool visible) {
    if (context.scene == nullptr || layer_id == 0) return;
    context.scene->SetLayerParentBinding(layer_id, parent_id, std::string(attachment));
    context.scene->SetLayerLocalVisibility(layer_id, visible);
}


namespace
{

struct ResolvedUserShaderValueBinding {
    std::string        user_property_name;
    std::string        material_value_name;
    std::string        gl_uniform_name;
    const ShaderValue* property { nullptr };
};

const std::string* ResolveMaterialValueUniformName(const WPShaderInfo& info,
                                                  const std::string& material_value_name) {
    // Material names are an authored namespace, distinct from shader uniform symbols. Only an
    // active metadata entry selects a target; similar labels must not acquire that entry's
    // defaults or live bindings by changing case, punctuation, prefixes or parentheses.
    const auto alias = info.activeMaterialAliases.find(material_value_name);
    if (alias != info.activeMaterialAliases.end()) return &alias->second;
    if (wallpaper::diagnostics::Options().trace_material_types) {
        LOG_INFO("SceneMaterialNameLookup: material-value='%s' result=%s",
                 material_value_name.c_str(), info.alias.contains(material_value_name)
                     ? "inactive-material-name" : "unknown-material-name");
    }
    return nullptr;
}

const std::string* FindMaterialUserPropertyName(const wpscene::WPMaterial& material,
                                               std::string_view material_value_name) {
    // Shorthand entries replace one material value in byte-sorted project-property order.
    // Select the final key explicitly: the parsed unordered map must not choose a different
    // winner for cold values and live registration. Selection is independent of whether that
    // user property's current value is available; overwritten entries stay overwritten.
    const std::string* selected { nullptr };
    for (const auto& [property, target] : material.usershadervalues) {
        if (target == material_value_name && (selected == nullptr || *selected < property)) {
            selected = &property;
        }
    }
    return selected;
}

std::optional<WPDynamicValue::Type>
DeclaredMaterialValueType(const WPShaderInfo& info, const std::string& uniform_name) {
    switch (info.MaterialValueComponents(uniform_name)) {
    case 1: return WPDynamicValue::Type::Float;
    case 2: return WPDynamicValue::Type::Float2;
    case 3: return WPDynamicValue::Type::Float3;
    case 4: return WPDynamicValue::Type::Float4;
    default: return std::nullopt;
    }
}

template<size_t N>
std::optional<ShaderValue> ReadMaterialVectorValue(const nlohmann::json& json) {
    std::array<float, N> value {};
    if (! GET_JSON_VALUE(json, value)) return std::nullopt;
    return ShaderValue(value);
}

std::optional<ShaderValue> ReadMaterialConstantValue(const nlohmann::json& json,
                                                    WPDynamicValue::Type type) {
    switch (type) {
    case WPDynamicValue::Type::Float2: return ReadMaterialVectorValue<2>(json);
    case WPDynamicValue::Type::Float3: return ReadMaterialVectorValue<3>(json);
    case WPDynamicValue::Type::Float4: return ReadMaterialVectorValue<4>(json);
    case WPDynamicValue::Type::Float: {
        std::vector<float> value;
        if (! GET_JSON_VALUE(json, value) || value.empty()) return std::nullopt;
        return ShaderValue(value.front());
    }
    default: return std::nullopt;
    }
}

void ApplyResolvedConstvalue(SceneMaterial& material, const WPShaderInfo& info,
                             const std::string& material_value_name,
                             const nlohmann::json& authored_value,
                             const std::string& uniform_name) {
    const auto type = DeclaredMaterialValueType(info, uniform_name);
    if (! type.has_value()) return;
    const auto value = ReadMaterialConstantValue(authored_value, *type);
    if (! value.has_value()) return;
    material.customShader.constValues[uniform_name] =
        ClampParserOpacityUniformValue(uniform_name, *value);
    if (wallpaper::diagnostics::Options().trace_material_types) {
        LOG_INFO("SceneMaterialConstantType: shader='%s' material-value='%s' uniform='%s' "
                 "declared-type=%s components=%zu authored=%s",
                 material.name.c_str(), material_value_name.c_str(),
                 uniform_name.c_str(), DynamicValueTypeName(*type), value->size(),
                 authored_value.dump().c_str());
    }
}

// Shared with WPSceneParserModel.cpp (declared in WPSceneParserShared.hpp).
} // namespace

void LoadConstvalue(SceneMaterial& material, const wpscene::WPMaterial& wpmat,
                    const WPShaderInfo& info) {
    for (const auto& [name, value] : wpmat.constantshadervalues) {
        const auto* uniform_name = ResolveMaterialValueUniformName(info, name);
        if (uniform_name != nullptr) {
            ApplyResolvedConstvalue(material, info, name, value, *uniform_name);
        }
    }
}

namespace
{

std::vector<ResolvedUserShaderValueBinding>
ResolveUserShaderValueBindings(const wpscene::WPMaterial& wpmat, const WPShaderInfo& info,
                               const UserPropertyMap* user_properties, bool log_missing) {
    std::vector<ResolvedUserShaderValueBinding> bindings;
    if (user_properties == nullptr) return bindings;

    bindings.reserve(wpmat.usershadervalues.size());
    // Each active material name consumes at most one shorthand {user: material} entry.
    // Walking selected descriptors also keeps inactive/unknown names and uniform-symbol
    // spellings out of cold writes and the persistent registry without inventing a target.
    for (const auto& [material_value_name, gl_uniform_name] : info.activeMaterialAliases) {
        const auto* user_property_name = FindMaterialUserPropertyName(wpmat, material_value_name);
        if (user_property_name == nullptr) continue;
        const auto* property = LookupUserPropertyShaderValue(user_properties, *user_property_name);
        if (property == nullptr) {
            if (log_missing) {
                LOG_INFO("UserShaderValue: property '%s' not provided for material value '%s'",
                         user_property_name->c_str(), material_value_name.c_str());
            }
            continue;
        }

        bindings.push_back(ResolvedUserShaderValueBinding {
            .user_property_name  = *user_property_name,
            .material_value_name = material_value_name,
            .gl_uniform_name     = gl_uniform_name,
            .property            = property,
        });
    }

    return bindings;
}

bool SceneMaterialHasUniform(const SceneMaterial& material, std::string_view uniform_name) {
    const std::string uniform_key(uniform_name);
    if (material.customShader.constValues.count(uniform_key) != 0) return true;
    return material.customShader.shader != nullptr &&
           material.customShader.shader->default_uniforms.count(uniform_key) != 0;
}

// Shared with WPSceneParserModel.cpp (declared in WPSceneParserShared.hpp).
} // namespace

void RegisterUserShaderValueBindings(ParseContext& context, const wpscene::WPMaterial& wpmat,
                                     const WPShaderInfo& info, SceneNode* node, int32_t object_id,
                                     std::string_view object_name) {
    if (context.scene == nullptr || node == nullptr || node->Mesh() == nullptr ||
        node->Mesh()->Material() == nullptr) {
        return;
    }

    for (const auto& binding :
         ResolveUserShaderValueBindings(wpmat, info, context.user_properties, false)) {
        const auto value_type = DeclaredMaterialValueType(info, binding.gl_uniform_name);
        if (! value_type.has_value()) continue;
        const auto base_value =
            WPDynamicValue::FromUserPropertyValue(UserPropertyValue(*binding.property), *value_type);
        if (! base_value.has_value()) continue;

        WPUserSetting setting;
        setting.value    = *base_value;
        setting.property = UserPropertyBinding {
            .name      = binding.user_property_name,
            .condition = {},
        };

        // `usershadervalues` bindings are not layer properties: they write directly into the
        // material uniform map. Registering them after the material has been attached makes 2D
        // layers and 3D model chunks share the same live-update contract: the dispatcher resolves
        // the material resource directly and writes the same GLSL uniform that the cold parse
        // resolved from shader metadata.
        context.scene->bindingRegistrations.push_back(WPSceneScriptRegistration {
            .object_id     = object_id,
            .object_name   = std::string(object_name),
            .property_name = binding.gl_uniform_name,
            .material      = node->Mesh()->Material(),
            .target_kind   = WPSceneScriptTargetKind::MaterialUniform,
            .target_index  = 0,
            .value_type    = *value_type,
            .base_value    = *base_value,
            .setting       = std::move(setting),
        });

        LOG_INFO("UserShaderValueRegister: layer=%d name='%.*s' user-property='%s' "
                 "material-value='%s' uniform='%s' components=%zu value-type=%s",
                 object_id,
                 static_cast<int>(object_name.size()),
                 object_name.data(),
                 binding.user_property_name.c_str(),
                 binding.material_value_name.c_str(),
                 binding.gl_uniform_name.c_str(),
                 binding.property->size(),
                 DynamicValueTypeName(*value_type));
    }
}

// Shared with WPSceneParserModel.cpp (declared in WPSceneParserShared.hpp): model chunk
// materials carry the same authored constant bindings as effect pass materials, so their
// script/user/animation constants register through this one dispatcher.
void RegisterConstantShaderValueBindings(ParseContext& context, const wpscene::WPMaterial& wpmat,
                                         const WPShaderInfo& info, SceneNode* node,
                                         int32_t object_id, std::string_view object_name,
                                         int32_t effect_id, int32_t effect_index,
                                         usize material_index) {
    if (context.scene == nullptr || node == nullptr || node->Mesh() == nullptr ||
        node->Mesh()->Material() == nullptr) {
        return;
    }

    for (const auto& [material_value_name, authored_value] : wpmat.constantshadervalues) {
        if (! authored_value.is_object()) continue;
        const auto* uniform_name = ResolveMaterialValueUniformName(info, material_value_name);
        if (uniform_name == nullptr) continue;

        // A shorthand user mapping replaces the outer authored value object. Its base value
        // still supplies the cold constant, but its former script, animation and user binding
        // no longer own this descriptor. Register only the selected shorthand writer instead
        // of retaining competing callbacks that can overwrite later user-property updates.
        if (FindMaterialUserPropertyName(wpmat, material_value_name) != nullptr) {
            if (wallpaper::diagnostics::Options().trace_material_types) {
                LOG_INFO("SceneMaterialBindingReplace: layer=%d material-value='%s' "
                         "replacement=usershadervalues",
                         object_id, material_value_name.c_str());
            }
            continue;
        }
        const auto& gl_uniform_name = *uniform_name;
        const auto  value_type      = DeclaredMaterialValueType(info, gl_uniform_name);
        if (! value_type.has_value()) continue;

        // Preserve the raw constant through pass merging and shader loading. Only the shader
        // descriptor can choose the property's width: a scalar JSON base for a vec3 broadcasts
        // to three components and still registers c0/c1/c2, rather than losing two channels.
        // Script/user binding and animation registration then share this exact typed base.
        WPUserSetting setting;
        if (! ParseUserSetting(authored_value, setting, *value_type)) continue;
        WPPropertyAnimationDefinition animation_definition;
        const bool has_animation =
            ParsePropertyAnimationDefinition(authored_value, *value_type, animation_definition);
        if (! setting.hasUserBinding() && ! setting.hasScript() && ! has_animation) continue;
        if (! SceneMaterialHasUniform(*node->Mesh()->Material(), gl_uniform_name)) {
            LOG_INFO("ConstantShaderValueRegister: layer=%d effect-id=%d effect-index=%d "
                     "material-index=%zu material-value='%s' unresolved uniform='%s' "
                     "reason=uniform-not-materialized",
                     object_id,
                     effect_id,
                     effect_index,
                     material_index,
                     material_value_name.c_str(),
                     gl_uniform_name.c_str());
            continue;
        }

        // Effect pass constants are parsed into SceneMaterial::constValues for cold start, but
        // dynamic constants also need a live target on the concrete material. User bindings and
        // scripts both reuse the MaterialUniform dispatcher so album-art color scripts can update
        // Gradient Color uniforms without rebuilding the post-process chain.
        WPSceneScriptRegistration registration {
            .object_id     = object_id,
            .object_name   = std::string(object_name),
            .property_name = gl_uniform_name,
            .material      = node->Mesh()->Material(),
            .target_kind   = WPSceneScriptTargetKind::MaterialUniform,
            .target_index  = static_cast<uint32_t>(material_index),
            .target_id     = effect_id,
            .value_type    = setting.value.type(),
            .base_value    = setting.value,
            .setting       = setting,
        };

        std::string registration_kind;
        if (has_animation) {
            // Material-uniform animations are registered against the same target descriptor as
            // their sibling script/user binding. This keeps thisObject.getAnimation() resolvable
            // for effect scripts that replay cover-transition timelines during media changes.
            auto animation_registration      = registration;
            animation_registration.animation =
                std::make_shared<WPPropertyAnimationDefinition>(std::move(animation_definition));
            context.scene->propertyAnimationRegistrations.push_back(
                std::move(animation_registration));
            registration_kind = "animation";
        }
        if (setting.hasScript()) {
            context.scene->scriptRegistrations.push_back(registration);
            registration_kind += registration_kind.empty() ? "script" : "+script";
        } else if (setting.hasUserBinding()) {
            context.scene->bindingRegistrations.push_back(registration);
            registration_kind += registration_kind.empty() ? "user" : "+user";
        }

        LOG_INFO("ConstantShaderValueRegister: layer=%d name='%.*s' effect-id=%d "
                 "effect-index=%d material-index=%zu kind=%s user-property='%s' "
                 "material-value='%s' uniform='%s' value-type=%s",
                 object_id,
                 static_cast<int>(object_name.size()),
                 object_name.data(),
                 effect_id,
                 effect_index,
                 material_index,
                 registration_kind.c_str(),
                 setting.property.has_value() ? setting.property->name.c_str() : "",
                 material_value_name.c_str(),
                 gl_uniform_name.c_str(),
                 DynamicValueTypeName(setting.value.type()));
    }
}

void LoadUserShaderValue(SceneMaterial& material, const wpscene::WPMaterial& wpmat,
                         const WPShaderInfo& info, const UserPropertyMap* user_properties) {
    for (const auto& binding : ResolveUserShaderValueBindings(wpmat, info, user_properties, true)) {
        LOG_INFO("UserShaderValue: property '%s' -> material value '%s' -> uniform '%s' (%zu)",
                 binding.user_property_name.c_str(),
                 binding.material_value_name.c_str(),
                 binding.gl_uniform_name.c_str(),
                 binding.property->size());
        const auto value_type = DeclaredMaterialValueType(info, binding.gl_uniform_name);
        if (! value_type.has_value()) continue;

        // The shorthand user-property map targets the same shader descriptor as a constant's
        // object-form user binding. A one-component slider must broadcast to that descriptor's
        // width both now and on later updates; its current numeric length does not define a type.
        const auto value =
            WPDynamicValue::FromUserPropertyValue(UserPropertyValue(*binding.property), *value_type);
        if (! value.has_value()) continue;
        const auto shader_value = value->toShaderValue();
        if (! shader_value.has_value()) continue;
        material.customShader.constValues[binding.gl_uniform_name] =
            ClampParserOpacityUniformValue(binding.gl_uniform_name, *shader_value);
    }
}

namespace
{

// parse

bool ParseModelCameraPathKeyframe(const nlohmann::json& json, Scene::CameraPathKeyframe& keyframe) {
    if (! json.is_object()) return false;
    GET_JSON_NAME_VALUE_NOWARN(json, "timestamp", keyframe.timestamp);
    GET_JSON_NAME_VALUE_NOWARN(json, "eye", keyframe.eye);
    GET_JSON_NAME_VALUE_NOWARN(json, "center", keyframe.center);
    GET_JSON_NAME_VALUE_NOWARN(json, "up", keyframe.up);
    GET_JSON_NAME_VALUE_NOWARN(json, "zoom", keyframe.zoom);
    return true;
}

void LoadModelCameraPaths(ParseContext& context, const wpscene::WPSceneCamera& authored_camera) {
    auto& scene = *context.scene;
    scene.modelCameraPathSegments.clear();
    scene.modelCameraPathEnabled       = false;
    scene.activeModelCameraPathSegment = -1;
    scene.modelCameraPathTime          = 0.0;
    scene.cameraPathPose               = scene.authoredCameraPose;
    scene.cameraPathZoom               = 1.0f;

    if (authored_camera.paths.empty()) return;

    for (const auto& relative_path : authored_camera.paths) {
        const std::string asset_path = "/assets/" + relative_path;
        nlohmann::json    camera_path_json;
        if (! context.vfs->Require(asset_path) ||
            ! PARSE_JSON(fs::GetFileContent(*context.vfs, asset_path), camera_path_json)) {
            LOG_ERROR("Scene3DModelCameraPath: failed to read path='%s'", relative_path.c_str());
            continue;
        }
        if (! camera_path_json.is_object() || ! camera_path_json.contains("paths") ||
            ! camera_path_json.at("paths").is_array()) {
            LOG_ERROR("Scene3DModelCameraPath: path file has no paths array path='%s'",
                      relative_path.c_str());
            continue;
        }

        for (const auto& segment_json : camera_path_json.at("paths")) {
            if (! segment_json.is_object()) continue;

            Scene::CameraPathSegment segment;
            GET_JSON_NAME_VALUE_NOWARN(segment_json, "name", segment.name);
            GET_JSON_NAME_VALUE_NOWARN(segment_json, "duration", segment.duration);
            if (segment_json.contains("transforms") && segment_json.at("transforms").is_array()) {
                for (const auto& keyframe_json : segment_json.at("transforms")) {
                    Scene::CameraPathKeyframe keyframe;
                    if (ParseModelCameraPathKeyframe(keyframe_json, keyframe)) {
                        segment.keyframes.push_back(keyframe);
                    }
                }
            }

            if (segment.duration <= 0.0 && ! segment.keyframes.empty()) {
                segment.duration = segment.keyframes.back().timestamp;
            }
            if (segment.duration <= 0.0 || segment.keyframes.empty()) {
                LOG_ERROR("Scene3DModelCameraPath: ignore empty segment path='%s' duration=%.3f "
                          "keyframes=%zu",
                          relative_path.c_str(),
                          segment.duration,
                          segment.keyframes.size());
                continue;
            }

            LOG_INFO("Scene3DModelCameraPath: segment parsed path='%s' index=%zu duration=%.3f "
                     "keyframes=%zu",
                     relative_path.c_str(),
                     scene.modelCameraPathSegments.size(),
                     segment.duration,
                     segment.keyframes.size());
            scene.modelCameraPathSegments.push_back(std::move(segment));
        }
    }

    scene.modelCameraPathEnabled = ! scene.modelCameraPathSegments.empty();
    if (scene.modelCameraPathEnabled) {
        const auto& first     = scene.modelCameraPathSegments.front().keyframes.front();
        // Initial graph/uniform preparation can precede the first playback tick. Seed the
        // shared pose and zoom together, while leaving the independent cursor at zero.
        scene.cameraPathPose = { .eye = first.eye, .center = first.center, .up = first.up };
        scene.cameraPathZoom = first.zoom;
        auto        camera_it = scene.cameras.find(kSceneModelPerspectiveCameraName);
        if (camera_it != scene.cameras.end() && camera_it->second) {
            // Seed the world-unit perspective view as well as the retained sample. The canvas
            // frame selects its own view below; its auxiliary particle projection has a separate
            // screen-centered camera and does not own path playback.
            camera_it->second->SetExplicitView(
                Vector3d(first.eye[0], first.eye[1], first.eye[2]),
                Vector3d(first.center[0], first.center[1], first.center[2]),
                Vector3d(first.up[0], first.up[1], first.up[2]));
        }
        LOG_INFO("Scene3DModelCameraPath: enabled segments=%zu first-eye=[%.3f, %.3f, %.3f] "
                 "first-center=[%.3f, %.3f, %.3f]",
                 scene.modelCameraPathSegments.size(),
                 first.eye[0],
                 first.eye[1],
                 first.eye[2],
                 first.center[0],
                 first.center[1],
                 first.center[2]);
    }
}

void ParseCamera(ParseContext& context, const wpscene::WPScene& scene_config) {
    auto&       scene   = *context.scene;
    const auto& general = scene_config.general;
    // effect camera
    scene.cameras["effect"]    = std::make_shared<SceneCamera>(2, 2, -1.0f, 1.0f);
    context.effect_camera_node = std::make_shared<SceneNode>(); // at 0,0,0
    scene.cameras.at("effect")->AttatchNode(context.effect_camera_node);
    scene.sceneGraph->AppendChild(context.effect_camera_node);

    // Construct the canvas camera from its authored extent. Scene zoom is floating-point
    // projection state and is applied by camera selection below; narrowing it into an integer
    // divisor here loses fractional values and prevents sub-unit zoom from loading any scene.
    // The canvas has a fixed, symmetric depth range. Project near/far
    // settings belong to the perspective camera.
    scene.cameras["global"] = std::make_shared<SceneCamera>(context.ortho_w,
                                                            context.ortho_h,
                                                            -2000.0f,
                                                            2000.0f);
    scene.activeCamera      = scene.cameras.at("global").get();
    Vector3f cori { (float)context.ortho_w / 2.0f, (float)context.ortho_h / 2.0f, 0 },
        cscale { 1.0f, 1.0f, 1.0f }, cangle(Vector3f::Zero());

    context.global_camera_node = std::make_shared<SceneNode>(cori, cscale, cangle);
    scene.activeCamera->AttatchNode(context.global_camera_node);
    scene.sceneGraph->AppendChild(context.global_camera_node);
    scene.defaultGlobalCameraNode = context.global_camera_node;
    scene.defaultGlobalCameraZoom = std::max(0.0001f, general.zoom);

    scene.cameras["global_perspective"] =
        std::make_shared<SceneCamera>((float)context.ortho_w / (float)context.ortho_h,
                                      general.nearz,
                                      general.farz,
                                      algorism::ResolvePerspectiveFov(
                                          scene.generalProjection.perspectiveOverrideFov,
                                          context.ortho_h));

    Vector3f cperori                       = cori;
    cperori[2]                             = 1000.0f;
    context.global_perspective_camera_node = std::make_shared<SceneNode>(cperori, cscale, cangle);
    scene.cameras["global_perspective"]->AttatchNode(context.global_perspective_camera_node);
    scene.sceneGraph->AppendChild(context.global_perspective_camera_node);

    scene.authoredCameraPose = {
        .eye = scene_config.camera.eye,
        .center = scene_config.camera.center,
        .up = scene_config.camera.up,
    };
    const auto& pose = scene.authoredCameraPose;
    const Vector3d eye(pose.eye[0], pose.eye[1], pose.eye[2]);
    const Vector3d center(pose.center[0], pose.center[1], pose.center[2]);
    const Vector3d up(pose.up[0], pose.up[1], pose.up[2]);
    scene.cameras[std::string(kSceneModelPerspectiveCameraName)] = std::make_shared<SceneCamera>(
        (float)context.ortho_w / (float)context.ortho_h, general.nearz, general.farz, general.fov);
    auto model_camera_node = std::make_shared<SceneNode>();
    // Keep the world-unit perspective view separate from the canvas-centered auxiliary particle
    // projection. Scene mode selects the frame camera; orthographic paths publish their retained
    // pose independently to the canvas view without changing that auxiliary camera's origin.
    scene.cameras[std::string(kSceneModelPerspectiveCameraName)]->AttatchNode(model_camera_node);
    scene.cameras[std::string(kSceneModelPerspectiveCameraName)]->SetExplicitView(eye, center, up);
    scene.modelPerspectiveCameraName = std::string(kSceneModelPerspectiveCameraName);
    scene.sceneGraph->AppendChild(model_camera_node);
    LoadModelCameraPaths(context, scene_config.camera);

    if (! general.isOrtho) {
        // A scene without an orthogonal projection renders every layer kind through the one
        // authored perspective view: image quads, text, and models share the same eye and
        // projection instead of splitting between a canvas-sized orthographic camera and a
        // model-only camera. A camera layer, when present, re-targets this view per frame.
        scene.activeCamera = scene.cameras.at(std::string(kSceneModelPerspectiveCameraName)).get();
        LOG_INFO("ScenePerspectiveView: 3d scene routes all layers through camera='%s' "
                 "fov=%.3f near=%.5f far=%.1f eye=[%.5f, %.5f, %.5f] center=[%.5f, %.5f, %.5f]",
                 scene.modelPerspectiveCameraName.c_str(),
                 general.fov,
                 general.nearz,
                 general.farz,
                 eye.x(),
                 eye.y(),
                 eye.z(),
                 center.x(),
                 center.y(),
                 center.z());
    } else {
        // Resolve the retained scene factor and any seeded path through the same projection
        // path used by later camera updates. Do this before object materialization can prepare
        // frame uniforms, including scenes without a path. Camera-layer registration later
        // performs the same selection and may take ownership.
        scene.UpdateActiveCameraLayer();
    }

    if (wallpaper::diagnostics::Options().trace_scene_projection) {
        const auto& camera = *scene.activeCamera;
        const auto projection = camera.GetProjectionMatrix();
        LOG_INFO("SceneCameraInitialization: orthographic=%s general-zoom=%.9f "
                 "path-zoom=%.9f width=%.9f height=%.9f p00=%.9f p11=%.9f",
                 scene.cameraOrthographic ? "true" : "false",
                 scene.defaultGlobalCameraZoom,
                 scene.cameraPathZoom,
                 camera.Width(),
                 camera.Height(),
                 projection(0, 0),
                 projection(1, 1));
    }
}

void InitContext(ParseContext& context, fs::VFS& vfs, wpscene::WPScene& sc,
                 std::string_view scene_id) {
    context.scene     = std::make_shared<Scene>();
    context.vfs       = &vfs;
    auto& scene       = *context.scene;
    scene.imageParser = std::make_unique<WPSyntheticImageParser>(
        std::make_unique<WPTexImageParser>(&vfs, std::string(scene_id)));
    scene.paritileSys->gener = std::make_unique<WPParticleRawGener>();
    scene.shaderValueUpdater = std::make_unique<WPShaderValueUpdater>(&scene);
    GenCardMesh(scene.default_effect_mesh, { 2, 2 });
    context.shader_updater = static_cast<WPShaderValueUpdater*>(scene.shaderValueUpdater.get());

    scene.authoredVersion              = sc.version;
    LOG_INFO("SceneEffectPublicationMaterial: scene-version=%u path='%s'",
             scene.authoredVersion,
             EffectPublicationMaterialPath(scene.authoredVersion));
    scene.clearEnabled                 = sc.general.clearenabled;
    scene.clearColor                   = sc.general.clearcolor;
    scene.ambientColor                 = sc.general.ambientcolor;
    scene.skylightColor                = sc.general.skylightcolor;
    scene.bloom.enabled                = sc.general.bloom;
    scene.bloom.strength               = sc.general.bloomstrength;
    scene.bloom.threshold              = sc.general.bloomthreshold;
    scene.bloom.tint                   = sc.general.bloomtint;
    scene.bloom.hdr                    = sc.general.hdr;
    scene.bloom.hdrStrength            = sc.general.bloomhdrstrength;
    scene.bloom.hdrThreshold           = sc.general.bloomhdrthreshold;
    scene.bloom.hdrScatter             = sc.general.bloomhdrscatter;
    scene.bloom.hdrFeather             = sc.general.bloomhdrfeather;
    scene.bloom.hdrIterations          = sc.general.bloomhdriterations;
    scene.cameraParallax               = sc.general.cameraparallax;
    scene.cameraParallaxAmount         = sc.general.cameraparallaxamount;
    scene.cameraParallaxDelay          = sc.general.cameraparallaxdelay;
    scene.cameraParallaxMouseInfluence = sc.general.cameraparallaxmouseinfluence;
    scene.cameraOrthographic           = sc.general.isOrtho;
    scene.generalProjection = {
        .fov = sc.general.fov,
        .perspectiveOverrideFov = sc.general.perspectiveoverridefov,
        .nearClip = sc.general.nearz,
        .farClip = sc.general.farz,
    };
    scene.cameraShake                  = sc.general.camerashake;
    scene.cameraShakeAmplitude         = sc.general.camerashakeamplitude;
    scene.cameraShakeRoughness         = sc.general.camerashakeroughness;
    scene.cameraShakeSpeed             = sc.general.camerashakespeed;
    scene.ortho[0]                     = sc.general.orthogonalprojection.width;
    scene.ortho[1]                     = sc.general.orthogonalprojection.height;
    context.ortho_w                    = scene.ortho[0];
    context.ortho_h                    = scene.ortho[1];

    PopulateGlobalBaseUniforms(context, scene);

    {
        WPCameraParallax cam_para;
        cam_para.enable         = sc.general.cameraparallax;
        cam_para.amount         = sc.general.cameraparallaxamount;
        cam_para.delay          = sc.general.cameraparallaxdelay;
        cam_para.mouseinfluence = sc.general.cameraparallaxmouseinfluence;
        context.shader_updater->SetCameraParallax(cam_para);
    }
    if (scene.cameraShake) {
        LOG_INFO("SceneCameraShake: enabled=true amplitude=%.3f roughness=%.3f speed=%.3f "
                 "ortho=%s height=%d",
                 scene.cameraShakeAmplitude,
                 scene.cameraShakeRoughness,
                 scene.cameraShakeSpeed,
                 scene.cameraOrthographic ? "true" : "false",
                 scene.ortho[1]);
    }
}

namespace
{
// Effect retention, FBO allocation, material loading and script registration are shared resource
// responsibilities. The optional source target belongs to the owner's draw contract: images
// supply a ping-pong source, while shape's source-slot -1 leaves authored material inputs intact.
void LoadLayerEffects(ParseContext& context, SceneImageEffectLayer& layer,
                      const std::vector<wpscene::WPImageEffect>& effects,
                      const std::array<float, 2>& target_resolution,
                      const ShaderValueMap& base_uniforms,
                      const EffectWriterTransformContract& transform_contract,
                      std::optional<std::string_view> source_target,
                      const WPPuppetLayer* puppet_pose = nullptr) {
    auto& scene = *context.scene;
    const auto layer_id = layer.Owner().Id();
    const auto& layer_name = layer.Owner().Name();
    const auto visibility_policy = layer.UsesShapeDraw()
        ? SceneImageEffect::VisibilityPolicy::OwnerOnly
        : SceneImageEffect::VisibilityPolicy::Instance;
    for (usize effect_index = 0; effect_index < effects.size(); ++effect_index) {
        const auto& authored_effect = effects[effect_index];
        auto effect = std::make_shared<SceneImageEffect>(visibility_policy);
        effect->SetIdentity(layer_id, authored_effect.id, static_cast<uint32_t>(effect_index),
                            authored_effect.name);
        effect->SetMaterialRecords(authored_effect.material_records);
        const auto feedback_fbos = authored_effect.FeedbackFboNames();
        std::unordered_map<std::string, std::string> fbo_map;
        for (const auto& authored_fbo : authored_effect.fbos) {
            const auto name = EffectFboRenderTargetName(authored_fbo, authored_effect.id);
            const auto reference = authored_fbo.ResolveReferenceExtent(target_resolution);
            const bool feedback = feedback_fbos.contains(authored_fbo.name);
            // The descriptor retains reference dimensions and the first creator's divisor.
            // Name-only acquisition leaves both untouched when another owner already registered
            // this target. Declared targets remain persistent through hidden or discard-only use.
            const auto target = SceneRenderTarget::FromReferenceExtent(reference, authored_fbo.scale);
            InternNamedRenderTarget(scene, name, target);
            if (authored_fbo.fit <= 4096 || feedback) {
                LOG_INFO("SceneEffectFboResolve: layer=%d effect-id=%d effect='%s' "
                         "fbo='%s' target='%s' size=%dx%d scale=%u fit=%u persistent-feedback=%s",
                         layer_id, authored_effect.id, authored_effect.name.c_str(),
                         authored_fbo.name.c_str(), name.c_str(), target.width, target.height,
                         static_cast<unsigned>(authored_fbo.scale),
                         static_cast<unsigned>(authored_fbo.fit), feedback ? "true" : "false");
            }
            layer.AddEffectRenderTarget(name, { authored_fbo.width, authored_fbo.height }, authored_fbo.fit);
            fbo_map[authored_fbo.name] = name;
        }

        LoadEffectCommands(authored_effect, *effect, fbo_map);
        if (source_target) fbo_map.try_emplace("previous", *source_target);

        bool materials_loaded = true;
        for (usize material_index = 0; material_index < authored_effect.materials.size();
             ++material_index) {
            auto material_source = authored_effect.materials[material_index];
            std::string output(source_target ? WE_EFFECT_PPONG_PREFIX_B : SpecTex_Default);
            std::vector<usize> fbo_texture_slots;
            bool output_is_fbo = false;
            if (material_index < authored_effect.passes.size()) {
                const auto& pass = authored_effect.passes[material_index];
                for (const auto& binding : pass.bind) {
                    const auto target = fbo_map.find(binding.name);
                    if (target == fbo_map.end()) {
                        // A negative binding index is ignored for source-slot -1; in particular,
                        // "previous" must not overwrite an authored texture with a shape target.
                        if (source_target) LOG_ERROR("fbo %s not found", binding.name.c_str());
                        continue;
                    }
                    const auto slot = static_cast<usize>(binding.index);
                    if (material_source.textures.size() <= slot) {
                        material_source.textures.resize(slot + 1);
                    }
                    material_source.textures[slot] = target->second;
                    if (effect->IsDeclaredFbo(target->second)) fbo_texture_slots.push_back(slot);
                }
                if (!pass.target.empty()) {
                    const auto target = fbo_map.find(pass.target);
                    if (target != fbo_map.end()) {
                        output = target->second;
                        output_is_fbo = effect->IsDeclaredFbo(output);
                    } else if (source_target) {
                        LOG_ERROR("fbo %s not found", pass.target.c_str());
                    }
                }
            }
            if (source_target) {
                if (material_source.textures.empty()) material_source.textures.resize(1);
                if (material_source.textures[0].empty()) {
                    material_source.textures[0] = *source_target;
                }
            }

            auto node = std::make_shared<SceneNode>();
            // Material nodes are private draw handles. Their id refers to the canonical owner,
            // but they do not enter the authored hierarchy or allocate another script identity.
            node->ID() = layer_id;
            node->SetName(layer_name + "::__hanabi_effect_pass_" +
                          std::to_string(effect_index) + "_" + std::to_string(material_index));
            WPShaderInfo shader_info;
            shader_info.baseConstSvs = base_uniforms;
            shader_info.baseConstSvs["g_EffectTextureProjectionMatrix"] =
                ShaderValue::fromMatrix(Eigen::Matrix4f::Identity());
            shader_info.baseConstSvs["g_EffectTextureProjectionMatrixInverse"] =
                ShaderValue::fromMatrix(Eigen::Matrix4f::Identity());
            SceneMaterial material;
            WPShaderValueData node_data;
            if (!LoadMaterial(*context.vfs, material_source, &scene, &material, &node_data,
                              context.user_properties, &shader_info)) {
                LOG_ERROR("SceneEffectLoad: layer=%d effect='%s' material-index=%zu load failed",
                          layer_id, authored_effect.name.c_str(), material_index);
                materials_loaded = false;
                break;
            }
            LoadConstvalue(material, material_source, shader_info);
            LoadUserShaderValue(material, material_source, shader_info, context.user_properties);
            ApplyEffectWriterTransformContract(context, transform_contract, node_data);
            if (puppet_pose != nullptr && material_source.use_puppet) {
                node_data.puppet_layer = *puppet_pose;
            }

            const auto authored_textures = material.textures;
            auto mesh = std::make_shared<SceneMesh>();
            mesh->AddMaterial(std::move(material));
            node->AddMesh(mesh);
            RegisterUserShaderValueBindings(
                context, material_source, shader_info, node.get(), layer_id, layer_name);
            RegisterConstantShaderValueBindings(
                context, material_source, shader_info, node.get(), layer_id, layer_name,
                authored_effect.id, static_cast<int32_t>(effect_index), material_index);
            context.shader_updater->SetNodeData(node.get(), node_data);
            const bool final_material = material_index + 1 == authored_effect.materials.size();
            effect->nodes.push_back({
                .authored_output = output,
                .output = output,
                .authored_textures = authored_textures,
                .fbo_texture_slots = std::move(fbo_texture_slots),
                .output_is_fbo = output_is_fbo,
                .sceneNode = node,
                .advances_composition = material_index < authored_effect.passes.size() &&
                    authored_effect.passes[material_index].compose,
                .is_final_material = final_material,
            });
            if (layer.UsesShapeDraw()) {
                LOG_INFO("SceneShapeMaterialRetained: layer=%d effect=%d effect-index=%zu "
                         "material=%zu final-material=%s input='%s' explicit-fbo=%s output='%s'",
                         layer_id, authored_effect.id, effect_index, material_index,
                         final_material ? "true" : "false",
                         authored_textures.empty() ? "" : authored_textures[0].c_str(),
                         output_is_fbo ? "true" : "false", output.c_str());
            }
        }
        if (!materials_loaded) {
            LOG_ERROR("effect '%s' failed to load", authored_effect.name.c_str());
            continue;
        }
        const bool visible = ResolveEffectVisibility(authored_effect, context.user_properties);
        effect->SetLocalVisible(visible);
        if (!authored_effect.visible_json.is_null()) {
            LOG_INFO("SceneEffectVisibilityResolve: layer=%d effect-id=%d effect-index=%zu "
                     "name='%s' authored=%s initial=%s runtime=%s",
                     layer_id, authored_effect.id, effect_index, authored_effect.name.c_str(),
                     authored_effect.visible ? "true" : "false", visible ? "true" : "false",
                     EffectVisibilityCanChangeAtRuntime(authored_effect) ? "true" : "false");
        }
        layer.AddEffect(effect);
        effect->QueueSetupClears(scene);
    }
}
} // namespace

void ParseImageObj(ParseContext& context, wpscene::WPImageObject& img_obj) {
    auto& wpimgobj = img_obj;

    auto& vfs = *context.vfs;

    // Runtime image properties exist before materialization, including empty compositions.
    // Composition resources read this owner record throughout parsing and after script updates,
    // so both paths retain one value for the copybackground property.
    context.scene->EnsureSceneObject(wpimgobj.id)
        .SetImageRuntimeState(Scene::ImageLayerRuntimeState {
            .size = wpimgobj.size,
            .alignment = wpimgobj.alignment,
            .copy_background = wpimgobj.copybackground,
            .alpha = ClampParserOpacityScalar(wpimgobj.alpha),
            .brightness = wpimgobj.brightness,
        });

    const int32_t count_eff = static_cast<int32_t>(wpimgobj.effects.size());
    const bool hasAuthoredEffect = count_eff > 0;
    const bool isCompose = wpimgobj.config.passthrough && !wpimgobj.fullscreen;
    const bool is_offscreen_dependency_source =
        context.scene != nullptr &&
        context.scene->IsLayerOffscreenDependencySource(wpimgobj.id);
    const bool has_shader_color_blend = UsesShaderColorBlendMode(wpimgobj.colorBlendMode);
    const bool has_path_deformation =
        context.scene->EnsureSceneObject(wpimgobj.id).Path().deformation != nullptr;
    // Wallpaper Engine `dependencies` expose a layer through `_rt_imageLayerComposite_<id>_a`
    // even when the source layer has no authored effects. Such layers still need a private source
    // render target because a consumer samples that source independently of the owner's
    // visibility. Treating dependency-only image layers as effect-backed sources lets the
    // existing effect camera/ping-pong path materialize the raw image or mask. Publication
    // separately follows the owner's current visibility, whether its enclosing destination is the
    // scene or a composition. A composition can gain its first child after parsing. Retain its
    // material, mesh and bridge descriptors even while empty, so that transition does not reparse
    // the owner or reset script-written properties. An empty non-private zero-step owner still
    // emits no graph passes. The scene target table only declares resources; GPU images are
    // queried by the emitted draw passes.
    bool hasEffect = hasAuthoredEffect || has_shader_color_blend || has_path_deformation ||
        is_offscreen_dependency_source || wpimgobj.config.passthrough;
    const bool uses_routed_parent = LayerUsesRoutedParent(wpimgobj.parent, wpimgobj.attachment);
    const ImageDestinationPolicy destination_policy {
        .fullscreen = wpimgobj.fullscreen,
        .card_sized = (wpimgobj.config.passthrough || wpimgobj.solidlayer) && !wpimgobj.instanced,
        .force_point_sampling = wpimgobj.nointerpolation,
        .clamp_uvs = wpimgobj.clampuvs,
    };
    const bool hasAuthoredPuppet = ! wpimgobj.puppet.empty();
    std::unique_ptr<WPMdl> puppet;
    if (hasAuthoredPuppet) {
        puppet = std::make_unique<WPMdl>();
        if (! WPMdlParser::Parse(wpimgobj.puppet, vfs, *puppet)) {
            LOG_ERROR("parse puppet failed: %s", wpimgobj.puppet.c_str());
            puppet = nullptr;
        } else if (puppet->kind == WPMdl::MeshKind::Puppet &&
                   (puppet->puppet == nullptr || puppet->puppet->bones.empty())) {
            LOG_ERROR("puppet has no bones: %s", wpimgobj.puppet.c_str());
            puppet = nullptr;
        }
    }
    if (puppet != nullptr) {
        // Puppet clipping masks are independent imported textures referenced by MDLV0023+
        // metadata rather than by the visible material JSON. Register them with the same scene
        // texture contract as authored material slots so structural dynamic preparation can stage
        // their bytes before the masked mesh becomes executable.
        for (const auto& mask : puppet->masks) {
            if (context.scene->textures.count(mask.material) != 0) continue;
            const auto& header = context.scene->imageParser->ParseHeader(mask.material);
            if (header.count <= 0) return;
            context.scene->RegisterTextureFromHeader(mask.material, header);
        }
    }
    const bool hasAnimatedPuppetMesh =
        puppet != nullptr && puppet->kind == WPMdl::MeshKind::Puppet && puppet->puppet != nullptr;
    const bool hasStaticImageMesh =
        puppet != nullptr && puppet->kind == WPMdl::MeshKind::StaticImage;

    // One object retains the authored transform, mesh, pose and script identity. The source
    // pass selects its local raster matrix without allocating or mutating another SceneNode.
    auto spImgNode = std::make_shared<SceneNode>(Vector3f(wpimgobj.origin.data()),
                                                Vector3f(wpimgobj.scale.data()),
                                                Vector3f(wpimgobj.angles.data()),
                                                wpimgobj.name);
    spImgNode->ID() = wpimgobj.id;

    SceneMaterial     material;
    WPShaderValueData svData;
    if (wpimgobj.config.billboard) {
        svData.sprite_space = wpimgobj.config.camera_relative
            ? WPShaderValueData::SpriteSpace::CameraRelative
            : WPShaderValueData::SpriteSpace::World;
        svData.sprite_probe_scale = wpimgobj.config.occlusion_test_scale;
    }
    TextureSample     source_sampler;
    std::string       primary_source_texture;
    MaterialLoadResult source_info;
    WPPuppetLayer     shared_puppet_pose;
    if (hasAnimatedPuppetMesh) {
        shared_puppet_pose = WPPuppetLayer(puppet->puppet);
        shared_puppet_pose.prepared(wpimgobj.puppet_layers);
    }

    ShaderValueMap baseConstSvs = context.global_base_uniforms;
    const float    initial_alpha = ClampParserOpacityScalar(wpimgobj.alpha);
    WPShaderInfo   shaderInfo;
    {
        if (! hasEffect) {
            svData.parallaxDepth = { wpimgobj.parallaxDepth[0], wpimgobj.parallaxDepth[1] };

            if (hasAnimatedPuppetMesh) {
                WPMdlParser::AddPuppetShaderInfo(shaderInfo, *puppet);
            }
        }

        baseConstSvs["g_Color4"] = std::array<float, 4> {
            wpimgobj.color[0], wpimgobj.color[1], wpimgobj.color[2], initial_alpha
        };
        baseConstSvs["g_Color"] =
            std::array<float, 3> { wpimgobj.color[0], wpimgobj.color[1], wpimgobj.color[2] };
        baseConstSvs["g_Alpha"]      = initial_alpha;
        baseConstSvs["g_UserAlpha"]  = initial_alpha;
        baseConstSvs["g_Brightness"] = wpimgobj.brightness;

        // The image publishes layer opacity through g_Alpha and g_Color4.
        // Separate material inputs retain their defaults and authored bindings.
        shaderInfo.baseConstSvs = baseConstSvs;
        shaderInfo.baseConstSvs.erase("g_UserAlpha");
        shaderInfo.baseConstSvs.erase("g_Brightness");

        const auto loaded = LoadMaterial(vfs, wpimgobj.material, context.scene.get(), &material,
                                         &svData, context.user_properties, &shaderInfo);
        if (!loaded) {
            LOG_ERROR("Image layer '%s' could not load its material", wpimgobj.name.c_str());
            return;
        }
        source_info = *loaded;
        LoadConstvalue(material, wpimgobj.material, shaderInfo);
        LoadUserShaderValue(material, wpimgobj.material, shaderInfo, context.user_properties);
        source_sampler = ResolvePrimaryMaterialSampler(*context.scene, material);
        if (!material.textures.empty()) primary_source_texture = material.Texture(0);
    }
    // Ordinary autosize consumes the selected primary texture after user bindings resolve.
    // Allocation dimensions describe GPU storage; authored/model size is only the provisional
    // display size until this materialization boundary. A sprite uses one frame's content
    // dimensions before alignment, geometry and script initialization observe the owner.
    // Imported meshes and utility owners keep their distinct sizing contracts.
    const bool source_autosize = wpimgobj.autosize && !wpimgobj.fullscreen &&
        !wpimgobj.config.passthrough && !wpimgobj.projectlayer && !hasAuthoredPuppet;
    auto source_metadata = SceneImageSource::ResolveMetadata(
        *context.scene, material);
    if (source_autosize && source_metadata) {
        const auto& display_size = source_metadata->sprite
            ? source_metadata->content_size : source_metadata->display_size;
        LOG_INFO("SceneImageAutosizeInitial: layer=%d texture='%s' previous=[%.3f %.3f] "
                 "size=[%.3f %.3f] allocation=[%d %d]",
                 wpimgobj.id, primary_source_texture.c_str(), wpimgobj.size[0], wpimgobj.size[1],
                 display_size[0], display_size[1],
                 source_metadata->allocation_size[0], source_metadata->allocation_size[1]);
        wpimgobj.size = display_size;
        context.scene->FindSceneObject(wpimgobj.id)->ImageRuntimeState()->size = wpimgobj.size;
    }
    if (!has_path_deformation)
        LoadAlignment(*spImgNode, wpimgobj.alignment, { wpimgobj.size[0], wpimgobj.size[1] });
    // Card/compose-camera size is independent of the source texture's destination extent.
    const std::array<float, 2> effect_source_size = wpimgobj.size;
    std::optional<SceneImageEffectLayer::DirectPuppetSource> direct_puppet_source;
    if (hasEffect && puppet && (hasStaticImageMesh || puppet->HasImageSkinning()) &&
        !puppet->HasImagePrivateChunk() &&
        !source_info.primary_sprite &&
        !is_offscreen_dependency_source && !has_shader_color_blend &&
        !wpimgobj.config.passthrough) {
        direct_puppet_source.emplace();
        if (hasStaticImageMesh) {
            // Static crop meshes share the imported-image publication lifecycle, but have no
            // pose or alternate skinned program. Preserve direct drawing while every effect is
            // initially hidden; the existing visibility transition promotes the owner once an
            // effect becomes visible and retains that state on later hide/show changes.
            direct_puppet_source->ordinary_shader = material.customShader.shader;
            direct_puppet_source->direct_shader = material.customShader.shader;
        } else if (!LoadImageDirectPuppetSource(context, wpimgobj, *puppet, shaderInfo,
                                                material, *direct_puppet_source)) return;
    }
    std::optional<SceneImageEffectLayer::PrelightingSource> prelighting_source;
    if (hasEffect && !LoadImagePrelightingSource(context, wpimgobj, puppet.get(), shaderInfo,
                                                 material, prelighting_source)) return;
    std::shared_ptr<const SceneMesh::MaskedDrawMaterials> masked_materials;
    if (hasAnimatedPuppetMesh && !puppet->masks.empty()) {
        if (!LoadImageMaskedDrawMaterials(context, wpimgobj, *puppet, shaderInfo,
                                          material, masked_materials)) return;
        if (prelighting_source) {
            prelighting_source->mesh->SetMaskedDrawMaterials(masked_materials);
        }
    }
    // Destination targets and effect FBOs are fixed-size images sized from the source texture
    // content (or the card for texture-less / passthrough helpers), never from the scene camera.
    const ImageDestinationExtent destination_extent =
        ResolveImageDestinationExtent(context, destination_policy, material, effect_source_size);
    // Destination filtering follows the source unless the layer explicitly disables
    // interpolation. Addressing belongs to the destination itself, not to the source file;
    // include both settings in the intern key and use the same sampler for both slots.
    const TextureSample destination_sampler = DestinationRenderTargetSampler(
        destination_policy.force_point_sampling || destination_extent.suffix == 'n',
        destination_policy.clamp_uvs);
    // Destination setup clamps the selected source extent before either the destination pair or
    // the authored effect FBOs use it.
    const std::array<float, 2> effect_target_resolution {
        static_cast<float>(ClampDestinationRenderTargetExtent(destination_extent.extent[0])),
        static_cast<float>(ClampDestinationRenderTargetExtent(destination_extent.extent[1])),
    };

    // mesh
    SceneMesh effct_final_mesh {};
    auto      spMesh = std::make_shared<SceneMesh>();
    auto&     mesh   = *spMesh;
    const bool source_mapping_pending = IsImageLayerCompositeTex(primary_source_texture) &&
        !context.scene->renderTargets.contains(primary_source_texture);
    const auto card_inset = wpimgobj.solidlayer ? ImageCardInset::None
                          : wpimgobj.nopadding  ? ImageCardInset::OutputOnly
                                                : ImageCardInset::DirectAndOutput;
    ImageCardMapping mapping;

    {
        if (primary_source_texture == SpecTex_Default && !wpimgobj.config.passthrough &&
            !wpimgobj.fullscreen && !wpimgobj.config.billboard) {
            const auto size = OutputFramebufferEffectTargetSize(context);
            mapping = ResolveImageCardMapping(size[0], size[1], size[0], size[1], card_inset);
        } else if (!wpimgobj.config.billboard && !source_mapping_pending &&
            exists(material.customShader.constValues, WE_GLTEX_RESOLUTION_NAMES[0])) {
            const auto& r = material.customShader.constValues.at(WE_GLTEX_RESOLUTION_NAMES[0]);
            const std::array<float, 2> padded_map_rate { r[2] / r[0], r[3] / r[1] };

            /*
             * Ordinary padded images sample the card UV directly, so their base coordinates must
             * be cropped to the logical content extent. Sprite frames already encode rotation and
             * translation normalized against the physical mip0 atlas. Cropping the card before
             * that frame transform applies the same content-to-physical ratio twice and stretches
             * a partial frame over the authored layer. Keep sprite cards in frame-local [0, 1]
             * space while preserving the physical/content resolution contract for shader users.
             */
            if (source_info.primary_sprite) {
                if (padded_map_rate[0] != 1.0f || padded_map_rate[1] != 1.0f) {
                    LOG_INFO("SceneImageCardUvContract: layer=%d name='%s' texture='%s' "
                             "physical=[%.0f %.0f] content=[%.0f %.0f] "
                             "skipped-card-uv=[%.4f %.4f] "
                             "final-card-uv=[1.0000 1.0000] owner=sprite-frame",
                             wpimgobj.id,
                             wpimgobj.name.c_str(),
                             primary_source_texture.c_str(),
                             r[0],
                             r[1],
                             r[2],
                             r[3],
                             padded_map_rate[0],
                             padded_map_rate[1]);
                }
            } else {
                mapping = ResolveImageCardMapping(r[0], r[1], r[2], r[3], card_inset);
            }
        } else if (!wpimgobj.config.billboard && primary_source_texture.empty() &&
                   !wpimgobj.config.passthrough && !wpimgobj.fullscreen) {
            mapping = ResolveImageCardMapping(wpimgobj.size[0], wpimgobj.size[1],
                                              wpimgobj.size[0], wpimgobj.size[1], card_inset);
        }
        const auto& card_uvs = mapping.direct;

        if (hasAnimatedPuppetMesh) {
            if (hasEffect) {
                // The source material already evaluates authored image behavior before the effect
                // sequence. Ordinary publication ranges sample that result with a utility
                // material; masked ranges select their separate clipped executable. Both
                // consume the original mesh and the same immutable owner pose.
                GenCardMesh(
                    mesh, { (uint16_t)wpimgobj.size[0], (uint16_t)wpimgobj.size[1] }, card_uvs);
                WPMdlParser::GenPuppetMesh(effct_final_mesh, *puppet);
            } else {
                svData.puppet_layer = shared_puppet_pose;
                WPMdlParser::GenPuppetMesh(mesh, *puppet);
            }
        } else if (hasStaticImageMesh) {
            if (hasEffect) {
                // Static image-puppet meshes authored in the puppet slot are final-layer shape
                // masks, not animated sources. The effect chain still needs a normal layer-sized
                // source card so filters sample the full media texture. The neutral publication
                // draw then uses the authored mesh to clip the resolved image without skinning;
                // an effect's custom vertex shader must not replace this final crop geometry.
                GenCardMesh(
                    mesh, { (uint16_t)wpimgobj.size[0], (uint16_t)wpimgobj.size[1] }, card_uvs);
                WPMdlParser::GenPuppetMesh(effct_final_mesh, *puppet);
            } else {
                // No-effect static image puppets can draw the authored mesh directly. This keeps
                // the exported crop geometry and UVs while avoiding any WPPuppet runtime state,
                // which does not exist for flag-9 static image mesh files.
                WPMdlParser::GenPuppetMesh(mesh, *puppet);
            }
        } else {
            if (hasAuthoredPuppet) {
                // Keep this diagnostic tied to the geometry fallback point. The parser error above
                // explains why the authored puppet was unusable; this line records the rendering
                // consequence before the rectangular card hides the real cause in visual output.
                LOG_INFO("ImagePuppetFallback: layer=%d name='%s' puppet='%s' using rectangular "
                         "card mesh",
                         wpimgobj.id,
                         wpimgobj.name.c_str(),
                         wpimgobj.puppet.c_str());
            }
            const auto source_mesh_size = wpimgobj.size;
            GenCardMesh(
                mesh, { (uint16_t)source_mesh_size[0], (uint16_t)source_mesh_size[1] }, card_uvs);
            GenCardMesh(effct_final_mesh,
                        { (uint16_t)wpimgobj.size[0], (uint16_t)wpimgobj.size[1] }, mapping.output);
        }
    }
    mesh.SetMaskedDrawMaterials(masked_materials);
    effct_final_mesh.SetMaskedDrawMaterials(masked_materials);
    // A passthrough source cleared to transparent publishes with translucent blending.
    // colorBlendMode 31 takes precedence over that rule; other images retain their authored
    // destination blend independently of the source-pass override below.
    const auto authored_destination_blend =
        ResolveObjectFinalBlend(material.blenmode, wpimgobj.colorBlendMode);
    const auto transparent_destination_blend =
        ResolveObjectFinalBlend(BlendMode::Translucent, wpimgobj.colorBlendMode);
    const auto imgBlendMode = wpimgobj.config.passthrough && !wpimgobj.copybackground
        ? transparent_destination_blend : authored_destination_blend;
    // disable img material blend, as it's the first effect node now
    if (hasEffect) {
        material.blenmode = BlendMode::Normal;
    } else {
        material.blenmode = imgBlendMode;
    }
    mesh.AddMaterial(std::move(material));
    if (source_mapping_pending) {
        // Construct the card in its unit UV domain while the source name is unresolved. No draw
        // can consume this provisional mapping: both cold scene loading and dynamic creation
        // complete their pending metadata before registering scripts or preparing render passes.
        context.pending_image_source_mappings.push_back({
            mesh.SharedMaterial(), wpimgobj.id,
            hasEffect ? std::make_optional(destination_policy) : std::nullopt,
        });
    }
    spImgNode->AddMesh(spMesh);
    auto& image_owner = context.scene->EnsureSceneObject(wpimgobj.id);
    image_owner.SetImageSource(std::make_shared<SceneImageSource>(
        image_owner, spImgNode, mesh, SceneImageSource::Policy {
            .observe_changes = !wpimgobj.fullscreen && !wpimgobj.config.passthrough,
            .autosize = source_autosize,
            .crop_card_uvs = !wpimgobj.config.billboard &&
                (hasEffect || (!hasAnimatedPuppetMesh && !hasStaticImageMesh)),
            .generated_output_card = hasEffect && !hasAnimatedPuppetMesh && !hasStaticImageMesh,
            .inset = card_inset,
        }, std::move(source_metadata), mapping));
    RegisterUserShaderValueBindings(
        context, wpimgobj.material, shaderInfo, spImgNode.get(), wpimgobj.id, wpimgobj.name);

    if (hasAnimatedPuppetMesh) {
        svData.puppet_layer = shared_puppet_pose;
    }

    ConfigureBoneAttachment(context,
                            wpimgobj.parent,
                            wpimgobj.attachment,
                            "object",
                            wpimgobj.name,
                            svData);

    svData.parallaxDepth = { wpimgobj.parallaxDepth[0], wpimgobj.parallaxDepth[1] };


    if (hasEffect) {
        auto& scene = *context.scene;
        std::string effect_camera_name = EffectCameraName(wpimgobj.id);
        const auto  effect_camera_clip = ResolveImageEffectCameraClipRange(hasAnimatedPuppetMesh);
        // set camera to attatch effect
        if (isCompose) {
            const int32_t source_camera_width =
                std::max<int32_t>(1, static_cast<int32_t>(std::lround(effect_source_size[0])));
            const int32_t source_camera_height =
                std::max<int32_t>(1, static_cast<int32_t>(std::lround(effect_source_size[1])));
            scene.cameras[effect_camera_name] = std::make_shared<SceneCamera>(
                source_camera_width,
                source_camera_height,
                effect_camera_clip.near_clip,
                effect_camera_clip.far_clip);
            scene.cameras.at(effect_camera_name)->AttatchNode(spImgNode);
            LOG_INFO("SceneCompositionLayerSourceCamera: layer=%d name='%s' camera='%s' "
                     "size=[%d, %d] source-target=[%.3f, %.3f] near=%.3f far=%.3f "
                     "animated-puppet=%s",
                     wpimgobj.id,
                     wpimgobj.name.c_str(),
                     effect_camera_name.c_str(),
                     source_camera_width,
                     source_camera_height,
                     effect_source_size[0],
                     effect_source_size[1],
                     effect_camera_clip.near_clip,
                     effect_camera_clip.far_clip,
                     hasAnimatedPuppetMesh ? "true" : "false");
        } else {
            // Keep the effect camera extents in display units. The render target
            // resolution below may still be reduced independently.
            i32 w                   = (i32)wpimgobj.size[0];
            i32 h                   = (i32)wpimgobj.size[1];
            scene.cameras[effect_camera_name] = std::make_shared<SceneCamera>(
                w, h, effect_camera_clip.near_clip, effect_camera_clip.far_clip);
            scene.cameras.at(effect_camera_name)->AttatchNode(context.effect_camera_node);
            LOG_INFO("SceneImageEffectSourceCamera: layer=%d name='%s' camera='%s' "
                     "size=[%d, %d] near=%.3f far=%.3f animated-puppet=%s",
                     wpimgobj.id,
                     wpimgobj.name.c_str(),
                     effect_camera_name.c_str(),
                     w,
                     h,
                     effect_camera_clip.near_clip,
                     effect_camera_clip.far_clip,
                     hasAnimatedPuppetMesh ? "true" : "false");
        }
        const int32_t effect_target_width = ClampDestinationRenderTargetExtent(
            static_cast<int32_t>(std::lround(effect_target_resolution[0])));
        const int32_t effect_target_height = ClampDestinationRenderTargetExtent(
            static_cast<int32_t>(std::lround(effect_target_resolution[1])));
        // Both static and animated imported meshes finish effects in texture space before a
        // neutral draw publishes their geometry. Allocate that private branch before material
        // binding. Initially hidden effects can still draw directly; resident resources let the
        // first visible effect promote the owner without rebuilding its imported mesh.
        const bool private_destination_output = is_offscreen_dependency_source ||
            hasAnimatedPuppetMesh || hasStaticImageMesh || has_shader_color_blend;
        const SceneRenderTarget destination_target {
            .width = effect_target_width,
            .height = effect_target_height,
            .mapWidth = effect_target_width,
            .mapHeight = effect_target_height,
            .allowReuse = true,
            .sample = destination_sampler,
        };
        const auto effect_destination_names = ResolveSceneDestinationRenderTargets(
            scene, wpimgobj.id, wpimgobj.parent, private_destination_output, destination_target);
        const std::string& effect_ppong_a = effect_destination_names[0];
        const std::string& effect_ppong_b = effect_destination_names[1];
        // Source and destination are drawing phases of the same authored object. Keep its
        // identity here; the parser registers the canonical LayerNode after parent resolution,
        // and uniform evaluation reads its current transform through that owner at draw time.
        auto imgEffectLayer = std::make_shared<SceneImageEffectLayer>(
            scene.EnsureSceneObject(wpimgobj.id), wpimgobj.size[0], wpimgobj.size[1],
            effect_ppong_a, effect_ppong_b);
        imgEffectLayer->SetDestinationUsesCardSize(destination_extent.uses_card_size);
        imgEffectLayer->SetSourceTexturePolicy({
            .card_sized_destination = destination_policy.card_sized,
            .force_point_sampling = destination_policy.force_point_sampling,
            .clamp_uvs = destination_policy.clamp_uvs,
        });
        {
            // Fullscreen image-effect layers are postprocess-style framebuffer passes. Remember
            // that authored shape here so ResolveEffect() can keep their final shader on the
            // effect-camera fullscreen quad instead of projecting the 2x2 utility mesh through the
            // active scene camera.
            if (wpimgobj.fullscreen) {
                // Fullscreen geometry stays in the effect camera's 2x2 raster domain, while
                // effect matrices scale by the source framebuffer's content pixels resolved
                // during this resource setup. Do not replace the incoming scene camera or
                // resize the raster card to compensate for that distinct matrix extent.
                imgEffectLayer->SetFullscreenTextureSize({
                    static_cast<float>(destination_extent.extent[0]),
                    static_cast<float>(destination_extent.extent[1]),
                });
            }
            imgEffectLayer->SetFinalBlend(authored_destination_blend);
            imgEffectLayer->SetTransparentCompositionBlend(transparent_destination_blend);
            const auto source_policy = imgEffectLayer->SourceContributionPolicy();
            if (isCompose) {
                LOG_INFO("SceneCompositionLayerSourcePolicy: layer=%d name='%s' "
                         "copybackground=%s policy=%.*s",
                         wpimgobj.id,
                         wpimgobj.name.c_str(),
                         wpimgobj.copybackground ? "true" : "false",
                         static_cast<int>(ImageEffectSourcePolicyName(source_policy).size()),
                         ImageEffectSourcePolicyName(source_policy).data());
            }
            imgEffectLayer->SourceMesh().ChangeMeshDataFrom(mesh);
            if (direct_puppet_source) {
                imgEffectLayer->SetDirectPuppetSource(std::move(*direct_puppet_source));
            }
            if (prelighting_source) {
                imgEffectLayer->SetPrelightingSource(std::move(*prelighting_source));
                svData.SetEffectLayerProjection(imgEffectLayer.get());
            }
            imgEffectLayer->FinalMesh().ChangeMeshDataFrom(effct_final_mesh);
            // Draw the authored image mesh when all effects are hidden. Imported meshes retain
            // their crop geometry and bone attributes; ordinary cards retain source-file UVs
            // instead of a resolved effect texture's full UVs.
            const bool custom_geometry = hasStaticImageMesh || hasAnimatedPuppetMesh ||
                                         has_path_deformation;
            imgEffectLayer->SetDirectDrawMesh(custom_geometry ? imgEffectLayer->FinalMesh()
                                                              : imgEffectLayer->SourceMesh());
            // The owning SceneObject owns the effect bridge; the private effect camera is a pure
            // projection resource with no back-reference. The bridge records that camera's name so
            // source passes select it explicitly. It never becomes an inherited object camera;
            // geometry updates and destruction reach the projection resource through its owner.
            scene.EnsureSceneObject(wpimgobj.id).SetImageEffectLayer(imgEffectLayer);
            scene.EnsureSceneObject(wpimgobj.id).SetResourceSetupCallback(
                [](Scene& setup_scene, SceneObject& owner) {
                    owner.ImageEffectLayer()->RefreshDestinationTargets(setup_scene);
                });
            imgEffectLayer->SetBridgeCameraName(effect_camera_name);
            imgEffectLayer->AddRuntimeCameraName(effect_camera_name);
        }
        // Destination targets keep the output size resolved at load for fullscreen layers.
        // Only a new layer layout selects another shared extent or recreates its private slot.
        {
            imgEffectLayer->AddRuntimeRenderTargetName(effect_ppong_a);
            imgEffectLayer->AddRuntimeRenderTargetName(effect_ppong_b);
            LOG_INFO("SceneEffectPingPongTargetResolve: layer=%d name='%s' "
                     "pingpong-a='%s' pingpong-b='%s' authored-size=[%.3f, %.3f] "
                     "target=%dx%d policy=%s filter=%s wrap=%s texture='%s' fullscreen=%s",
                     wpimgobj.id,
                     wpimgobj.name.c_str(),
                     effect_ppong_a.c_str(),
                     effect_ppong_b.c_str(),
                     effect_source_size[0],
                     effect_source_size[1],
                     effect_target_width,
                     effect_target_height,
                     destination_extent.policy,
                     wpimgobj.nointerpolation || destination_extent.suffix == 'n' ? "point" : "linear",
                     wpimgobj.clampuvs ? "clamp" : "repeat",
                     primary_source_texture.c_str(),
                     wpimgobj.fullscreen ? "true" : "false");
        }
        {
            // A zero-effect composition still publishes its child source, and a dependency source
            // can also be visible in the enclosing destination. Materialize this draw for every
            // bridge; the graph's live visibility/phase gate decides whether it runs. Sampling
            // slot zero here does not replace the private texture used by readers.
            const auto finalCompositeTransformData = BuildEffectWriterTransformData(
                context,
                BuildImageEffectFinalCompositeContract(wpimgobj));
            ConfigureEffectFinalComposite(context,
                                          *imgEffectLayer,
                                          effect_ppong_a,
                                          wpimgobj.id,
                                          wpimgobj.name,
                                          wpimgobj.colorBlendMode,
                                          &finalCompositeTransformData,
                                          hasAnimatedPuppetMesh ? puppet.get() : nullptr,
                                          masked_materials ? &masked_materials->clipped : nullptr);
        }
        LoadLayerEffects(context, *imgEffectLayer, wpimgobj.effects, effect_target_resolution,
                         baseConstSvs, BuildImageEffectMaterialContract(wpimgobj, *imgEffectLayer),
                         effect_ppong_a, hasAnimatedPuppetMesh ? &shared_puppet_pose : nullptr);

        // The final authored material draws the layer card into the restored destination. Its
        // shader name does not change that rule: custom vertex effects and cursor unprojection
        // need the same layer geometry and object-inclusive MVP as stock effects. Dependencies,
        // imported image meshes and framebuffer color blending have an additional publication stage
        // and retain their corresponding resource contract.
        if (is_offscreen_dependency_source) {
            imgEffectLayer->SetFinalOutputCapability(
                FinalOutputCapability::PrivateDependency);
        } else if (hasAnimatedPuppetMesh || hasStaticImageMesh) {
            imgEffectLayer->SetFinalOutputCapability(
                FinalOutputCapability::PrivatePuppetPublication);
        } else if (has_shader_color_blend) {
            imgEffectLayer->SetFinalOutputCapability(
                FinalOutputCapability::PrivateThenPublish);
        } else {
            imgEffectLayer->SetFinalOutputCapability(FinalOutputCapability::SceneAuthoredWriter);
        }
        imgEffectLayer->RefreshPuppetPublicationState();
        if (has_path_deformation) imgEffectLayer->SyncResolvedOutputMesh();
        LOG_INFO("SceneEffectOutputCapability: layer=%d name='%s' capability=%.*s "
                 "dependency=%s puppet=%s source-policy=%.*s",
                 wpimgobj.id,
                 wpimgobj.name.c_str(),
                 static_cast<int>(FinalOutputCapabilityName(
                     imgEffectLayer->DeclaredFinalOutputCapability()).size()),
                 FinalOutputCapabilityName(
                     imgEffectLayer->DeclaredFinalOutputCapability()).data(),
                 is_offscreen_dependency_source ? "true" : "false",
                 hasAnimatedPuppetMesh ? "true" : "false",
                 static_cast<int>(ImageEffectSourcePolicyName(
                     imgEffectLayer->SourceContributionPolicy()).size()),
                 ImageEffectSourcePolicyName(
                     imgEffectLayer->SourceContributionPolicy()).data());

        int32_t source_width = 0;
        int32_t source_height = 0;
        if (const auto source_texture_it = scene.textures.find(primary_source_texture);
            source_texture_it != scene.textures.end()) {
            source_width = source_texture_it->second.width;
            source_height = source_texture_it->second.height;
        } else if (const auto source_target_it = scene.renderTargets.find(primary_source_texture);
                   source_target_it != scene.renderTargets.end()) {
            source_width = source_target_it->second.ContentWidth();
            source_height = source_target_it->second.ContentHeight();
        }
        const auto& pingpong_a = scene.renderTargets.at(effect_ppong_a);
        const auto& pingpong_b = scene.renderTargets.at(effect_ppong_b);
        const auto& display_target = scene.renderTargets.at(SpecTex_Default.data());
        LOG_INFO("SceneEffectTextureContract: layer=%d name='%s' source='%s' "
                 "source-size=[%d %d] authored-layer-size=[%.3f %.3f] "
                 "source-sampler=[wrap-s=%.*s wrap-t=%.*s mag=%.*s min=%.*s] "
                 "private-target-a='%s' private-target-a-size=[%d %d] "
                 "intermediate-sampler-a=[wrap-s=%.*s wrap-t=%.*s mag=%.*s min=%.*s] "
                 "private-target-b='%s' private-target-b-size=[%d %d] "
                 "intermediate-sampler-b=[wrap-s=%.*s wrap-t=%.*s mag=%.*s min=%.*s] "
                 "display-target='%.*s' display-target-size=[%d %d] output-policy=%.*s",
                 wpimgobj.id,
                 wpimgobj.name.c_str(),
                 primary_source_texture.c_str(),
                 source_width,
                 source_height,
                 wpimgobj.size[0],
                 wpimgobj.size[1],
                 static_cast<int>(TextureWrapName(source_sampler.wrapS).size()),
                 TextureWrapName(source_sampler.wrapS).data(),
                 static_cast<int>(TextureWrapName(source_sampler.wrapT).size()),
                 TextureWrapName(source_sampler.wrapT).data(),
                 static_cast<int>(TextureFilterName(source_sampler.magFilter).size()),
                 TextureFilterName(source_sampler.magFilter).data(),
                 static_cast<int>(TextureFilterName(source_sampler.minFilter).size()),
                 TextureFilterName(source_sampler.minFilter).data(),
                 effect_ppong_a.c_str(),
                 pingpong_a.width,
                 pingpong_a.height,
                 static_cast<int>(TextureWrapName(pingpong_a.sample.wrapS).size()),
                 TextureWrapName(pingpong_a.sample.wrapS).data(),
                 static_cast<int>(TextureWrapName(pingpong_a.sample.wrapT).size()),
                 TextureWrapName(pingpong_a.sample.wrapT).data(),
                 static_cast<int>(TextureFilterName(pingpong_a.sample.magFilter).size()),
                 TextureFilterName(pingpong_a.sample.magFilter).data(),
                 static_cast<int>(TextureFilterName(pingpong_a.sample.minFilter).size()),
                 TextureFilterName(pingpong_a.sample.minFilter).data(),
                 effect_ppong_b.c_str(),
                 pingpong_b.width,
                 pingpong_b.height,
                 static_cast<int>(TextureWrapName(pingpong_b.sample.wrapS).size()),
                 TextureWrapName(pingpong_b.sample.wrapS).data(),
                 static_cast<int>(TextureWrapName(pingpong_b.sample.wrapT).size()),
                 TextureWrapName(pingpong_b.sample.wrapT).data(),
                 static_cast<int>(TextureFilterName(pingpong_b.sample.magFilter).size()),
                 TextureFilterName(pingpong_b.sample.magFilter).data(),
                 static_cast<int>(TextureFilterName(pingpong_b.sample.minFilter).size()),
                 TextureFilterName(pingpong_b.sample.minFilter).data(),
                 static_cast<int>(SpecTex_Default.size()),
                 SpecTex_Default.data(),
                 display_target.width,
                 display_target.height,
                 static_cast<int>(FinalOutputCapabilityName(
                     imgEffectLayer->DeclaredFinalOutputCapability()).size()),
                 FinalOutputCapabilityName(
                     imgEffectLayer->DeclaredFinalOutputCapability()).data());
    }
    if (uses_routed_parent) {
        ConfigureInheritedParentBinding(context, wpimgobj.parent, svData);
        context.scene->sceneGraph->AppendChild(spImgNode);
    } else {
        AttachNodeToScene(context, spImgNode, wpimgobj.parent, wpimgobj.name);
    }
    context.object_nodes[wpimgobj.id] = spImgNode;
    context.scene->AddLayerRuntimeNode(wpimgobj.id, spImgNode.get());
    if (hasAnimatedPuppetMesh) {
        context.object_puppets[wpimgobj.id] = puppet->puppet.get();
    }
    context.shader_updater->SetNodeData(spImgNode.get(), svData);
    RegisterLayerSceneState(
        context, wpimgobj.id, wpimgobj.parent, wpimgobj.attachment, wpimgobj.visible);
    context.scene->ApplyLayerVisibility(wpimgobj.id);
}

static bool ConfigureTextFramebufferSource(ParseContext& context, SceneTextPrimitive& primitive,
                                            SceneImageEffectLayer& effect_layer,
                                            const WPShaderValueData& transform_data) {
    wpscene::WPMaterial source;
    if (!wpscene::LoadMaterialAsset(*context.vfs, "/assets/materials/util/composelayer_clearalpha.json",
                             source)) {
        LOG_ERROR("SceneTextFramebufferSource: layer=%d failed to load source material",
                  primitive.object.id);
        return false;
    }

    WPShaderInfo shader_info;
    shader_info.baseConstSvs = context.global_base_uniforms;
    SceneMaterial material;
    WPShaderValueData source_data;
    if (!LoadMaterial(*context.vfs, source, context.scene.get(), &material, &source_data,
                      context.user_properties, &shader_info)) {
        LOG_ERROR("SceneTextFramebufferSource: layer=%d failed to compile source material",
                  primitive.object.id);
        return false;
    }
    source_data.CopyParallaxContractFrom(transform_data);
    source_data.SetEffectLayerProjection(&effect_layer);

    auto mesh = std::make_shared<SceneMesh>(true);
    mesh->ChangeMeshDataFrom(effect_layer.FinalMesh());
    mesh->AddMaterial(std::move(material));
    auto phase = std::make_shared<SceneDrawPhase>(effect_layer.Owner());
    phase->SetName(primitive.object.name + "::framebuffer-source");
    phase->SetMesh(std::move(mesh));
    // The named private camera retains source alpha-write ownership. Graph invocation state
    // independently selects the incoming projection for the material's framebuffer sample;
    // the stock vertex shader uses UVs, not this projection, to rasterize the complete target.
    phase->SetProjection(SceneDrawPhase::Space::Layer, primitive.bridge.camera_name);
    context.shader_updater->SetNodeData(phase.get(), source_data);
    primitive.bridge.framebuffer_source = std::move(phase);
    return true;
}

static bool CanUseTextCompositionScratch(const wpscene::WPTextObject& text,
                                         const TextLayerRenderContract& contract) {
    // A single two-pass filter can use the text bridge's spare destination. The first pass
    // overwrites it, and the second samples it while publishing to the enclosing destination.
    // A shared intermediate would instead pick up the last layout's extent, even when that
    // layout belongs to a hidden horizontal variant of a tall vertical label.
    if (contract.uses_private_dependency_bridge || contract.uses_shader_color_blend_bridge ||
        text.nointerpolation || !text.clampuvs || text.effects.size() != 1) return false;
    const auto& effect = text.effects.front();
    if (effect.fbos.size() != 1 || effect.passes.size() != 2 || effect.materials.size() != 2 ||
        !effect.commands.empty() || !effect.clear_functions.empty()) return false;

    // Explicit targets, feedback and named clears retain their authored lifetime. Only a
    // full-resolution composition buffer with a local write followed by a binding is scratch.
    const auto& fbo = effect.fbos.front();
    constexpr auto unspecified = std::numeric_limits<uint16_t>::max();
    if (!fbo.name.starts_with(WE_FULL_COMPO_BUFFER_PREFIX) || fbo.unique || fbo.clear_on_setup ||
        fbo.width != unspecified || fbo.height != unspecified || fbo.fit != unspecified ||
        fbo.scale != 1 || fbo.format != "rgba_backbuffer") return false;
    const auto& first  = effect.passes.front();
    const auto& last   = effect.passes.back();
    const auto& writer = effect.materials.front();
    if (first.target != fbo.name || !last.target.empty() || first.compose || last.compose ||
        writer.blending != "normal" || writer.alphawriting == "disabled" ||
        writer.depthtest != "disabled" || writer.depthwrite != "disabled") return false;
    // Literal material references do not follow the effect's binding table.
    for (const auto& material : effect.materials) {
        const auto& names = material.textures;
        if (std::find(names.begin(), names.end(), fbo.name) != names.end()) return false;
    }
    const auto reads_buffer = [&](const auto& bind) { return bind.name == fbo.name; };
    return std::none_of(first.bind.begin(), first.bind.end(), reads_buffer) &&
           std::any_of(last.bind.begin(), last.bind.end(), reads_buffer);
}

void ParseTextObj(ParseContext& context, wpscene::WPTextObject& text_obj) {
    TextLayerRenderContract render_contract;
    render_contract.has_materialized_authored_effects = ! text_obj.effects.empty();
    render_contract.has_visible_authored_effects = std::any_of(
        text_obj.effects.begin(), text_obj.effects.end(), [&](const auto& effect) {
            return ResolveEffectVisibility(effect, context.user_properties);
        });
    render_contract.uses_private_dependency_bridge =
        context.scene->IsLayerOffscreenDependencySource(text_obj.id);
    render_contract.uses_shader_color_blend_bridge =
        UsesShaderColorBlendMode(text_obj.colorBlendMode);
    render_contract.uses_path_deformation_bridge =
        context.scene->EnsureSceneObject(text_obj.id).Path().deformation != nullptr;

    // Bridge ownership is resolved before materialization and remains stable. The visible-effect
    // part of the contract can later change padding and destination extent without discarding the
    // authored effect materials or creating a second text representation.

    // Only leaf layers can wait. A child, an anchored neighbour or a
    // separate pass consuming this layer can need its size while hidden.
    const bool defer_layout = !context.scene->IsLayerVisible(text_obj.id) &&
        !context.dependent_parent_ids.contains(text_obj.id) &&
        !render_contract.uses_private_dependency_bridge && text_obj.attachment.empty() &&
        (text_obj.anchor.empty() || text_obj.anchor == "none") &&
        CanDeferExternalFont(*context.vfs, text_obj.font);
    std::shared_ptr<SceneTextPrimitive> primitive;
    std::string                         error;
    if (! BuildSceneTextPrimitive(
            *context.vfs,
            text_obj,
            render_contract,
            0,
            context.scene->textRenderScale,
            &primitive,
            &error,
            defer_layout)) {
        LOG_ERROR("build text primitive '%s' failed: %s", text_obj.name.c_str(), error.c_str());
        return;
    }
    if (defer_layout) context.scene->deferredTextLayerIds.insert(text_obj.id);

    const bool has_effect = render_contract.RequiresBridge();
    auto       spTextNode = std::make_shared<SceneNode>(Vector3f(text_obj.origin.data()),
                                                         Vector3f(text_obj.scale.data()),
                                                         Vector3f(text_obj.angles.data()),
                                                         text_obj.name);
    spTextNode->ID() = text_obj.id;
    spTextNode->AddText(primitive);

    WPShaderValueData svData;
    svData.parallaxDepth = { text_obj.parallaxDepth[0], text_obj.parallaxDepth[1] };

    ConfigureBoneAttachment(context,
                            text_obj.parent,
                            text_obj.attachment,
                            "text object",
                            text_obj.name,
                            svData);

    if (has_effect) {
        auto&             scene       = *context.scene;
        const std::string camera_name = EffectCameraName(text_obj.id);
        primitive->bridge.camera_name = camera_name;
        const auto destination_extent = ResolveTextDestinationExtent(primitive->VisibleDisplaySize());
        primitive->bridge.bridge_backing_extent = {
            static_cast<uint32_t>(destination_extent[0]),
            static_cast<uint32_t>(destination_extent[1]),
        };
        const auto destination_sampler = DestinationRenderTargetSampler(
            text_obj.nointerpolation, text_obj.clampuvs);
        const SceneRenderTarget text_pingpong_target {
            .width = static_cast<int32_t>(primitive->bridge.bridge_backing_extent[0]),
            .height = static_cast<int32_t>(primitive->bridge.bridge_backing_extent[1]),
            .mapWidth = static_cast<int32_t>(primitive->bridge.bridge_backing_extent[0]),
            .mapHeight = static_cast<int32_t>(primitive->bridge.bridge_backing_extent[1]),
            .allowReuse = false,
            .sample = destination_sampler,
        };
        const auto bridge_destination_names = ResolveSceneDestinationRenderTargets(
            scene,
            text_obj.id,
            text_obj.parent,
            render_contract.uses_private_dependency_bridge ||
                render_contract.uses_path_deformation_bridge ||
                render_contract.uses_shader_color_blend_bridge,
            text_pingpong_target);
        primitive->bridge.pingpong_a = bridge_destination_names[0];
        primitive->bridge.pingpong_b = bridge_destination_names[1];

        const std::array<float, 2> effect_target_resolution {
            static_cast<float>(text_pingpong_target.width),
            static_cast<float>(text_pingpong_target.height),
        };

        const auto display_size = primitive->VisibleDisplaySize();
        SceneMesh  effect_final_mesh {};
        RebuildTextPrimitiveVisibleMesh(&effect_final_mesh, *primitive);

        scene.cameras[camera_name] = std::make_shared<SceneCamera>(
            std::max(1, static_cast<int32_t>(std::lround(display_size[0]))),
            std::max(1, static_cast<int32_t>(std::lround(display_size[1]))),
            -1.0f,
            1.0f);
        scene.cameras.at(camera_name)->AttatchNode(context.effect_camera_node);

        auto imgEffectLayer = std::make_shared<SceneImageEffectLayer>(scene.EnsureSceneObject(text_obj.id),
                                                                      display_size[0],
                                                                      display_size[1],
                                                                      primitive->bridge.pingpong_a,
                                                                      primitive->bridge.pingpong_b);
        imgEffectLayer->SetFinalBlend(
            ResolveObjectFinalBlend(BlendMode::Translucent, text_obj.colorBlendMode));
        imgEffectLayer->FinalMesh().ChangeMeshDataFrom(effect_final_mesh);
        // Same contract as image layers: the object owns the bridge, and the bridge records the
        // camera it materialized; the camera itself carries no back-reference.
        scene.EnsureSceneObject(text_obj.id).SetImageEffectLayer(imgEffectLayer);
        imgEffectLayer->SetBridgeCameraName(camera_name);
        imgEffectLayer->AddRuntimeCameraName(camera_name);

        imgEffectLayer->AddRuntimeRenderTargetName(primitive->bridge.pingpong_a);
        imgEffectLayer->AddRuntimeRenderTargetName(primitive->bridge.pingpong_b);
        const auto source_size = primitive->VisibleSourceSize();
        const auto& bridge_camera = *scene.cameras.at(camera_name);
        const auto& bridge_target = scene.renderTargets.at(primitive->bridge.pingpong_a);
        LOG_INFO("SceneTextBridgeContract: layer=%d name='%s' camera='%s' "
                 "camera-size=[%.3f %.3f] target='%s' target-size=[%d %d] "
                 "logical-display=[%.3f %.3f] logical-source=[%.3f %.3f] "
                 "glyph-display=[%.3f %.3f] glyph-source=[%.3f %.3f] "
                 "glyph-offset=[%.3f %.3f] display-offset=[%.3f %.3f] "
                 "source-crop=[%.3f %.3f %.3f %.3f] "
                 "final-mesh-bounds=[%.3f %.3f]-[%.3f %.3f]",
                 text_obj.id,
                 text_obj.name.c_str(),
                 camera_name.c_str(),
                 bridge_camera.Width(),
                 bridge_camera.Height(),
                 primitive->bridge.pingpong_a.c_str(),
                 bridge_target.width,
                 bridge_target.height,
                 display_size[0],
                 display_size[1],
                 source_size[0],
                 source_size[1],
                 primitive->layout.glyph_display_size[0],
                 primitive->layout.glyph_display_size[1],
                 primitive->layout.glyph_source_size[0],
                 primitive->layout.glyph_source_size[1],
                 primitive->layout.glyph_offset[0],
                 primitive->layout.glyph_offset[1],
                 primitive->layout.visible_display_offset[0],
                 primitive->layout.visible_display_offset[1],
                 primitive->layout.glyph_source_crop[0],
                 primitive->layout.glyph_source_crop[1],
                 primitive->layout.glyph_source_crop[2],
                 primitive->layout.glyph_source_crop[3],
                 -display_size[0] * 0.5f,
                 -display_size[1] * 0.5f,
                 display_size[0] * 0.5f,
                 display_size[1] * 0.5f);
        const auto finalCompositeTransformData = BuildEffectWriterTransformData(
            context, BuildTextEffectFinalCompositeContract(text_obj));
        // Materialize both private initialization choices with the bridge. An opaque source
        // starts with a live color clear, but a later background toggle needs this same retained
        // material without recreating scripts, effect programs or the authored text owner.
        if (!ConfigureTextFramebufferSource(
                context, *primitive, *imgEffectLayer, finalCompositeTransformData)) {
            return;
        }
        ConfigureEffectFinalComposite(context,
                                      *imgEffectLayer,
                                      primitive->bridge.pingpong_a,
                                      text_obj.id,
                                      text_obj.name,
                                      text_obj.colorBlendMode,
                                      &finalCompositeTransformData);

        const bool use_composition_scratch = CanUseTextCompositionScratch(text_obj, render_contract);
        const std::string in_rt        = primitive->bridge.pingpong_a;
        int32_t           effect_index = -1;
        for (const auto& wp_effect : text_obj.effects) {
            effect_index++;
            std::shared_ptr<SceneImageEffect> img_effect = std::make_shared<SceneImageEffect>();
            img_effect->SetIdentity(
                text_obj.id, wp_effect.id, static_cast<uint32_t>(effect_index), wp_effect.name);
            img_effect->SetMaterialRecords(wp_effect.material_records);
            const bool effect_initial_visible =
                ResolveEffectVisibility(wp_effect, context.user_properties);
            const bool effect_runtime_visibility =
                EffectVisibilityCanChangeAtRuntime(wp_effect);
            std::unordered_map<std::string, std::string> fbo_map;
            const auto feedback_fbos = wp_effect.FeedbackFboNames();

            for (const auto& wp_fbo : wp_effect.fbos) {
                if (use_composition_scratch) {
                    // Keep the destination alias in the pass templates. Text reshaping already
                    // rebinds both sides of the bridge, including materials using the old size.
                    fbo_map[wp_fbo.name] = primitive->bridge.pingpong_b;
                    continue;
                }
                const std::string rt_name =
                    EffectFboRenderTargetName(wp_fbo, wp_effect.id);
                const auto reference = wp_fbo.ResolveReferenceExtent(effect_target_resolution);
                const bool        persistent_feedback_fbo =
                    feedback_fbos.count(wp_fbo.name) != 0;
                const auto fbo_target = SceneRenderTarget::FromReferenceExtent(reference, wp_fbo.scale);
                InternNamedRenderTarget(scene, rt_name, fbo_target);
                if (wp_fbo.fit <= 4096 || persistent_feedback_fbo) {
                    LOG_INFO("SceneTextEffectFboResolve: layer=%d effect-id=%d effect='%s' "
                             "fbo='%s' target='%s' size=%dx%d scale=%u fit=%u "
                             "persistent-feedback=%s",
                             text_obj.id,
                             wp_effect.id,
                             wp_effect.name.c_str(),
                             wp_fbo.name.c_str(),
                             rt_name.c_str(),
                             fbo_target.width,
                             fbo_target.height,
                             static_cast<unsigned>(wp_fbo.scale),
                             static_cast<unsigned>(wp_fbo.fit),
                             persistent_feedback_fbo ? "true" : "false");
                }
                imgEffectLayer->AddEffectRenderTarget(rt_name, { wp_fbo.width, wp_fbo.height }, wp_fbo.fit);
                fbo_map[wp_fbo.name] = rt_name;
            }

            if (!use_composition_scratch) LoadEffectCommands(wp_effect, *img_effect, fbo_map);
            fbo_map.try_emplace("previous", in_rt);

            bool effect_materials_ok = true;
            for (usize material_index = 0; material_index < wp_effect.materials.size();
                 material_index++) {
                wpscene::WPMaterial material_source = wp_effect.materials.at(material_index);
                std::string         material_output { WE_EFFECT_PPONG_PREFIX_B };
                std::vector<usize>   fbo_texture_slots;
                bool                output_is_fbo = false;
                if (wp_effect.passes.size() > material_index) {
                    const auto& wp_pass = wp_effect.passes.at(material_index);
                    for (const auto& bind : wp_pass.bind) {
                        if (fbo_map.count(bind.name) == 0) continue;
                        if (material_source.textures.size() <= static_cast<usize>(bind.index)) {
                            material_source.textures.resize(static_cast<usize>(bind.index) + 1);
                        }
                        material_source.textures[static_cast<usize>(bind.index)] =
                            fbo_map.at(bind.name);
                        if (img_effect->IsDeclaredFbo(fbo_map.at(bind.name))) {
                            fbo_texture_slots.push_back(static_cast<usize>(bind.index));
                        }
                    }
                    if (! wp_pass.target.empty() && fbo_map.count(wp_pass.target) != 0) {
                        material_output = fbo_map.at(wp_pass.target);
                        output_is_fbo = img_effect->IsDeclaredFbo(material_output);
                    }
                }
                if (material_source.textures.empty()) material_source.textures.resize(1);
                if (material_source.textures[0].empty()) material_source.textures[0] = in_rt;

                auto spEffectNode = std::make_shared<SceneNode>();
                // Same phase contract as image effect passes: no nodeOwners registration, the
                // node id back-references the owning layer, and the name marks the pass.
                spEffectNode->ID() = text_obj.id;
                spEffectNode->SetName(text_obj.name + "::__hanabi_effect_pass_" +
                                      std::to_string(effect_index) + "_" +
                                      std::to_string(material_index));
                WPShaderInfo effect_shader_info;
                effect_shader_info.baseConstSvs = context.global_base_uniforms;
                effect_shader_info.baseConstSvs["g_EffectTextureProjectionMatrix"] =
                    ShaderValue::fromMatrix(Eigen::Matrix4f::Identity());
                effect_shader_info.baseConstSvs["g_EffectTextureProjectionMatrixInverse"] =
                    ShaderValue::fromMatrix(Eigen::Matrix4f::Identity());

                SceneMaterial     effect_material;
                WPShaderValueData effect_node_data;
                if (! LoadMaterial(*context.vfs,
                                   material_source,
                                   context.scene.get(),
                                   &effect_material,
                                   &effect_node_data,
                                   context.user_properties,
                                   &effect_shader_info)) {
                    effect_materials_ok = false;
                    break;
                }
                LoadConstvalue(effect_material, material_source, effect_shader_info);
                LoadUserShaderValue(
                    effect_material, material_source, effect_shader_info, context.user_properties);

                // Text effect passes can receive a new bridge quad whenever the shaped text bounds
                // change, for example on a minute rollover from "12:47" to "12:48". Treating these
                // effect meshes as dynamic from graph construction keeps the already-compiled
                // CustomShaderPass hot and lets the renderer upload the changed quad through the
                // same dynamic-buffer path used by particle-like geometry, instead of destroying
                // and rebuilding the shader pass for every text size change.
                auto spMesh                             = std::make_shared<SceneMesh>(true);
                ApplyEffectWriterTransformContract(
                    context,
                    BuildTextEffectMaterialContract(text_obj, *imgEffectLayer),
                    effect_node_data);
                effect_node_data.text_color_owner = spTextNode.get();
                const auto authored_textures = effect_material.textures;
                spMesh->AddMaterial(std::move(effect_material));
                spEffectNode->AddMesh(spMesh);
                RegisterUserShaderValueBindings(context,
                                                material_source,
                                                effect_shader_info,
                                                spEffectNode.get(),
                                                text_obj.id,
                                                text_obj.name);
                // Text layers build their effect materials through this separate bridge path rather
                // than the image-layer effect parser. Register constant-shader scripts here as well
                // so media-driven opacity fades on dynamic song-title/artist text receive playback
                // events and can reveal the updated text layer over the authored placeholder layer.
                RegisterConstantShaderValueBindings(context,
                                                    material_source,
                                                    effect_shader_info,
                                                    spEffectNode.get(),
                                                    text_obj.id,
                                                    text_obj.name,
                                                    wp_effect.id,
                                                    effect_index,
                                                    material_index);
                context.shader_updater->SetNodeData(spEffectNode.get(), effect_node_data);
                // Text's bridge builds its own retained material list. Mark the last material
                // here as well so final publication selects the text owner's translucent blend,
                // while earlier private materials keep their authored raster state. The marker
                // belongs to material order, not to a trailing command or the current text size.
                img_effect->nodes.push_back({ .authored_output = material_output,
                                              .output = material_output,
                                              .authored_textures = authored_textures,
                                              .fbo_texture_slots = std::move(fbo_texture_slots),
                                              .output_is_fbo = output_is_fbo,
                                              .sceneNode = spEffectNode,
                                              .advances_composition =
                                                  material_index < wp_effect.passes.size() &&
                                                  wp_effect.passes[material_index].compose,
                                              .is_final_material =
                                                  material_index + 1 == wp_effect.materials.size() });
            }

            if (effect_materials_ok) {
                img_effect->SetLocalVisible(effect_initial_visible);
                if (! wp_effect.visible_json.is_null()) {
                    LOG_INFO("SceneEffectVisibilityResolve: layer=%d effect-id=%d effect-index=%d "
                             "name='%s' authored=%s initial=%s runtime=%s",
                             text_obj.id,
                             wp_effect.id,
                             effect_index,
                             wp_effect.name.c_str(),
                             wp_effect.visible ? "true" : "false",
                             effect_initial_visible ? "true" : "false",
                             effect_runtime_visibility ? "true" : "false");
                }
                imgEffectLayer->AddEffect(img_effect);
                img_effect->QueueSetupClears(scene);
            }
        }

        // Text uses the same final-pass selection as images. A normal effect publishes the
        // shaped card with its object transform; framebuffer color blending retains the separate
        // blend stage, and dependency sources remain sampleable by their consuming layers.
        if (scene.IsLayerOffscreenDependencySource(text_obj.id)) {
            imgEffectLayer->SetFinalOutputCapability(FinalOutputCapability::PrivateDependency);
        } else if (render_contract.uses_shader_color_blend_bridge ||
                   render_contract.uses_path_deformation_bridge) {
            imgEffectLayer->SetFinalOutputCapability(FinalOutputCapability::PrivateThenPublish);
        } else {
            imgEffectLayer->SetFinalOutputCapability(FinalOutputCapability::SceneAuthoredWriter);
        }
        if (render_contract.uses_path_deformation_bridge) imgEffectLayer->SyncResolvedOutputMesh();
        LOG_INFO("SceneTextEffectOutputCapability: layer=%d name='%s' capability=%.*s "
                 "dependency=%s",
                 text_obj.id,
                 text_obj.name.c_str(),
                 static_cast<int>(FinalOutputCapabilityName(
                     imgEffectLayer->DeclaredFinalOutputCapability()).size()),
                 FinalOutputCapabilityName(
                     imgEffectLayer->DeclaredFinalOutputCapability()).data(),
                 scene.IsLayerOffscreenDependencySource(text_obj.id) ? "true" : "false");
    }

    if (LayerUsesRoutedParent(text_obj.parent, text_obj.attachment)) {
        ConfigureInheritedParentBinding(context, text_obj.parent, svData);
        context.scene->sceneGraph->AppendChild(spTextNode);
    } else {
        AttachNodeToScene(context, spTextNode, text_obj.parent, text_obj.name);
    }

    context.object_nodes[text_obj.id] = spTextNode;
    context.scene->AddLayerRuntimeNode(text_obj.id, spTextNode.get());
    context.shader_updater->SetNodeData(spTextNode.get(), svData);

    context.scene->SetTextLayerState(text_obj.id,
                                     TextLayerRuntimeState {
                                         .object            = text_obj,
                                         .primitive         = primitive,
                                         .render_contract   = render_contract,
                                         .applied_alignment = ResolveTextLayerSceneAlignment(text_obj),
                                     });
    if (has_effect) {
        context.scene->EnsureSceneObject(text_obj.id).SetResourceSetupCallback(
            RefreshTextLayerResources);
    }

    ApplyTextLayerNodePlacement(spTextNode.get(),
                                *context.scene->FindTextLayerState(text_obj.id),
                                text_obj.origin);

    RegisterLayerSceneState(
        context, text_obj.id, text_obj.parent, text_obj.attachment, text_obj.visible);
    context.scene->ApplyLayerVisibility(text_obj.id);
}

void ParseLightObj(ParseContext& context, wpscene::WPLightObject& light_obj) {
    auto node = std::make_shared<SceneNode>(Vector3f(light_obj.origin.data()),
                                            Vector3f(light_obj.scale.data()),
                                            Vector3f(light_obj.angles.data()),
                                            light_obj.name);
    node->ID() = light_obj.id;
    LOG_INFO("SceneLightParsed: layer=%d name='%s' type='%s' radius=%.3f intensity=%.3f",
             light_obj.id,
             light_obj.name.c_str(),
             light_obj.light.c_str(),
             light_obj.radius,
             light_obj.intensity);

    context.scene->lights.emplace_back(std::make_unique<SceneLight>(
        Vector3f(light_obj.color.data()), light_obj.radius, light_obj.intensity));

    auto& light = *(context.scene->lights.back());
    // Workshop scene.pkg and editor assets write prefixed tokens (lpoint/lspot/
    // ldirectional/ltube). Unpacked defaultprojects and older scene.json keep the
    // unprefixed names. Accept both.
    if (light_obj.light == "lpoint" || light_obj.light == "point") {
        light.setType(SceneLightType::Point);
    } else if (light_obj.light == "lspot" || light_obj.light == "spot") {
        light.setType(SceneLightType::Spot);
    } else if (light_obj.light == "ldirectional" || light_obj.light == "directional") {
        // Keep the layer available to scripts even when it has no entry
        // in the material's directional array or cascade atlas.
        const bool assigned = context.next_directional_slot < context.scene->lighting.directional;
        if (assigned) ++context.next_directional_slot;
        light.setType(assigned ? SceneLightType::Directional : SceneLightType::Other);
    } else if (light_obj.light == "ltube" || light_obj.light == "tube") {
        light.setType(SceneLightType::Tube);
    } else {
        light.setType(SceneLightType::Other);
    }
    light.setCastVolumetrics(light_obj.castvolumetrics);
    light.setDensity(light_obj.density);
    light.setVolumetricsExponent(light_obj.volumetricsexponent);
    light.setInnerCone(light_obj.innercone);
    light.setOuterCone(light_obj.outercone);
    light.setCastsShadows(light_obj.castshadows);
    light.setExponent(light_obj.exponent);
    light.setCascadeDistances(light_obj.cascadedistance0, light_obj.cascadedistance1,
                              light_obj.cascadedistance2);
    if (light_obj.usecookie && ! light_obj.cookie.empty()) {
        light.setCookie(light_obj.cookie);
    }
    context.scene->AddLayerRuntimeLight(light_obj.id, &light);
    light.setNode(node);

    if (LayerUsesRoutedParent(light_obj.parent, {})) {
        // A parented light composes the authored ancestor chain exactly like parented image and
        // model layers; its shader-facing world transform is published per frame from the routed
        // resolution. Physically nesting it would only apply the immediate parent's local
        // transform because group ancestors are root-owned routed layers.
        WPShaderValueData light_data;
        ConfigureInheritedParentBinding(context, light_obj.parent, light_data);
        context.scene->sceneGraph->AppendChild(node);
        context.shader_updater->SetNodeData(node.get(), light_data);
    } else {
        AttachNodeToScene(context, node, light_obj.parent, light_obj.name);
    }
    context.object_nodes[light_obj.id] = node;
    context.scene->AddLayerRuntimeNode(light_obj.id, node.get());
    RegisterLayerSceneState(context, light_obj.id, light_obj.parent, {}, light_obj.visible);
    context.scene->ApplyLayerVisibility(light_obj.id);
}

void ParseEmptyObj(ParseContext& context, WPEmptyObject& empty_obj) {
    // 2D camera layers are authored around the centered canvas view, so their node gains the
    // canvas half-size. Perspective scenes keep the authored origin verbatim: the camera layer's
    // world translation is the eye position of the scene view.
    const auto node_origin =
        empty_obj.is_camera_layer && context.scene->cameraOrthographic
            ? context.scene->ResolveCameraLayerNodeTranslation(empty_obj.origin)
            : Vector3f(empty_obj.origin.data());
    auto node  = std::make_shared<SceneNode>(node_origin,
                                             Vector3f(empty_obj.scale.data()),
                                             Vector3f(empty_obj.angles.data()),
                                             empty_obj.name);
    node->ID() = empty_obj.id;

    WPShaderValueData svData;
    svData.parallaxDepth = empty_obj.parallaxDepth;

    ConfigureBoneAttachment(context,
                            empty_obj.parent,
                            empty_obj.attachment,
                            "object",
                            empty_obj.name,
                            svData);

    if (LayerUsesRoutedParent(empty_obj.parent, empty_obj.attachment)) {
        ConfigureInheritedParentBinding(context, empty_obj.parent, svData);
        context.scene->sceneGraph->AppendChild(node);
    } else {
        AttachNodeToScene(context, node, empty_obj.parent, empty_obj.name);
    }
    context.object_nodes[empty_obj.id] = node;
    context.scene->AddLayerRuntimeNode(empty_obj.id, node.get());
    context.shader_updater->SetNodeData(node.get(), svData);
    RegisterLayerSceneState(
        context, empty_obj.id, empty_obj.parent, empty_obj.attachment, empty_obj.visible);
    context.scene->ApplyLayerVisibility(empty_obj.id);

    if (empty_obj.is_camera_layer) {
        Scene::CameraLayerRuntimeState camera_layer;
        // Wallpaper Engine writes "default" for the normal scene camera. Hanabi's matching
        // orthographic camera is named "global", so normalize the authored token once and keep
        // the rest of the runtime path name-based for future camera targets.
        camera_layer.camera_name =
            empty_obj.camera_name.empty() || empty_obj.camera_name == "default"
                ? "global"
                : empty_obj.camera_name;
        camera_layer.node                    = node;
        camera_layer.origin                  = empty_obj.origin;
        camera_layer.angles                  = empty_obj.angles;
        camera_layer.zoom                    = empty_obj.zoom;
        camera_layer.fov                     = empty_obj.fov;
        const bool first_camera_registration =
            context.scene->FindCameraLayerState(empty_obj.id) == nullptr;
        context.scene->SetCameraLayerState(empty_obj.id, camera_layer);
        if (first_camera_registration) context.scene->cameraLayerOrder.push_back(empty_obj.id);
        context.scene->UpdateActiveCameraLayer();

        size_t camera_path_count = 0;
        if (! empty_obj.camera_path.empty()) {
            nlohmann::json    path_json;
            const std::string asset_path = "/assets/" + empty_obj.camera_path;
            if (context.vfs != nullptr && context.vfs->Contains(asset_path) &&
                PARSE_JSON(fs::GetFileContent(*context.vfs, asset_path), path_json) &&
                path_json.contains("paths") && path_json.at("paths").is_array()) {
                camera_path_count = path_json.at("paths").size();
            }
        }
        LOG_INFO("SceneCameraLayerParsed: id=%d name='%s' camera='%s' origin=[%.3f, %.3f, %.3f] "
                 "zoom=%.3f fov=%.3f visible=%s path='%s' path-count=%zu",
                 empty_obj.id,
                 empty_obj.name.c_str(),
                 camera_layer.camera_name.c_str(),
                 empty_obj.origin[0],
                 empty_obj.origin[1],
                 empty_obj.origin[2],
                 empty_obj.zoom,
                 empty_obj.fov,
                 context.scene->IsLayerVisible(empty_obj.id) ? "true" : "false",
                 empty_obj.camera_path.c_str(),
                 camera_path_count);
    }
}

void PrepareShapeEffectMaterials(WPShapeObject& shape_obj) {
    // Shape chooses its program after authored material input is fully resolved, and before
    // shader metadata or executable selection. Apply DIRECTDRAW to that final typed material,
    // including an authored zero, so later loading preserves the owner decision without
    // treating it as another JSON overlay. Command entries never own a material here.
    for (auto& effect : shape_obj.effects) {
        for (usize pass_index = 0; pass_index < effect.materials.size(); ++pass_index) {
            auto& combos = effect.materials[pass_index].combos;
            const auto authored = combos.find("DIRECTDRAW");
            LOG_INFO("SceneShapeMaterialPreparation: layer=%d effect-id=%d pass=%zu "
                     "authored-directdraw=%s authored-value=%d final-directdraw=1",
                     shape_obj.id,
                     effect.id,
                     pass_index,
                     authored != combos.end() ? "present" : "absent",
                     authored != combos.end() ? authored->second : 0);
            combos["DIRECTDRAW"] = 1;
        }
    }
}


std::array<float, 2> ResolveImplicitDirectDrawShapeVisualSize(const ParseContext& context) {
    // The default card uses scene ortho height for both axes, including portrait canvases;
    // choosing the shorter edge changes the shape's visible extent.
    const float scene_height = static_cast<float>(context.ortho_h);
    return { scene_height, scene_height };
}

struct DirectDrawShapeMetrics {
    std::array<float, 2> visual_size { 1.0f, 1.0f };
    std::array<float, 2> effect_source_size { 0.0f, 0.0f };
    const char*          visual_policy { "authored-size" };
    const char*          effect_source_policy { "layer-size" };
};

// Shape effect chains run in a destination target that is half the canvas in each dimension
// (integer halves), independent of the shape's own card size. The value is already a pixel
// extent, so it bypasses perspective density scaling; the destination intern applies the common
// minimum-extent clamp.
std::array<float, 2> ResolveDirectDrawShapeEffectTargetSize(const ParseContext& context) {
    const auto extent = ResolveShapeDestinationExtent({ context.ortho_w, context.ortho_h });
    return { static_cast<float>(extent[0]), static_cast<float>(extent[1]) };
}

DirectDrawShapeMetrics ResolveDirectDrawShapeMetrics(const ParseContext& context,
                                                     const WPShapeObject& shape_obj) {
    DirectDrawShapeMetrics metrics;
    // Shapes keep two separate size contracts. The intermediate effect buffers are always the
    // fixed half-canvas shape destination, whether or not the shape carries an authored size;
    // the authored size (or the implicit canvas-height square) only shapes the visible card. This
    // preserves world transforms without forcing the layer through the fullscreen postprocess
    // path.
    metrics.effect_source_size                 = ResolveDirectDrawShapeEffectTargetSize(context);
    metrics.effect_source_policy               = "half-canvas";
    if (shape_obj.has_size) {
        metrics.visual_size = shape_obj.size;
    } else {
        metrics.visual_size   = ResolveImplicitDirectDrawShapeVisualSize(context);
        metrics.visual_policy = "implicit-canvas-height";
    }

    return metrics;
}

void ParseShapeObj(ParseContext& context, WPShapeObject& shape_obj) {
    // The owner is a transform/script identity, not an image source. Materialize it once for
    // both empty and drawable shapes; the effect resource layer below owns the actual draws.
    WPEmptyObject transform;
    transform.id = shape_obj.id;
    transform.name = shape_obj.name;
    transform.origin = shape_obj.origin;
    transform.scale = shape_obj.scale;
    transform.angles = shape_obj.angles;
    transform.parallaxDepth = shape_obj.parallaxDepth;
    transform.parallaxDepthAuthored = shape_obj.parallaxDepthAuthored;
    transform.visible = shape_obj.visible;
    transform.visible_binding = shape_obj.visible_binding;
    transform.parent = shape_obj.parent;
    transform.attachment = shape_obj.attachment;
    ParseEmptyObj(context, transform);

    auto& scene = *context.scene;
    auto& owner = scene.EnsureSceneObject(shape_obj.id);
    const auto metrics = ResolveDirectDrawShapeMetrics(context, shape_obj);
    owner.SetImageRuntimeState(Scene::ImageLayerRuntimeState { .size = metrics.visual_size });
    // Construction/property decoding owns these values even when there is no drawable effect. Do
    // not clamp the stored scalar or manufacture a source material to make the script getter
    // work; property setters copy the owner fields and have no material-update callback. Authored
    // effect controls remain independent below.
    owner.SetModulationState({ shape_obj.color, shape_obj.alpha, shape_obj.brightness });
    LOG_INFO("SceneShapeOwnerState: layer=%d color=[%.6f %.6f %.6f] alpha=%.6f "
             "brightness=%.6f size=[%.3f %.3f] material-controls=independent",
             shape_obj.id, shape_obj.color[0], shape_obj.color[1], shape_obj.color[2],
             shape_obj.alpha, shape_obj.brightness, metrics.visual_size[0], metrics.visual_size[1]);

    if (shape_obj.effects.empty()) {
        LOG_INFO("SceneShapeEmpty: id=%d name='%s' shape='%s' effects=0",
                 shape_obj.id, shape_obj.name.c_str(), shape_obj.shape.c_str());
        return;
    }

    PrepareShapeEffectMaterials(shape_obj);
    const auto target_width =
        ClampDestinationRenderTargetExtent(static_cast<int32_t>(metrics.effect_source_size[0]));
    const auto target_height =
        ClampDestinationRenderTargetExtent(static_cast<int32_t>(metrics.effect_source_size[1]));
    const bool private_destination = scene.IsLayerOffscreenDependencySource(shape_obj.id);
    const SceneRenderTarget destination {
        .width = target_width,
        .height = target_height,
        .mapWidth = target_width,
        .mapHeight = target_height,
        .allowReuse = true,
        .sample = DestinationRenderTargetSampler(false, true),
    };
    const auto targets = ResolveSceneDestinationRenderTargets(
        scene, shape_obj.id, shape_obj.parent, private_destination, destination);
    auto layer = std::make_shared<SceneImageEffectLayer>(
        owner, metrics.visual_size[0], metrics.visual_size[1], targets[0], targets[1]);
    owner.SetImageEffectLayer(layer);
    layer->AddRuntimeRenderTargetName(targets[0]);
    layer->AddRuntimeRenderTargetName(targets[1]);
    layer->SetFinalOutputCapability(private_destination ? FinalOutputCapability::PrivateDependency
                                                       : FinalOutputCapability::SceneAuthoredWriter);
    // The common record dispatcher applies shape's additive state only to the retained final
    // material. There is no source image shader or utility-publication material to stand in for
    // this draw.
    layer->SetFinalBlend(BlendMode::Additive);
    owner.SetResourceSetupCallback(RefreshShapeLayerResources);

    // Shape's material loader receives the material resource and its instance override, not an
    // image source's modulation constants. Preserve shader defaults and authored material values
    // instead of baking unrelated owner fields into every effect. This does not introduce a new
    // engine-global color staging operation.
    const EffectWriterTransformContract transform_contract {
        .parallax_depth = shape_obj.parallaxDepth,
        .projection_layer = layer.get(),
    };
    LoadLayerEffects(context, *layer, shape_obj.effects,
                     { static_cast<float>(target_width), static_cast<float>(target_height) },
                     context.global_base_uniforms, transform_contract, std::nullopt);

    // Geometry uses the first retained effect's first material. Selecting the physical last
    // effect for execution must never truncate that list or change this independent setup.
    RebuildShapeLayerGeometry(owner);
    LOG_INFO("SceneShapeDirectDraw: materialize layer=%d name='%s' shape='%s' effects=%zu "
             "retained-effects=%zu visual-size=[%.3f %.3f] visual-policy=%s "
             "effect-source-policy=%s target=%dx%d source-slot=-1 publication=false",
             shape_obj.id, shape_obj.name.c_str(), shape_obj.shape.c_str(),
             shape_obj.effects.size(), layer->EffectCount(), metrics.visual_size[0],
             metrics.visual_size[1], metrics.visual_policy, metrics.effect_source_policy,
             target_width, target_height);
}

template<typename T>
void AddWPObject(std::vector<WPObjectVar>& objs, const nlohmann::json& json_obj, fs::VFS& vfs,
                 const UserPropertyMap* user_properties) {
    T wpobj;
    if (! wpobj.FromJson(json_obj, vfs)) {
        LOG_ERROR("parse scene object failed, name: %s", wpobj.name.c_str());
        return;
    }

    wpobj.visible =
        ResolveObjectVisibility(wpobj.visible, wpobj.visible_binding, user_properties);
    if constexpr (std::is_same_v<T, wpscene::WPImageObject>) {
        // This image parse log intentionally mirrors the runtime geometry fields that decide
        // whether utility layers become drawable. It makes project-layer regressions visible in
        // run logs before the render graph has a chance to create a framebuffer feedback pass.
        LOG_INFO("SceneObjectParsed: source=scene-load kind=image id=%d name='%s' "
                 "origin=[%.3f, %.3f, %.3f] size=[%.3f, %.3f] fullscreen=%s autosize=%s "
                 "projectlayer=%s image='%s' effects=%zu",
                 wpobj.id,
                 wpobj.name.c_str(),
                 wpobj.origin[0],
                 wpobj.origin[1],
                 wpobj.origin[2],
                 wpobj.size[0],
                 wpobj.size[1],
                 wpobj.fullscreen ? "true" : "false",
                 wpobj.autosize ? "true" : "false",
                 wpobj.projectlayer ? "true" : "false",
                 wpobj.image.c_str(),
                 wpobj.effects.size());
    } else if constexpr (std::is_same_v<T, WPShapeObject>) {
        // Shape/direct-draw layers do not carry an image model, so this parser log is the only
        // early proof that the layer was classified as drawable effect content rather than as a
        // transform-only empty object.
        LOG_INFO("SceneObjectParsed: source=scene-load kind=shape id=%d name='%s' "
                 "origin=[%.3f, %.3f, %.3f] size=[%.3f, %.3f] has-size=%s shape='%s' effects=%zu",
                 wpobj.id,
                 wpobj.name.c_str(),
                 wpobj.origin[0],
                 wpobj.origin[1],
                 wpobj.origin[2],
                 wpobj.size[0],
                 wpobj.size[1],
                 wpobj.has_size ? "true" : "false",
                 wpobj.shape.c_str(),
                 wpobj.effects.size());
    } else if constexpr (std::is_same_v<T, WPModelObject>) {
        // Model objects are intentionally logged before materialization because a missing model
        // parse would otherwise look like an empty scene: the object has no image/particle/text
        // discriminator, so this line proves the 3D-specific dispatch path claimed it.
        LOG_INFO("SceneObjectParsed: source=scene-load kind=model id=%d name='%s' model='%s' "
                 "origin=[%.3f, %.3f, %.3f] reflected=%s skin=%d",
                 wpobj.id,
                 wpobj.name.c_str(),
                 wpobj.model.c_str(),
                 wpobj.origin[0],
                 wpobj.origin[1],
                 wpobj.origin[2],
                 wpobj.reflected ? "true" : "false",
                 wpobj.skin);
    }
    objs.push_back(wpobj);
}

std::optional<int32_t> GetObjectId(const WPObjectVar& obj) {
    return std::visit(
        visitor::overload {
            [](const auto& value) -> std::optional<int32_t> {
                return value.id;
            },
        },
        obj);
}

std::string GetObjectName(const WPObjectVar& obj) {
    return std::visit(
        [](const auto& value) {
            return value.name;
        },
        obj);
}

// Registers authored identity and ancestry before materialization. A composition's resource
// requirements include its authored children, including children appearing later in scene order.
// A hidden ancestor may follow its children in scene order. Register the
// initial local visibility with each parent link before allocating resources.
template <typename ValueT>
void FillSceneObjectIdentityFor(Scene& scene, const ValueT& value) {
    if (value.id == 0) return;
    auto& object = scene.EnsureSceneObject(value.id);
    object.SetName(value.name);
    if constexpr (requires { value.visible; }) object.SetLocalVisible(value.visible);
    if constexpr (std::is_same_v<ValueT, wpscene::WPSoundObject>) {
        object.SetKind(SceneObjectKind::Sound);
        return;
    } else {
        object.SetAuthoredTransform(value.origin, value.scale, value.angles);
        if constexpr (requires { value.reflected; }) {
            object.SetReflected(value.reflected);
        }
        if constexpr (std::is_same_v<ValueT, wpscene::WPLightObject>) {
            scene.SetLayerParentBinding(value.id, value.parent, {});
        } else {
            scene.SetLayerParentBinding(value.id, value.parent, value.attachment);
        }
        if constexpr (std::is_same_v<ValueT, wpscene::WPImageObject>) {
            object.SetKind(SceneObjectKind::Image);
            object.SetEffectCount(static_cast<int32_t>(value.effects.size()));
            object.SetPassthrough(value.config.passthrough);
        } else if constexpr (std::is_same_v<ValueT, wpscene::WPParticleObject>) {
            object.SetKind(SceneObjectKind::Particle);
        } else if constexpr (std::is_same_v<ValueT, wpscene::WPTextObject>) {
            object.SetKind(SceneObjectKind::Text);
            object.SetEffectCount(static_cast<int32_t>(value.effects.size()));
        } else if constexpr (std::is_same_v<ValueT, wpscene::WPLightObject>) {
            object.SetKind(SceneObjectKind::Light);
        } else if constexpr (std::is_same_v<ValueT, WPModelObject>) {
            object.SetKind(SceneObjectKind::Model);
        } else if constexpr (std::is_same_v<ValueT, WPShapeObject>) {
            object.SetKind(SceneObjectKind::Shape);
            object.SetEffectCount(static_cast<int32_t>(value.effects.size()));
        } else if constexpr (std::is_same_v<ValueT, WPEmptyObject>) {
            object.SetKind(value.is_camera_layer ? SceneObjectKind::Camera
                                                 : SceneObjectKind::Empty);
        }
    }
}

void FillSceneObjectIdentity(Scene& scene, const WPObjectVar& obj) {
    std::visit(
        [&scene](const auto& value) {
            FillSceneObjectIdentityFor(scene, value);
        },
        obj);
}

bool InitDynamicParseContext(ParseContext& context, Scene& scene,
                             const UserPropertyMap* user_properties) {
    if (scene.shaderValueUpdater == nullptr || scene.vfs == nullptr) return false;

    auto* shader_updater = dynamic_cast<WPShaderValueUpdater*>(scene.shaderValueUpdater.get());
    if (shader_updater == nullptr) return false;

    context.scene           = std::shared_ptr<Scene>(&scene, [](Scene*) {
    });
    context.shader_updater  = shader_updater;
    context.vfs             = scene.vfs.get();
    context.user_properties = user_properties;
    context.ortho_w         = scene.ortho[0];
    context.ortho_h         = scene.ortho[1];
    PopulateGlobalBaseUniforms(context, scene);

    auto effect_it      = scene.cameras.find("effect");
    auto global_it      = scene.cameras.find("global");
    auto perspective_it = scene.cameras.find("global_perspective");
    if (effect_it != scene.cameras.end())
        context.effect_camera_node = effect_it->second->GetAttachedNode();
    if (global_it != scene.cameras.end())
        context.global_camera_node = global_it->second->GetAttachedNode();
    if (perspective_it != scene.cameras.end()) {
        context.global_perspective_camera_node = perspective_it->second->GetAttachedNode();
    }

    std::unordered_map<SceneNode*, std::shared_ptr<SceneNode>> shared_nodes;
    CollectSceneNodeRefs(scene.sceneGraph, shared_nodes);
    for (const auto& [layer_id, object] : scene.sceneObjects) {
        if (object == nullptr || ! object->HasLayerNodeSlot()) continue;
        // A registered slot may hold a null handle; downstream lookups tolerate that exactly like
        // the former map's null entries did.
        SceneNode* node    = object->LayerNode();
        auto       node_it = shared_nodes.find(node);
        if (node_it != shared_nodes.end()) {
            context.object_nodes[layer_id] = node_it->second;
        }

        if (const auto* node_data = shader_updater->GetNodeData(node);
            node_data != nullptr && node_data->puppet_layer.Puppet() != nullptr) {
            context.object_puppets[layer_id] = node_data->puppet_layer.Puppet();
        }
    }
    return true;
}

bool ParseDynamicSceneObject(ParseContext& context, const nlohmann::json& object_json,
                             const UserPropertyMap* user_properties, int32_t* out_layer_id) {
    const auto resolve_visibility = [&](auto& object) {
        object.visible =
            ResolveObjectVisibility(object.visible, object.visible_binding, user_properties);
    };

    if ((object_json.contains("image") && !object_json.at("image").is_null()) ||
        (object_json.contains("sprite") && object_json.at("sprite").is_string())) {
        wpscene::WPImageObject object;
        if (! object.FromJson(object_json, *context.vfs)) return false;
        resolve_visibility(object);

        FillSceneObjectIdentityFor(*context.scene, object);
        LoadPathDeformation(context, object_json);
        ParseImageObj(context, object);
        context.scene->SetLayerLocalVisibility(object.id, object.visible);
        context.scene->ApplyLayerVisibility(object.id);
        if (out_layer_id) *out_layer_id = object.id;
        return context.object_nodes.count(object.id) != 0;
    }

    if (object_json.contains("particle") && ! object_json.at("particle").is_null()) {
        wpscene::WPParticleObject object;
        if (! object.FromJson(object_json, *context.vfs)) return false;
        resolve_visibility(object);
        FillSceneObjectIdentityFor(*context.scene, object);
        ParseParticleObj(context, object);
        context.scene->SetLayerLocalVisibility(object.id, object.visible);
        context.scene->ApplyLayerVisibility(object.id);
        if (out_layer_id) *out_layer_id = object.id;
        return context.object_nodes.count(object.id) != 0;
    }

    if (object_json.contains("light") && ! object_json.at("light").is_null()) {
        wpscene::WPLightObject object;
        if (! object.FromJson(object_json, *context.vfs)) return false;
        resolve_visibility(object);
        FillSceneObjectIdentityFor(*context.scene, object);
        ParseLightObj(context, object);
        context.scene->SetLayerLocalVisibility(object.id, object.visible);
        context.scene->ApplyLayerVisibility(object.id);
        if (out_layer_id) *out_layer_id = object.id;
        return context.object_nodes.count(object.id) != 0;
    }

    if (object_json.contains("sound") && ! object_json.at("sound").is_null()) {
        wpscene::WPSoundObject object;
        if (! object.FromJson(object_json, *context.vfs)) return false;
        resolve_visibility(object);
        if (context.scene->soundManager == nullptr) return false;
        const auto sound_handle =
            WPSoundParser::Parse(object, *context.vfs, *context.scene->soundManager,
                                 context.scene->soundPlayback);
        if (sound_handle == 0) return false;
        FillSceneObjectIdentityFor(*context.scene, object);
        context.scene->SetLayerSoundHandle(object.id, sound_handle);
        if (out_layer_id) *out_layer_id = object.id;
        return true;
    }

    if (object_json.contains("text") && ! object_json.at("text").is_null()) {
        wpscene::WPTextObject object;
        if (! object.FromJson(object_json, *context.vfs)) return false;
        resolve_visibility(object);
        FillSceneObjectIdentityFor(*context.scene, object);
        LoadPathDeformation(context, object_json);
        ParseTextObj(context, object);
        context.scene->SetLayerLocalVisibility(object.id, object.visible);
        context.scene->ApplyLayerVisibility(object.id);
        if (out_layer_id) *out_layer_id = object.id;
        return context.object_nodes.count(object.id) != 0;
    }

    if (object_json.contains("model") && ! object_json.at("model").is_null()) {
        WPModelObject object;
        if (! object.FromJson(object_json, *context.vfs)) return false;
        if (object.model_token != 0 && ! context.scene->modelData.Find(object.model_token)) {
            LOG_ERROR("ModelObjectParse: invalid generated model token=%u", object.model_token);
            return false;
        }
        resolve_visibility(object);
        FillSceneObjectIdentityFor(*context.scene, object);
        ParseModelObj(context, object);
        context.scene->SetLayerLocalVisibility(object.id, object.visible);
        context.scene->ApplyLayerVisibility(object.id);
        if (out_layer_id) *out_layer_id = object.id;
        return context.object_nodes.count(object.id) != 0;
    }

    if (object_json.contains("shape") && object_json.at("shape").is_string()) {
        // Runtime creation uses the ordinary shape parser so the canonical owner, retained
        // effects and resource-setup callback exist before property scripts are registered.
        // Subsequent size writes and child-boundary setup then share the same owner state and
        // geometry lifecycle as shapes materialized during initial scene loading.
        WPShapeObject object;
        if (! object.FromJson(object_json, *context.vfs)) return false;
        resolve_visibility(object);
        FillSceneObjectIdentityFor(*context.scene, object);
        ParseShapeObj(context, object);
        context.scene->SetLayerLocalVisibility(object.id, object.visible);
        context.scene->ApplyLayerVisibility(object.id);
        if (out_layer_id) *out_layer_id = object.id;
        return context.object_nodes.count(object.id) != 0;
    }

    WPEmptyObject object;
    if (! object.FromJson(object_json, *context.vfs)) return false;
    resolve_visibility(object);
    FillSceneObjectIdentityFor(*context.scene, object);
    LoadMotionPath(context, object_json);
    ParseEmptyObj(context, object);
    context.scene->SetLayerLocalVisibility(object.id, object.visible);
    context.scene->ApplyLayerVisibility(object.id);
    if (out_layer_id) *out_layer_id = object.id;
    return context.object_nodes.count(object.id) != 0;
}
} // namespace


bool wallpaper::RefreshGeneratedSceneModelLayer(Scene& scene, int32_t layer_id,
                                                const UserPropertyMap* user_properties) {
    auto& owner = *scene.FindSceneObject(layer_id);
    ParseContext context {};
    if (! InitDynamicParseContext(context, scene, user_properties)) return false;
    RefreshModelObj(context, owner);
    return true;
}

bool wallpaper::CreateDynamicSceneLayer(
    Scene& scene, const nlohmann::json& object_json, const UserPropertyMap* user_properties,
    std::vector<WPSceneScriptRegistration>* out_binding_registrations,
    std::vector<WPSceneScriptRegistration>* out_script_registrations,
    std::vector<WPSceneScriptRegistration>* out_property_animation_registrations,
    std::string* out_initial_config_json, int32_t* out_layer_id) {
    if (! object_json.is_object()) return false;

    ParseContext context {};
    if (! InitDynamicParseContext(context, scene, user_properties)) return false;

    nlohmann::json normalized_object_json = object_json;
    int32_t        layer_id               = 0;
    GET_JSON_NAME_VALUE_NOWARN(normalized_object_json, "id", layer_id);
    if (layer_id <= 0 || scene.FindSceneObject(layer_id) != nullptr) {
        layer_id                     = AllocateDynamicLayerId(scene);
        normalized_object_json["id"] = layer_id;
    }

    // Material parsing registers its own user values, timelines and scripts before the owner's
    // property scan. Capture the full creation range here so the host receives every descriptor
    // produced by materialization, including effect passes and model chunks.
    const auto binding_start            = scene.bindingRegistrations.size();
    const auto property_animation_start = scene.propertyAnimationRegistrations.size();
    const auto script_start             = scene.scriptRegistrations.size();
    if (! ParseDynamicSceneObject(context, normalized_object_json, user_properties, &layer_id)) {
        // The owner record and material callbacks are allocated before the first
        // drawable is published. Failed construction must leave the id available
        // for a later createLayer call when its dependencies have been supplied.
        scene.bindingRegistrations.resize(binding_start);
        scene.propertyAnimationRegistrations.resize(property_animation_start);
        scene.scriptRegistrations.resize(script_start);
        scene.DestroySceneObject(layer_id);
        return false;
    }
    CompleteImageSourceMappings(context);

    auto       node_it = context.object_nodes.find(layer_id);
    SceneNode* layer_node =
        node_it != context.object_nodes.end() && node_it->second ? node_it->second.get() : nullptr;
    const bool has_sound_runtime = scene.GetLayerSoundHandle(layer_id).has_value();
    if (layer_node == nullptr && ! has_sound_runtime) return false;

    scene.layerOrder.push_back(layer_id);
    scene.SetLayerNode(layer_id, layer_node);
    scene.SetLayerInitialConfigJson(layer_id, normalized_object_json.dump());
    RegisterSceneScriptsForObject(context, normalized_object_json);
    std::string layer_name = layer_node != nullptr
                                 ? layer_node->Name()
                                 : normalized_object_json.value("name", std::string {});
    if (! layer_name.empty()) {
        scene.layerNameToId.emplace(layer_name, layer_id);
    }

    if (out_binding_registrations != nullptr) {
        out_binding_registrations->assign(scene.bindingRegistrations.begin() + binding_start,
                                          scene.bindingRegistrations.end());
    }
    if (out_property_animation_registrations != nullptr) {
        out_property_animation_registrations->assign(scene.propertyAnimationRegistrations.begin() +
                                                         property_animation_start,
                                                     scene.propertyAnimationRegistrations.end());
    }
    if (out_script_registrations != nullptr) {
        out_script_registrations->assign(scene.scriptRegistrations.begin() + script_start,
                                         scene.scriptRegistrations.end());
    }
    if (out_initial_config_json != nullptr) {
        // The record was stored just above, so the pointer is always valid here.
        *out_initial_config_json = *scene.GetLayerInitialConfigJson(layer_id);
    }
    if (out_layer_id != nullptr) {
        *out_layer_id = layer_id;
    }
    return true;
}

std::shared_ptr<Scene> WPSceneParser::Parse(std::string_view scene_id, const std::string& buf,
                                            fs::VFS& vfs, audio::SoundManager& sm,
                                            const UserPropertyMap* user_properties,
                                            RenderOptions options) {
    nlohmann::json json;
    if (! PARSE_JSON(buf, json)) return nullptr;

    ScopedJsonUserProperties json_user_scope(user_properties);

    wpscene::WPScene sc;
    if (! sc.FromJson(json)) return nullptr;
    auto objects = json.find("objects");
    if (objects == json.end() || ! objects->is_array()) {
        LOG_ERROR("Scene requires an objects array");
        return nullptr;
    }

    ParseContext context {};
    context.user_properties = user_properties;

    std::vector<WPObjectVar>                 wp_objs;
    std::unordered_map<int32_t, std::string> initial_layer_config_json_by_id;
    std::unordered_set<int32_t>              dependency_source_ids;

    for (auto& obj : *objects) {
        if (obj.contains("dependencies") && obj.at("dependencies").is_array()) {
            for (const auto& dependency : obj.at("dependencies")) {
                int32_t dependency_id = 0;
                GET_JSON_VALUE_NOWARN(dependency, dependency_id);
                if (dependency_id != 0) dependency_source_ids.insert(dependency_id);
            }
        }
    }

    bool has_3d_models = false;
    for (auto& obj : *objects) {
        int32_t     object_id = 0;
        GET_JSON_NAME_VALUE_NOWARN(obj, "id", object_id);

        // MSAA enablement: any non-null objects[].model counts, including hidden layers. An
        // image path of models/foo.json does not.
        if (obj.contains("model") && ! obj.at("model").is_null()) {
            has_3d_models = true;
        }

        if (object_id != 0) {
            // Keep the exact authored JSON for originalOrigin and dynamic script queries. Object
            // visibility never changes membership in the authored list, so every id below also
            // receives a concrete SceneObject.
            initial_layer_config_json_by_id[object_id] = obj.dump();
        }

        if ((obj.contains("image") && !obj.at("image").is_null()) ||
            (obj.contains("sprite") && obj.at("sprite").is_string())) {
            AddWPObject<wpscene::WPImageObject>(wp_objs, obj, vfs, user_properties);
        } else if (obj.contains("particle") && ! obj.at("particle").is_null()) {
            AddWPObject<wpscene::WPParticleObject>(wp_objs, obj, vfs, user_properties);
        } else if (obj.contains("sound") && ! obj.at("sound").is_null()) {
            AddWPObject<wpscene::WPSoundObject>(wp_objs, obj, vfs, user_properties);
        } else if (obj.contains("light") && ! obj.at("light").is_null()) {
            AddWPObject<wpscene::WPLightObject>(wp_objs, obj, vfs, user_properties);
        } else if (obj.contains("text") && ! obj.at("text").is_null()) {
            AddWPObject<wpscene::WPTextObject>(wp_objs, obj, vfs, user_properties);
        } else if (obj.contains("model") && ! obj.at("model").is_null()) {
            // Scene-level 3D models have their own parser/materialization path. Classify them
            // before the generic empty fallback so a model-only layer cannot silently become a
            // transform placeholder.
            AddWPObject<WPModelObject>(wp_objs, obj, vfs, user_properties);
        } else if (obj.contains("shape") && ! obj.at("shape").is_null()) {
            // Wallpaper Engine uses shape objects for direct-draw effects such as Light Shafts.
            // They have no `image` field, so they must be classified before the generic empty
            // object fallback or their effect chain never reaches the render graph.
            AddWPObject<WPShapeObject>(wp_objs, obj, vfs, user_properties);
        } else {
            AddWPObject<WPEmptyObject>(wp_objs, obj, vfs, user_properties);
        }
    }

    for (const auto& obj : wp_objs) {
        std::visit(visitor::overload {
                       [&context](const wpscene::WPImageObject& obj) {
                           if (obj.parent != 0) context.dependent_parent_ids.insert(obj.parent);
                       },
                       [&context](const wpscene::WPParticleObject& obj) {
                           if (obj.parent != 0) context.dependent_parent_ids.insert(obj.parent);
                       },
                       [&context](const wpscene::WPLightObject& obj) {
                           if (obj.parent != 0) context.dependent_parent_ids.insert(obj.parent);
                       },
                       [&context](const wpscene::WPTextObject& obj) {
                           if (obj.parent != 0) context.dependent_parent_ids.insert(obj.parent);
                       },
                       [&context](const WPModelObject& obj) {
                           if (obj.parent != 0) context.dependent_parent_ids.insert(obj.parent);
                       },
                       [&context](const WPShapeObject& obj) {
                           // Shape effect layers participate in the same inherited-parent ordering
                           // as images; otherwise a parented direct-draw light shaft would resolve
                           // outside the transform that authored its final screen position.
                           if (obj.parent != 0) context.dependent_parent_ids.insert(obj.parent);
                       },
                       [&context](const WPEmptyObject& obj) {
                           if (obj.parent != 0) context.dependent_parent_ids.insert(obj.parent);
                       },
                       [](const wpscene::WPSoundObject&) {
                       },
                   },
                   obj);
    }

    if (sc.general.orthogonalprojection.auto_) {
        i32 w = 0, h = 0;
        for (auto& obj : wp_objs) {
            auto*                       img            = std::get_if<wpscene::WPImageObject>(&obj);
            auto*                       shape          = std::get_if<WPShapeObject>(&obj);
            const std::array<float, 2>* candidate_size = nullptr;
            if (img != nullptr) {
                candidate_size = &img->size;
            } else if (shape != nullptr && shape->has_size) {
                // Authored shape sizes can define the projection when no larger image layer exists;
                // implicit full-screen shape sizes are resolved later from the final projection and
                // must not feed this auto-projection bootstrap loop.
                candidate_size = &shape->size;
            }
            if (candidate_size == nullptr) continue;
            i32 size = (i32)(candidate_size->at(0) * candidate_size->at(1));
            if (size > w * h) {
                w = (i32)candidate_size->at(0);
                h = (i32)candidate_size->at(1);
            }
        }
        sc.general.orthogonalprojection.width  = w;
        sc.general.orthogonalprojection.height = h;
    }

    InitContext(context, vfs, sc, scene_id);
    // During graph construction many material instances resolve the same
    // texture. Reuse successful file headers for this parse only. Runtime
    // replacements and subsequent loads must observe the current file.
    auto* const images = AsSyntheticImageParser(context.scene->imageParser.get());
    if (images) images->CacheHeadersDuringLoad(true);
    context.scene->geometryShadersEnabled = options.geometry_shaders;
    context.scene->bloom.quality = options.postprocessing_quality;
    // The material layout depends on shadow resources. Choose the same
    // settings here and when the render graph creates the atlas and volumes.
    context.scene->shadows.quality = options.shadows_quality;
    context.scene->volumetrics.quality = options.volumetrics_quality;
    // Material eligibility belongs to the authored scene at load time. Read literal flags
    // or a property's initial value without evaluating its user binding or script; the live
    // Bloom state parsed above has a different lifetime and must not select shader families.
    const auto general_json = json.find("general");
    const auto authored_flag_enabled = [&](std::string_view name) {
        if (general_json == json.end() || ! general_json->is_object()) return false;
        const auto property = general_json->find(name);
        if (property != general_json->end() && property->is_object()) {
            return ReadJsonLiteralBoolean(*property, "value", false);
        }
        return ReadJsonLiteralBoolean(*general_json, name, false);
    };
    const bool authored_bloom = authored_flag_enabled("bloom");
    const bool authored_hdr = authored_flag_enabled("hdr");
    context.scene->hdrMaterialsEligible = authored_bloom && authored_hdr;
    LOG_INFO("SceneMaterialQuality: quality=%d authored-bloom=%s authored-hdr=%s hdr-materials=%s",
             options.postprocessing_quality, authored_bloom ? "true" : "false",
             authored_hdr ? "true" : "false", context.scene->UsesHdrMaterials() ? "true" : "false");
    for (const auto& obj : wp_objs) {
        // Every authored object becomes exactly one SceneObject in parse order before per-type
        // materialization runs. Visibility only controls draw execution.
        FillSceneObjectIdentity(*context.scene, obj);
    }
    // A path can appear after the image or text that uses it. Determine the
    // geometry before constructing the layer's private source and publication.
    for (const auto& obj : *objects) LoadMotionPath(context, obj);
    for (const auto& obj : *objects) LoadPathDeformation(context, obj);
    context.scene->has3dModels  = has_3d_models;
    context.scene->soundManager = &sm;
    context.scene->soundPlayback = std::make_shared<audio::ScenePlaybackState>();
    // The output framebuffer already exists when a scene loads. Record its extent before objects
    // are materialized so fullscreen layers can size their effect targets from it; the renderer
    // refreshes the same field with the identical extent when it frames the first output.
    context.scene->physicalOutputExtent = options.output_extent;
    // Text atlases and effect ping-pong stay in the authored letter box. Desktop density is
    // applied when those results are composited, not by rebuilding glyphs at the output scale.
    context.scene->textRenderScale = 1.0;
    for (const auto dependency_source_id : dependency_source_ids) {
        context.scene->MarkLayerOffscreenDependencySource(dependency_source_id);
    }
    if (user_properties) {
        context.scene->userProperties = *user_properties;
    } else {
        context.scene->userProperties.clear();
    }
    ParseCamera(context, sc);

    {
        context.scene->renderTargets[SpecTex_Default.data()] = {
            .width     = context.ortho_w,
            .height    = context.ortho_h,
            .mapWidth  = context.ortho_w,
            .mapHeight = context.ortho_h,
            .bind      = { .enable = true, .screen = true },
        };
        // Declaring a sampler default does not allocate a snapshot. Only an active sampler
        // surviving shader compilation adds a depth copy to the graph.
        context.scene->renderTargets[SpecTex_FullDepthBuffer.data()] = {
            .width     = context.ortho_w,
            .height    = context.ortho_h,
            .mapWidth  = context.ortho_w,
            .mapHeight = context.ortho_h,
            .format    = TextureFormat::R32F,
            .sample    = { TextureWrap::CLAMP_TO_EDGE, TextureWrap::CLAMP_TO_EDGE,
                           TextureFilter::NEAREST, TextureFilter::NEAREST },
            .bind      = { .enable = true, .screen = true },
        };
        // Stable compose snapshot for `_rt_default` self-writes. Screen-bound so a live output
        // resize keeps the snapshot the same extent as the compose target it mirrors.
        context.scene->renderTargets[SpecTex_DefaultPingPong.data()] = {
            .width     = context.ortho_w,
            .height    = context.ortho_h,
            .mapWidth  = context.ortho_w,
            .mapHeight = context.ortho_h,
            .bind      = { .enable = true, .screen = true },
        };
        ConfigureSceneMsaa(*context.scene);
        context.scene->renderTargets[WE_MIP_MAPPED_FRAME_BUFFER.data()] = {
            .width      = context.ortho_w,
            .height     = context.ortho_h,
            .mapWidth   = context.ortho_w,
            .mapHeight  = context.ortho_h,
            .has_mipmap = true,
            .bind       = { .enable = true, .name = SpecTex_Default.data() }
        };
        context.scene->renderTargets[std::string(SpecTex_ShadowAtlas)] = {
            .width           = 2,
            .height          = 2,
            .mapWidth        = 2,
            .mapHeight       = 2,
            .allowReuse      = false,
            .comparisonDepth = true,
        };
    }
    context.scene->scene_id = scene_id;
    // Scene Bloom owns a synthetic shader and its cache keys include the scene id, so it must be
    // built only after the parse context has reached the same identity state as authored shaders.
    ConfigureSceneBloomPass(context);

    // Directional lights occupy explicitly declared slots. Limit the
    // declaration to actual objects before allocating any shader arrays.
    int directional_slots = 0;
    if (general_json != json.end() && general_json->is_object()) {
        const auto config = general_json->find("lightconfig");
        if (config != general_json->end() && config->is_object()) {
            const auto count = config->find("directional");
            if (count != config->end() && count->is_number_integer() && *count > 0)
                directional_slots = static_cast<int>(
                    std::min<uint64_t>(count->get<uint64_t>(), wp_objs.size()));
        }
    }
    context.scene->lighting = {};
    for (const auto& obj : wp_objs) {
        const auto* light_obj = std::get_if<wpscene::WPLightObject>(&obj);
        if (light_obj == nullptr) continue;
        const auto& token = light_obj->light;
        if (token == "lpoint" || token == "point") {
            context.scene->lighting.point++;
            context.scene->lighting.point_shadow.push_back(light_obj->castshadows ? 1 : 0);
        } else if (token == "lspot" || token == "spot") {
            context.scene->lighting.spot++;
            context.scene->lighting.spot_shadow.push_back(light_obj->castshadows ? 1 : 0);
            context.scene->lighting.spot_cookie.push_back(
                (light_obj->usecookie && ! light_obj->cookie.empty()) ? 1 : 0);
            // LightingV1 has a single shared projection sampler. Bind the first
            // active projection in scene order before materials are evaluated.
            auto& cookie = context.scene->lighting.cookie_texture;
            if (cookie.empty() && light_obj->usecookie) cookie = light_obj->cookie;
        } else if (token == "ldirectional" || token == "directional") {
            if (context.scene->lighting.directional >= directional_slots) continue;
            context.scene->lighting.directional++;
            context.scene->lighting.directional_shadow.push_back(light_obj->castshadows ? 1 : 0);
        } else if (token == "ltube" || token == "tube") {
            context.scene->lighting.tube++;
        }
    }

    for (WPObjectVar& obj : wp_objs) {
        std::visit(visitor::overload {
                       [&context](wpscene::WPImageObject& obj) {
                           ParseImageObj(context, obj);
                       },
                       [&context](wpscene::WPParticleObject& obj) {
                           ParseParticleObj(context, obj);
                       },
                       [&context, &sm](wpscene::WPSoundObject& obj) {
                           context.scene->SetLayerSoundHandle(
                               obj.id, WPSoundParser::Parse(obj, *context.vfs, sm,
                                                            context.scene->soundPlayback));
                       },
                       [&context](wpscene::WPLightObject& obj) {
                           ParseLightObj(context, obj);
                       },
                       [&context](wpscene::WPTextObject& obj) {
                           ParseTextObj(context, obj);
                       },
                       [&context](WPModelObject& obj) {
                           ParseModelObj(context, obj);
                       },
                       [&context](WPShapeObject& obj) {
                           ParseShapeObj(context, obj);
                       },
                       [&context](WPEmptyObject& obj) {
                           ParseEmptyObj(context, obj);
                       },
                   },
                   obj);
    }


    context.scene->layerOrder.clear();
    context.scene->ClearAllLayerNodeSlots();
    context.scene->ClearAllLayerInitialConfigJson();
    context.scene->layerNameToId.clear();
    for (const auto& obj : wp_objs) {
        const auto object_id = GetObjectId(obj);
        if (! object_id.has_value()) continue;

        auto node_it = context.object_nodes.find(*object_id);
        context.scene->layerOrder.push_back(*object_id);
        context.scene->SetLayerNode(*object_id,
                                    node_it != context.object_nodes.end() && node_it->second
                                        ? node_it->second.get()
                                        : nullptr);
        if (auto config_it = initial_layer_config_json_by_id.find(*object_id);
            config_it != initial_layer_config_json_by_id.end()) {
            context.scene->SetLayerInitialConfigJson(*object_id, config_it->second);
        }

        const auto node_name = node_it != context.object_nodes.end() && node_it->second
                                   ? node_it->second->Name()
                                   : GetObjectName(obj);
        if (! node_name.empty()) {
            // Scene scripts resolve getLayer(name) to one layer per name: the earliest authored
            // object wins when several layers share a name. First-write registration keeps that
            // contract; a last-write map would silently retarget script writes (planet radius,
            // origins) onto later same-named HUD helper layers.
            context.scene->layerNameToId.emplace(node_name, *object_id);
        }
    }

    CompleteImageSourceMappings(context);

    // Script registrations resolve the completed authored-object table, including live transforms
    // and initial JSON, rather than retaining parser-owned drawing-node addresses.
    RegisterSceneScripts(context, json);
    context.scene->ApplyAllLayerVisibility();

    ConfigureSceneVolumetricsImpl(*context.scene, *context.vfs);

    if (images) images->CacheHeadersDuringLoad(false);
    return context.scene;
}

std::shared_ptr<Scene> WPSceneParser::Parse(std::string_view scene_id, const std::string& buf,
                                            fs::VFS& vfs, audio::SoundManager& sm) {
    return Parse(scene_id, buf, vfs, sm, nullptr, {});
}
