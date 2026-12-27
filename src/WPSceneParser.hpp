#pragma once
#include "Interface/ISceneParser.h"
#include "WPSceneScriptHost.hpp"
#include "WPUserProperties.hpp"
#include <nlohmann/json_fwd.hpp>
#include <array>
#include <cstdint>
#include <random>

namespace wallpaper
{

class Scene;

class WPSceneParser : public ISceneParser {
public:
    WPSceneParser()  = default;
    ~WPSceneParser() = default;
    struct RenderOptions {
        // An offline parse uses the authored canvas when no live output is known.
        std::array<uint32_t, 2> output_extent {};
        int32_t postprocessing_quality { 1 };
        bool geometry_shaders { true };
        int32_t shadows_quality { 2 };
        int32_t volumetrics_quality { 2 };
    };

    std::shared_ptr<Scene> Parse(std::string_view scene_id, const std::string&,
                                 fs::VFS&, audio::SoundManager&,
                                 const UserPropertyMap* user_properties, RenderOptions options);
    std::shared_ptr<Scene> Parse(std::string_view scene_id, const std::string&, fs::VFS&, audio::SoundManager&) override;
};

bool CreateDynamicSceneLayer(Scene&                                      scene,
                             const nlohmann::json&                       object_json,
                             const UserPropertyMap*                      user_properties,
                             std::vector<WPSceneScriptRegistration>*     out_binding_registrations            = nullptr,
                             std::vector<WPSceneScriptRegistration>*     out_script_registrations             = nullptr,
                             std::vector<WPSceneScriptRegistration>*     out_property_animation_registrations = nullptr,
                             std::string*                                out_initial_config_json              = nullptr,
                             int32_t*                                    out_layer_id                         = nullptr);

bool ConfigureSceneVolumetrics(Scene& scene, fs::VFS& vfs);
bool SceneHasShadowLights(const Scene& scene);
bool RefreshGeneratedSceneModelLayer(Scene& scene, int32_t layer_id,
                                     const UserPropertyMap* user_properties);
bool ConfigureSceneBloom(Scene& scene, fs::VFS& vfs);
} // namespace wallpaper
