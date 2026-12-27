#include "WPImageObject.h"
#include "wpscene/WPMaterial.h"
#include "Utils/Logging.h"
#include "Fs/VFS.h"
#include "WPTexImageParser.hpp"

using namespace wallpaper::wpscene;

// Shared effect parsing lives in WPEffect.cpp. This file now owns only image-object parsing, which
// keeps WPTextObject free from image-object implementation details while preserving image behavior.
namespace
{

void ReadVisibleBinding(const nlohmann::json& json, wallpaper::VisibleBinding* binding) {
    if (! json.is_object()) return;

    GET_JSON_NAME_VALUE_NOWARN(json, "value", binding->value);
    if (! json.contains("user") || json.at("user").is_null()) return;

    const auto& user = json.at("user");
    if (user.is_string()) {
        GET_JSON_VALUE(user, binding->user.name);
        return;
    }

    if (! user.is_object()) return;

    GET_JSON_NAME_VALUE_NOWARN(user, "name", binding->user.name);
    GET_JSON_NAME_VALUE_NOWARN(user, "condition", binding->user.condition);
}

void ReadVisibleProperty(const nlohmann::json& json, bool* visible,
                         wallpaper::VisibleBinding* binding) {
    if (visible == nullptr || binding == nullptr || ! json.contains("visible") ||
        json.at("visible").is_null()) {
        return;
    }

    const auto& visible_json = json.at("visible");
    if (visible_json.is_object()) {
        // Wallpaper Engine stores conditional visibility as an object with both the authored
        // fallback value and the user-property binding. Keep those pieces separate here so the
        // parser can later evaluate the binding contract without trying to coerce the full object
        // into a boolean and logging a bogus conversion error.
        ReadVisibleBinding(visible_json, binding);
        *visible = binding->value;
        return;
    }

    bool parsed_visible = *visible;
    if (GET_JSON_VALUE_NOWARN(visible_json, parsed_visible)) {
        *visible = parsed_visible;
        binding->value = parsed_visible;
    }
}

} // namespace

bool WPImageObject::FromJson(const nlohmann::json& json, fs::VFS& vfs) {
    reflected = wallpaper::ReadJsonLiteralBoolean(json, "reflected", true);
    config.billboard = (!json.contains("image") || json.at("image").is_null()) &&
                       json.contains("sprite") && json.at("sprite").is_string();
    if (config.billboard) {
        GET_JSON_NAME_VALUE(json, "sprite", image);
        GET_JSON_NAME_VALUE_NOWARN(json, "camerarelative", config.camera_relative);
        GET_JSON_NAME_VALUE_NOWARN(json, "occlusiontestscale", config.occlusion_test_scale);
    } else {
        GET_JSON_NAME_VALUE(json, "image", image);
    }
    ReadVisibleProperty(json, &visible, &visible_binding);
    GET_JSON_NAME_VALUE_NOWARN(json, "alignment", alignment);
    nlohmann::json jImage;
    const std::string imagePath = "/assets/" + image;
    if (config.billboard) {
        // A sprite names a material directly. The camera-facing transform
        // applies the current image aspect to this unit card.
        jImage["material"] = image;
        jImage["width"] = 1;
        jImage["height"] = 1;
    } else if (!ReadAssetObject(vfs, imagePath, jImage)) {
        return false;
    }
    GET_JSON_NAME_VALUE_NOWARN(jImage, "fullscreen", fullscreen);
    GET_JSON_NAME_VALUE_NOWARN(jImage, "autosize", autosize);
    // Project-layer is authored in the utility model JSON. Reading it here keeps the later parser
    // decision tied to the resolved asset metadata instead of relying only on a hard-coded path.
    GET_JSON_NAME_VALUE_NOWARN(jImage, "projectlayer", projectlayer);
    // passthrough, solidlayer and instanced are model-asset keys alongside fullscreen/autosize.
    // The scene object's editor config does not select the runtime composition branch.
    GET_JSON_NAME_VALUE_NOWARN(jImage, "passthrough", config.passthrough);
    GET_JSON_NAME_VALUE_NOWARN(jImage, "solidlayer", solidlayer);
    GET_JSON_NAME_VALUE_NOWARN(jImage, "instanced", instanced);
	GET_JSON_NAME_VALUE_NOWARN(json, "name", name);
	GET_JSON_NAME_VALUE_NOWARN(json, "id", id);
	GET_JSON_NAME_VALUE_NOWARN(json, "parent", parent);
	GET_JSON_NAME_VALUE_NOWARN(json, "attachment", attachment);
	GET_JSON_NAME_VALUE_NOWARN(json, "colorBlendMode", colorBlendMode);
    GET_JSON_NAME_VALUE_NOWARN(json, "copybackground", copybackground);
    GET_JSON_NAME_VALUE_NOWARN(json, "nointerpolation", nointerpolation);
    GET_JSON_NAME_VALUE_NOWARN(json, "clampuvs", clampuvs);
	if(!fullscreen) {
		GET_JSON_NAME_VALUE(json, "origin", origin);	
		GET_JSON_NAME_VALUE(json, "angles", angles);	
		GET_JSON_NAME_VALUE(json, "scale", scale);	
        // Record field presence before resolving the numeric default. An omitted child inherits
        // its parent contract, whereas an explicit value owns its parallax depth.
        parallaxDepthAuthored = json.contains("parallaxDepth") && ! json.at("parallaxDepth").is_null();
        parallaxDepth = kDefaultParallaxDepth;
        GET_JSON_NAME_VALUE_NOWARN(json, "parallaxDepth", parallaxDepth);
    }
    GET_JSON_NAME_VALUE_NOWARN(jImage, "nopadding", nopadding);
    GET_JSON_NAME_VALUE_NOWARN(json, "color", color);
    GET_JSON_NAME_VALUE_NOWARN(json, "alpha", alpha);
    GET_JSON_NAME_VALUE_NOWARN(json, "brightness", brightness);

	GET_JSON_NAME_VALUE_NOWARN(jImage, "puppet", puppet);	
    const auto model_material = jImage.find("material");
    if (model_material == jImage.end() || !model_material->is_string() ||
        model_material->get_ref<const std::string&>().empty()) {
        vfs.ReportInvalidFile(imagePath);
        LOG_ERROR("Image model has no material: %s", imagePath.c_str());
        return false;
    }
    const auto material_path = "/assets/" + model_material->get<std::string>();
    if (!LoadMaterialAsset(vfs, material_path, material, json.value("instance", nlohmann::json())))
        return false;
    if (!fullscreen) {
        // A model can back several differently sized layers. Its dimensions
        // are the fallback for an ordinary layer without an authored size.
        if (!config.billboard && json.contains("size")) {
            GET_JSON_NAME_VALUE(json, "size", size);
        } else if (jImage.contains("width")) {
            int32_t w {}, h {};
            GET_JSON_NAME_VALUE(jImage, "width", w);
            GET_JSON_NAME_VALUE(jImage, "height", h);
            size = { (float)w, (float)h };
        } else if (autosize) {
            const auto texture_it =
                std::find_if(material.textures.begin(), material.textures.end(), [](const auto& name) {
                    return !name.empty();
                });
            if (texture_it != material.textures.end()) {
                WPTexImageParser texture_parser(&vfs);
                // The material can select a user texture later. Only the selected
                // binding is required, so this preliminary size estimate is optional.
                const auto header = texture_parser.ParseHeader(*texture_it, ImageRead::Probe);
                if (header.isSprite && !header.spriteAnim.Frames().empty()) {
                    const auto& first_frame = header.spriteAnim.Frames().front();
                    if (first_frame.width > 0.0f && first_frame.height > 0.0f) {
                        size = { first_frame.width, first_frame.height };
                    } else if (header.width > 0 && header.height > 0) {
                        size = { static_cast<float>(header.width), static_cast<float>(header.height) };
                    } else if (header.mapWidth > 0 && header.mapHeight > 0) {
                        size = {
                            static_cast<float>(header.mapWidth),
                            static_cast<float>(header.mapHeight),
                        };
                    } else {
                        size = { origin.at(0) * 2, origin.at(1) * 2 };
                    }
                } else if (header.width > 0 && header.height > 0) {
                    size = { static_cast<float>(header.width), static_cast<float>(header.height) };
                } else if (header.mapWidth > 0 && header.mapHeight > 0) {
                    size = {
                        static_cast<float>(header.mapWidth),
                        static_cast<float>(header.mapHeight),
                    };
                } else {
                    size = { origin.at(0) * 2, origin.at(1) * 2 };
                }
            } else {
                size = { origin.at(0) * 2, origin.at(1) * 2 };
            }
        } else {
            size = { origin.at(0) * 2, origin.at(1) * 2 };
        }
    }
    if(json.contains("effects")) {
        for(const auto& jE:json.at("effects")) {
            WPImageEffect wpeff;
            wpeff.FromJson(jE, vfs);
            effects.push_back(std::move(wpeff));
        }
    }
    if(json.contains("animationlayers")) {
        for(const auto& jLayer:json.at("animationlayers")) {
             WPPuppetLayer::AnimationLayer layer;
             GET_JSON_NAME_VALUE(jLayer, "animation", layer.id);
             GET_JSON_NAME_VALUE_NOWARN(jLayer, "name", layer.name);
             GET_JSON_NAME_VALUE(jLayer, "blend", layer.blend);
             GET_JSON_NAME_VALUE(jLayer, "rate", layer.rate);
             GET_JSON_NAME_VALUE_NOWARN(jLayer, "additive", layer.additive);
             GET_JSON_NAME_VALUE_NOWARN(jLayer, "visible", layer.visible);
             puppet_layers.push_back(layer);
        }
    }
    return true;
}
