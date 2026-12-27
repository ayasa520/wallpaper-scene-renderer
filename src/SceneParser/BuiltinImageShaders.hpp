#pragma once
#include "BuiltinShaderHeaders.hpp"
#include "Image.hpp"
#include "SpecTexs.hpp"
#include "WPShaderParser.hpp"
#include "wpscene/WPMaterial.h"

#include <charconv>
#include <cstdlib>
#include <initializer_list>
#include <optional>
#include <string_view>

namespace wallpaper
{
struct BuiltinShaderProgram {
    std::string_view vertex;
    std::string_view fragment;
    std::optional<int> framebuffer_slot {};
    std::string_view geometry {};
};

inline bool CanSupplyBuiltinProgram(const fs::VFS& vfs, const std::string& name) {
    if (!vfs.UsesBuiltinShaders()) return false;
    const auto path = "/assets/shaders/" + name;
    for (const auto* suffix : { ".vert", ".geom", ".frag" }) {
        if (vfs.ContainsBeforeMount(path + suffix, "assets")) return false;
    }
    // A package can modify a stock program entirely through its include
    // files. Keep that program intact even if a specialized built-in would
    // normally fold the modified helper into the body of a stage.
    const auto overridden = [&](std::initializer_list<std::string_view> includes) {
        for (const auto header : includes)
            if (vfs.ContainsBeforeMount(header, "assets")) return true;
        return false;
    };
    // Effect passes expand their own includes through the virtual filesystem.
    // A project stage always takes precedence over the embedded pair.
    if (name.starts_with("effects/")) return true;
    if (name == "flat" || name == "composelayer" || name == "passthrough" ||
        name == "volumetricsback" || name == "effectcomposebackground") return true;
    if (name == "volumetricscombine" || name == "blur_k3")
        return !overridden({ "/assets/shaders/common_depth.h", "/assets/shaders/common_blur.h" });
    if (name == "volumetricsfront")
        return !overridden({ "/assets/shaders/common_volumetrics.h", "/assets/shaders/common_fog.h",
                             "/assets/shaders/common_pbr_2.h" });
    if (overridden({ "/assets/shaders/common_vertex.h", "/assets/shaders/common_fragment.h",
                     "/assets/shaders/common_normal.h" })) return false;
    if (name == "genericimage2" || name == "genericimage3" || name == "genericimage4") {
        if (overridden({ "/assets/shaders/common_blending.h" })) return false;
        if (name != "genericimage4" && overridden({ "/assets/shaders/common_pbr.h" })) return false;
        if (name == "genericimage3" && overridden({ "/assets/shaders/common_pbr_legacy.h" })) return false;
    }
    if ((name == "genericimage3" || name == "genericimage4" || name == "generic4" ||
         name == "clippingmaskimage4") && overridden({ "/assets/shaders/base/morph_vertex_v1.h" }))
        return false;
    const bool particle = name == "genericparticle" || name == "genericropeparticle";
    if (particle && overridden({ "/assets/shaders/common_particles.h" })) return false;
    if (name == "billboard4" && overridden({ "/assets/shaders/common_billboard.h" })) return false;
    if (name == "generic4" && overridden({ "/assets/shaders/base/model_vertex_v1.h",
                                          "/assets/shaders/base/model_fragment_v1.h" })) return false;
    if (particle || name == "generic4" || name == "billboard4") {
        if (overridden({ "/assets/shaders/common_softblending.h", "/assets/shaders/common_depth.h" }))
            return false;
        if (!particle && overridden({ "/assets/shaders/common_scene_ssao.h" })) return false;
    }
    if (particle || name == "generic4" || name == "genericimage4" || name == "billboard4")
        return !overridden({ "/assets/shaders/common_pbr_2.h", "/assets/shaders/common_fog.h" });
    return true;
}

inline BuiltinShaderProgram BuiltinShaderPair(std::string_view vertex, std::string_view fragment,
                                             std::optional<int> framebuffer = std::nullopt) {
    return { BuiltinShaderSource(vertex), BuiltinShaderSource(fragment), framebuffer };
}

inline std::optional<BuiltinShaderProgram> FindBuiltinEffectShader(
    const fs::VFS& vfs, const wpscene::WPMaterial& material) {
    const auto& name = material.shader;
    if (!name.starts_with("effects/") || material.use_puppet ||
        !CanSupplyBuiltinProgram(vfs, name)) return std::nullopt;
    const auto pair = BuiltinShaderPair(name + ".vert", name + ".frag");
    if (pair.vertex.empty() || pair.fragment.empty()) return std::nullopt;
    return pair;
}

// Some old and new installations have identical effect and pass descriptors.
// Detect the shared library independently of any project overrides. A lone
// stage in a sparse directory does not identify a generation.
inline bool UseLegacyBuiltinEffect(const fs::VFS& vfs, std::string_view name,
                                   const char* profile = std::getenv("WESCENE_EFFECTS_PROFILE")) {
    if (name != "effects/blur_radial_gaussian" && name != "effects/depthparallax" &&
        name != "effects/waterripple" && name != "effects/scroll" &&
        name != "effects/fluidsimulation_advection" && name != "effects/fluidsimulation_vorticity" &&
        name != "effects/fluidsimulation_combine")
        return false;
    if (profile) {
        if (std::string_view(profile) == "legacy") return true;
        if (std::string_view(profile) == "current") return false;
    }
    bool complete_fluid_program = false;
    for (const auto* root : { "/assets/shaders/effects/",
                              "/assets/effects/fluidsimulation/shaders/effects/" }) {
        const std::string stem = std::string(root) + "fluidsimulation_";
        if (vfs.ContainsInMount(stem + "cursor.h", "assets")) return false;
        if (vfs.ContainsInMount(stem + "advection.vert", "assets") &&
            vfs.ContainsInMount(stem + "advection.frag", "assets"))
            complete_fluid_program = true;
    }
    return complete_fluid_program;
}

inline std::optional<int> BuiltinComboNumber(std::string_view text) {
    int value {};
    const auto* end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return std::nullopt;
    return value;
}

inline bool IsPoseOption(std::string_view key) {
    return key == "SKINNING" || key == "BONECOUNT" || key == "SKINNING_ALPHA";
}

// A mesh can supply its layout through the renderer, the material or both.
// A prelit source can also carry format defines from the preceding pass.
inline bool SupportsBuiltinLayout(const wpscene::WPMaterial& material, const Combos& renderer,
                                  bool image) {
    bool skin = false;
    bool opacity = false;
    bool bones = false;
    auto accept = [&](std::string_view key, int value) {
        if (key == "BONECOUNT" && value > 0) bones = true;
        else if (key == "SKINNING" && value == 1) skin = true;
        else if (key == "SKINNING_ALPHA" && image && value == 1) opacity = true;
        else return false;
        return true;
    };
    for (const auto& [key, value] : material.combos) {
        if (IsPoseOption(key) && !accept(key, value)) return false;
    }
    for (const auto& [key, value] : renderer) {
        if (image && (key == "REVERSEDEPTH" || key == "TEX0FORMAT")) continue;
        const auto numeric = BuiltinComboNumber(value);
        if ((image && key == "VERSION") ||
            (!image && (key == "MORPHING" || key == "MORPHING_NORMALS"))) {
            const auto declared = material.combos.find(key);
            if (!numeric || declared == material.combos.end() || declared->second != *numeric)
                return false;
            continue;
        }
        if (!numeric || !accept(key, *numeric)) return false;
        auto declared = material.combos.find(key);
        if (declared != material.combos.end() && declared->second != *numeric) return false;
    }
    return skin == bones && (skin || (!opacity && !material.use_puppet));
}

// Only replace the specific passes whose render targets are prepared by
// the volume graph. A project can also use these names for custom effects.
inline std::optional<BuiltinShaderProgram> FindBuiltinVolumeShader(
    const fs::VFS& vfs, const wpscene::WPMaterial& material) {
    const auto& name = material.shader;
    if (name != "volumetricsback" && name != "volumetricsfront" &&
        name != "volumetricscombine" && name != "blur_k3")
        return std::nullopt;
    if (material.use_puppet || !material.constantshadervalues.empty() ||
        !material.usershadervalues.empty() || !material.usertextures.empty() ||
        !material.usertexturereference.empty() || !CanSupplyBuiltinProgram(vfs, name))
        return std::nullopt;
    const auto& slots = material.textures;
    const auto& options = material.combos;
    if (name == "volumetricsback" && slots.empty() && options.empty())
        return BuiltinShaderPair("volume_exit.vert", "volume_exit.frag");
    if (name == "volumetricsfront" && options.contains("QUALITY") && options.contains("SHADOW")) {
        for (const auto& [key, value] : options) {
            if (key == "QUALITY" && value > 0 && value <= 4) continue;
            if (key == "LIGHTS_SHADOW_MAPPING_QUALITY" && value >= 0 && value <= 4) continue;
            if (key == "SHADOW" && (value == 0 || value == 1)) continue;
            if ((key == "FULLSCREEN" || key == "POINTLIGHT" || key == "COOKIE") && value == 1)
                continue;
            return std::nullopt;
        }
        if (options.contains("COOKIE")) {
            if (slots.size() != 3 || !slots[0].empty() || !slots[1].empty() || slots[2].empty())
                return std::nullopt;
        } else if (!slots.empty()) return std::nullopt;
        return BuiltinShaderPair("volume_entry.vert", "volume_entry.frag");
    }
    if (name == "blur_k3" && slots.size() == 1 && options.size() == 1 &&
        options.contains("VERTICAL")) {
        const int direction = options.at("VERTICAL");
        if ((direction == 0 && slots[0] == SpecTex_VolumetricsLightBuffer) ||
            (direction == 1 && slots[0] == SpecTex_VolumetricsLightBufferB))
            return BuiltinShaderPair("volume_filter.vert", "volume_filter.frag");
    }
    if (name == "volumetricscombine" && slots.size() == 2 &&
        slots[0] == SpecTex_VolumetricsLightBuffer) {
        const bool flat = slots[1] == SpecTex_VolumetricsBack && options.size() == 1 &&
                          options.contains("DEPTHAWARE") && options.at("DEPTHAWARE") == 0;
        const bool depth = slots[1] == SpecTex_FullDepthBuffer && options.empty();
        if (flat || depth) return BuiltinShaderPair("screen.vert", "volume_combine.frag");
    }
    return std::nullopt;
}

inline bool IsSurfaceParameter(std::string_view name) {
    return name == "metallic" || name == "roughness" || name == "emissivecolor" ||
           name == "emissivebrightness";
}

inline std::optional<BuiltinShaderProgram> FindBuiltinModelShader(
    const fs::VFS& vfs, const wpscene::WPMaterial& material, const ImageHeader* texture,
    const Combos& renderer = {}) {
    if (material.shader != "generic4" || material.textures.empty() ||
        material.usertextures.size() > 1 || !material.usertexturereference.empty() ||
        !material.usershadervalues.empty() ||
        !SupportsBuiltinLayout(material, renderer, false))
        return std::nullopt;
    const auto& slots = material.textures;
    if (texture) {
        if (texture->count != 1 || texture->isSprite || texture->isVideoTexture)
            return std::nullopt;
    } else if (!slots.front().empty() && !IsImageLayerCompositeTex(slots.front())) {
        return std::nullopt;
    }
    const bool morph = material.combos.contains("MORPHING");
    if (morph != material.combos.contains("MORPHING_NORMALS")) return std::nullopt;
    if (morph) {
        if (!material.use_puppet || slots.size() != 6 || !slots[3].empty() || !slots[4].empty() ||
            !slots[5].starts_with("__vivid_model_morph/")) return std::nullopt;
    } else if (slots.size() > 3) return std::nullopt;
    for (const auto& [key, value] : material.combos) {
        if (IsPoseOption(key)) continue;
        if (key == "MORPHING" && value == 1) continue;
        if ((key == "LIGHTING" || key == "DOUBLESIDEDLIGHTING" || key == "TINTMASKALPHA" ||
             key == "FOG" || key == "RIMLIGHTING" || key == "REFLECTION" ||
             key == "MORPHING_NORMALS") &&
            (value == 1 || value == 0)) continue;
        if (key == "SHADINGGRADIENT" && value == 0) continue;
        return std::nullopt;
    }
    for (const auto& [key, value] : material.constantshadervalues) {
        if (key != "alpha" && key != "color" && key != "Alpha" && key != "Color" &&
            key != "brightness" && key != "rimamount" && key != "rimexponent" &&
            key != "reflectivity" && !IsSurfaceParameter(key))
            return std::nullopt;
    }
    if (!CanSupplyBuiltinProgram(vfs, material.shader)) return std::nullopt;
    return BuiltinShaderPair("model.vert", "model.frag");
}

inline std::optional<BuiltinShaderProgram> FindBuiltinLitLayer(
    const fs::VFS& vfs, const wpscene::WPMaterial& material, const ImageHeader* texture) {
    const auto& slots = material.textures;
    const auto& flags = material.combos;
    const auto& name = material.shader;
    if ((name != "genericimage4" && name != "genericimage3" && name != "genericimage2") ||
        !flags.contains("LIGHTING") ||
        flags.at("LIGHTING") != 1 || material.use_puppet || !material.usershadervalues.empty() ||
        !material.usertextures.empty() || !material.usertexturereference.empty() ||
        !texture || texture->count != 1 ||
        texture->isVideoTexture || texture->isSprite || slots.size() > 3)
        return std::nullopt;
    for (const auto& [key, value] : flags) {
        const bool toggle = key == "PRELIGHTING" || key == "NORMALMAP" || key == "PBRMASKS" ||
                            key == "SCENE_ORTHO";
        if ((key == "VERSION" || key == "version") &&
            (value == 2 || (name == "genericimage2" && value == 1))) continue;
        if (key == "LIGHTING" || (toggle && (value == 0 || value == 1)) ||
            (key == "REFLECTION" && value == 0)) continue;
        return std::nullopt;
    }
    for (const auto& [key, value] : material.constantshadervalues) {
        if (name == "genericimage2" && (key == "Brightness" || key == "Bright" || key == "Alpha"))
            continue;
        if (!IsSurfaceParameter(key) && (key != "speculartint" || name == "genericimage2"))
            return std::nullopt;
    }
    if (!CanSupplyBuiltinProgram(vfs, material.shader)) return std::nullopt;
    if (name == "genericimage2") return BuiltinShaderPair("lit_image.vert", "lit_image2.frag");
    if (name == "genericimage3") return BuiltinShaderPair("lit_image.vert", "lit_image3.frag");
    return BuiltinShaderPair("lit_image.vert", "lit_image.frag");
}

// These small programs implement the unlit image path. Select a complete
// pair so the two stages always agree on the vertex-to-fragment interface.
inline std::optional<BuiltinShaderProgram> FindBuiltinImageShader(
    const fs::VFS& vfs, const wpscene::WPMaterial& material, const ImageHeader* texture,
    bool render_target = false, const Combos& renderer = {}) {
    const auto& name = material.shader;
    if (name == "effectcomposebackground") {
        if (material.use_puppet || !renderer.empty() || !material.combos.empty() ||
            !material.constantshadervalues.empty() || !material.usershadervalues.empty() ||
            !material.usertextures.empty() || !material.usertexturereference.empty() ||
            material.textures.size() != 2 || material.textures[1] != "_rt_FullFrameBuffer" ||
            !CanSupplyBuiltinProgram(vfs, name))
            return std::nullopt;
        return BuiltinShaderPair("background.vert", "background.frag", 1);
    }
    const bool generic = name == "genericimage4" || name == "genericimage3" || name == "genericimage2";
    const bool mask = name == "clippingmaskimage4";
    if (!generic && !mask && name != "composelayer" &&
        name != "minimal" && name != "minimalalpha" && name != "passthrough" && name != "flat")
        return std::nullopt;

    // Advanced variants need their original declarations, including any
    // property aliases, sampler layouts, or additional vertex attributes.
    if (!material.usershadervalues.empty() ||
        !material.usertexturereference.empty() ||
        ((generic || mask) ? !SupportsBuiltinLayout(material, renderer, true)
                            : material.use_puppet || !renderer.empty()))
        return std::nullopt;
    // The host resolves a user-selected image before supplying the header.
    // Only slot zero participates in an ordinary image draw.
    if (!material.usertextures.empty() && (!generic || material.usertextures.size() != 1))
        return std::nullopt;

    int blend = 0;
    bool versioned = false;
    bool sheet = false;
    for (const auto& [key, value] : material.combos) {
        if ((generic || mask) && IsPoseOption(key)) continue;
        if (generic && ((key == "LIGHTING" || key == "REFLECTION") && value == 0)) continue;
        if (name == "genericimage2" && (key == "REFLECTION" || key == "PRELIGHTING") &&
            value == 1) continue;
        if (generic && key == "FOG" && (value == 0 || value == 1)) continue;
        if (name == "genericimage4" && (key == "CLIPPINGTARGET" || key == "CLIPPINGUVS") &&
            value == 1) continue;
        if (generic && (key == "spritesheet" || key == "SPRITESHEET") && value == 1) {
            sheet = true;
        } else if (generic && (key == "version" || key == "VERSION") &&
                   (value == 2 || (name == "genericimage2" && value == 1))) {
            versioned = true;
        } else if (generic && key == "BLENDMODE" && value >= 0 && value <= 32) {
            blend = value;
        } else if (name != "composelayer" || key != "CLEARALPHA" || value != 1) {
            return std::nullopt;
        }
    }
    // The older image path can only reflect through a bound normal map.
    // A lone diffuse texture still uses the ordinary tint or opacity pass.
    for (const auto& [key, value] : material.constantshadervalues) {
        // Projects can retain legacy controls after switching to a versioned
        // layer. Only the legacy program reads them. The newer one takes the
        // already combined layer tint, so multiplying again would dim it.
        if (generic && (key == "Brightness" || key == "Bright" || key == "Alpha")) continue;
        if (name != "genericimage2") return std::nullopt;
        if (key == "metallic" || key == "roughness") continue;
        return std::nullopt;
    }
    if (name == "genericimage2" && !versioned && blend != 0) return std::nullopt;
    const bool clipped = material.combos.contains("CLIPPINGTARGET");
    if (clipped != material.combos.contains("CLIPPINGUVS")) return std::nullopt;
    if (clipped && (blend != 0 || material.textures.size() != 9 || !material.use_puppet))
        return std::nullopt;
    if (mask && (!material.use_puppet || material.textures.size() != 2 ||
                 material.textures[1].empty())) return std::nullopt;
    if (!mask) {
        // Material editors retain normal, surface and reflection inputs when
        // lighting is turned off. The unlit variants use none of these slots.
        const bool unlit = generic && (!material.combos.contains("REFLECTION") ||
                                       material.combos.at("REFLECTION") == 0);
        for (size_t i = unlit ? 4 : 1; i < material.textures.size(); ++i)
            if (!material.textures[i].empty()) return std::nullopt;
    }

    // An explicit pass can be instantiated before the draw owner supplies
    // its input. A named but missing texture still needs validation.
    const bool unbound = (name == "flat" || name == "minimalalpha" || (generic && !sheet)) &&
                         (material.textures.empty() ||
                          (material.textures.size() == 1 && material.textures.front().empty()));
    if (render_target) {
        if (sheet || material.textures.size() != 1 || material.textures.front().empty())
            return std::nullopt;
    } else if (!unbound) {
        // A failed file probe still identifies a concrete diffuse slot.
        // Compile the ordinary image pass so reflection can require the
        // selected texture and report its path, even without shared shaders.
        if (material.textures.empty() || !texture || texture->isSprite != sheet ||
            (sheet ? texture->count < 1 :
                     texture->count != 1 && !((generic || name == "minimalalpha") && !texture->count)) ||
            (texture->isVideoTexture && (!generic || blend != 0 || sheet)))
            return std::nullopt;
        switch (texture->format) {
        case TextureFormat::R8:
        case TextureFormat::RG8:
            if (!generic) return std::nullopt;
            break;
        case TextureFormat::RGBA8:
        case TextureFormat::RGB8:
        case TextureFormat::BC1:
        case TextureFormat::BC2:
        case TextureFormat::BC3: break;
        default: return std::nullopt;
        }
    }
    if (!CanSupplyBuiltinProgram(vfs, name)) return std::nullopt;

    if (mask) return BuiltinShaderPair("image.vert", "coverage.frag");
    if (name == "composelayer") return BuiltinShaderPair("capture.vert", "capture.frag");
    if (blend != 0) return BuiltinShaderPair("blended.vert", "blended.frag", 4);
    if (name == "passthrough") return BuiltinShaderPair("screen.vert", "copy.frag");
    if (name == "minimal") return BuiltinShaderPair("image.vert", "copy.frag");
    if (name == "minimalalpha") return BuiltinShaderPair("image.vert", "opacity.frag");
    if (name == "flat") return BuiltinShaderPair("flat.vert", "flat.frag");
    if (name == "genericimage2" && !versioned) return BuiltinShaderPair("image.vert", "legacy.frag");
    return BuiltinShaderPair("image.vert", "tint.frag");
}

// Point expansion, mesh input and fragment varyings are one contract. The
// caller checks geometry support before requesting it.
inline std::optional<BuiltinShaderProgram> FindBuiltinParticleShader(
    const fs::VFS& vfs, const wpscene::WPMaterial& material, const ImageHeader* texture,
    const Combos& renderer, const ImageHeader* normal = nullptr) {
    const bool ribbon = material.shader == "genericropeparticle";
    if ((!ribbon && material.shader != "genericparticle") ||
        (material.blending != "additive" && material.blending != "translucent" &&
         material.blending != "alphatocoverage") ||
        material.use_puppet || !material.usertextures.empty() ||
        !material.usertexturereference.empty() || material.textures.empty())
        return std::nullopt;
    // Some point emitters retain a legacy tint binding. The particle stages
    // have no active material alias for it, so it never writes a uniform.
    for (const auto& [property, target] : material.usershadervalues)
        if (ribbon || target != "tint") return std::nullopt;
    if (texture) {
        if (texture->count != 1 || texture->isVideoTexture || (ribbon && texture->isSprite))
            return std::nullopt;
    } else if (!material.textures.front().empty() ||
               vfs.ContainsBeforeMount("/assets/materials/util/white.tex", "assets")) {
        return std::nullopt;
    }
    const bool refract = material.combos.contains("REFRACT") && material.combos.at("REFRACT") == 1;
    if (refract && (ribbon || !normal || normal->count != 1 || normal->isVideoTexture ||
                    material.textures.size() < 2 || material.textures[1].empty()))
        return std::nullopt;
    for (size_t i = refract ? 2 : 1; i < material.textures.size(); ++i)
        if (!material.textures[i].empty()) return std::nullopt;

    switch (texture ? texture->format : TextureFormat::RGBA8) {
    case TextureFormat::R8:
    case TextureFormat::RG8:
    case TextureFormat::BC3:
    case TextureFormat::RGBA8: break;
    default: return std::nullopt;
    }

    if (!renderer.contains("ORIENTATION")) return std::nullopt;
    const bool trail = renderer.contains("TRAILRENDERER");
    const bool thick = renderer.contains("THICKFORMAT");
    if (ribbon != renderer.contains("TRAILSUBDIVISION")) return std::nullopt;
    if (ribbon ? trail == thick : trail != thick) return std::nullopt;
    for (const auto& [key, value] : renderer) {
        if (key == "ORIENTATION" &&
            (value == "0" || (!ribbon && (value == "1" || value == "2")))) continue;
        if (ribbon && key == "TRAILSUBDIVISION") {
            const auto count = BuiltinComboNumber(value);
            if (count && *count >= 0 && *count <= 16) continue;
        }
        if ((key == "THICKFORMAT" || key == "TRAILRENDERER") && value == "1") continue;
        if (key == "SPRITESHEETBLEND" && (value == "1" || value == "0")) continue;
        return std::nullopt;
    }
    for (const auto& [key, value] : material.combos) {
        if ((key != "REFRACT" && key != "CUTOUT") || (value != 0 && value != 1))
            return std::nullopt;
    }
    for (const auto& [key, value] : material.constantshadervalues) {
        if ((key != "ui_editor_properties_overbright" &&
             key != "ui_editor_properties_refract_amount" &&
             key != "ui_editor_properties_cutout_start" &&
             key != "ui_editor_properties_cutout_end" &&
             key != "ui_editor_properties_cutout_opacity") || !value.is_number())
            return std::nullopt;
    }
    if (!CanSupplyBuiltinProgram(vfs, material.shader)) return std::nullopt;
    auto program = BuiltinShaderPair(ribbon ? "ribbon.vert" : "genericparticle.vert",
                                     "genericparticle.frag");
    program.geometry = BuiltinShaderSource(ribbon ? "ribbon.geom" : "genericparticle.geom");
    if (refract) program.framebuffer_slot = 3;
    return program;
}
} // namespace wallpaper
