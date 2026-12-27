#pragma once

#include "BuiltinImageShaders.hpp"
#include <algorithm>
#include <initializer_list>

namespace wallpaper
{

// The first-generation material names have their own property keys and
// texture layouts. In particular a light map moves when a normal map is bound.
inline std::optional<BuiltinShaderProgram> FindBuiltinClassicShader(
    const fs::VFS& vfs, const wpscene::WPMaterial& material, const ImageHeader* texture) {
    const auto& name = material.shader;
    if (name != "genericimage" && name != "generic" && name != "flag" && name != "billboard4")
        return std::nullopt;
    if (!texture || texture->count != 1 || texture->isVideoTexture || material.use_puppet ||
        !material.usertextures.empty() || !material.usertexturereference.empty() ||
        !CanSupplyBuiltinProgram(vfs, name))
        return std::nullopt;
    const auto& options = material.combos;
    const auto& slots = material.textures;
    if (slots.empty() || std::any_of(slots.begin(), slots.end(),
                                     [](const auto& path) { return path.empty(); }))
        return std::nullopt;

    const auto accepts = [&](std::initializer_list<std::string_view> keys) {
        const auto known = [&](std::string_view key) {
            return std::find(keys.begin(), keys.end(), key) != keys.end();
        };
        for (const auto& [key, value] : material.constantshadervalues)
            if (!known(key)) return false;
        for (const auto& [property, key] : material.usershadervalues)
            if (!known(key)) return false;
        return true;
    };
    if (name == "genericimage") {
        bool multi = false;
        bool sheet = false;
        for (const auto& [key, value] : options) {
            if (key == "MULTI" && value == 1) multi = true;
            else if ((key == "SPRITESHEET" || key == "spritesheet") && value == 1) sheet = true;
            else return std::nullopt;
        }
        if (texture->isSprite != sheet || slots.size() != (multi ? 2u : 1u) ||
            !accepts({ "Scroll 1 X", "Scroll 1 Y", "Scroll 2 X", "Scroll 2 Y",
                       "Alpha", "Bright", "Brightness", "Power" }))
            return std::nullopt;
        return BuiltinShaderPair("scroll.vert", "scroll.frag");
    }
    if (texture->isSprite) return std::nullopt;
    if (name == "flag") {
        if (slots.size() != 3 || !accepts({ "Speed", "Strength", "color1", "color2", "color3" }))
            return std::nullopt;
        for (const auto& [key, value] : options)
            if (key != "TINT" || (value != 0 && value != 1)) return std::nullopt;
        return BuiltinShaderPair("cloth.vert", "cloth.frag");
    }
    if (name == "billboard4") {
        if (!options.contains("SPRITE") || slots.size() != 1 ||
            !accepts({ "color", "alpha", "brightness" }))
            return std::nullopt;
        for (const auto& [key, value] : options) {
            if (key == "SPRITE" && value == 1) continue;
            if ((key == "LIGHTING" || key == "FOG") && value == 0) continue;
            if (key == "RECEIVESHADOWS" && (value == 0 || value == 1)) continue;
            return std::nullopt;
        }
        return BuiltinShaderPair("sprite.vert", "sprite.frag");
    }
    bool baked = false;
    bool normal = false;
    bool reflection = false;
    for (const auto& [key, value] : options) {
        if (value != 1) return std::nullopt;
        if (key == "LIGHTMAP" || key == "lightmap") baked = true;
        else if (key == "NORMALMAP" || key == "normalmap") normal = true;
        else if (key == "REFLECTION" || key == "reflection") reflection = true;
        else if (key != "DETAILINALPHA" && key != "detailinalpha") return std::nullopt;
    }
    if (!baked || slots.size() != (normal ? 3u : 2u) + unsigned(reflection) ||
        (reflection && (!normal || slots.back() != "_rt_Reflection")) ||
        !accepts({ "Light", "Metal", "Rough" }))
        return std::nullopt;
    return BuiltinShaderPair("classic.vert", "classic.frag");
}

} // namespace wallpaper
