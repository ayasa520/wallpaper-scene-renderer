#pragma once

#include "BuiltinImageShaders.hpp"
#include <string>

namespace wallpaper
{

// Look up a complete program independently of the material's current
// texture layout. Optional maps, geometry and vertex formats are selected
// by the shader preprocessor after all material settings have been merged.
inline std::optional<BuiltinShaderProgram> BuiltinCatalogProgram(std::string_view name) {
    auto path = std::string("programs/").append(name);
    auto result = BuiltinShaderPair(path + ".vert", path + ".frag");
    if (result.vertex.empty() && name.starts_with("effects/")) {
        path = name;
        result = BuiltinShaderPair(path + ".vert", path + ".frag");
    }
    if (result.vertex.empty() || result.fragment.empty()) return std::nullopt;
    result.geometry = BuiltinShaderSource(path + ".geom");
    if (name == "effectcomposebackground") result.framebuffer_slot = 1;
    return result;
}

inline std::optional<BuiltinShaderProgram> FindBuiltinProgram(
    const fs::VFS& vfs, const std::string& name) {
    if (!vfs.UsesBuiltinShaders()) return std::nullopt;
    auto result = BuiltinCatalogProgram(name);
    if (!result) return std::nullopt;

    // The project may replace just one stage, or the complete program
    // including its geometry policy. An empty stage is read from the project.
    const auto path = "/assets/shaders/" + name;
    if (vfs.ContainsBeforeMount(path + ".vert", "assets")) result->vertex = {};
    if (vfs.ContainsBeforeMount(path + ".frag", "assets")) result->fragment = {};
    if (result->vertex.empty() && result->fragment.empty()) return std::nullopt;
    if (vfs.ContainsBeforeMount(path + ".geom", "assets")) result->geometry = {};
    return result;
}

} // namespace wallpaper
