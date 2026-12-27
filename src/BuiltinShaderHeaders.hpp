#pragma once

#include "Fs/VFS.h"

#include <string_view>

namespace wallpaper
{

// The shader bundle is embedded in the renderer. A header still participates
// in normal include expansion so projects can supply their own dependencies.
std::string_view BuiltinShaderSource(std::string_view name);

inline std::string_view BuiltinShaderHeader(const fs::VFS& vfs, std::string_view name,
                                            std::string_view path) {
    if (!vfs.UsesBuiltinShaders() || !name.ends_with(".h")) return {};
    const auto source = BuiltinShaderSource(name);
    if (source.empty() || vfs.ContainsBeforeMount(path, "assets")) return {};
    return source;
}

} // namespace wallpaper
