#pragma once

#include "Scene/SceneMotionPath.h"

#include <array>
#include <string_view>

namespace wallpaper
{
struct PathProperty {
    std::string_view name;
    float ScenePathDeformation::*field;
    float& Value(ScenePathDeformation& strip) const { return strip.*field; }
};

// Loading, script access and timeline registration must address the same
// per-layer values. The underlying curve can be shared by several publishers.
inline constexpr std::array kPathProperties {
    PathProperty { "pathdeformprogress", &ScenePathDeformation::progress },
    PathProperty { "pathdeformwidth", &ScenePathDeformation::width },
    PathProperty { "pathdeformlength", &ScenePathDeformation::length },
};

inline constexpr const PathProperty* FindPathProperty(std::string_view name) {
    if (!name.starts_with("pathdeform")) return nullptr;
    for (const auto& property : kPathProperties) {
        if (property.name == name) return &property;
    }
    return nullptr;
}
} // namespace wallpaper
