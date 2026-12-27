#include "SceneLight.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace wallpaper
{
namespace
{
// Normalize each projector axis with one Newton step. The residual scale
// is visible in the shadow depth and in the relative lengths of axes
// inherited from nonuniformly scaled parents.
Eigen::Vector3f ProjectorAxis(const Eigen::Vector3f& axis) {
    const float squared = axis.squaredNorm();
    if (squared <= 1e-12f || !std::isfinite(squared)) return Eigen::Vector3f::Zero();
    const auto bits = std::bit_cast<uint32_t>(squared);
    const float estimate = std::bit_cast<float>(0x5f375a86u - (bits >> 1));
    const float factor = estimate * (1.5f - 0.5f * squared * estimate * estimate);
    return axis * factor;
}
} // namespace

Eigen::Matrix4f SceneLight::CookieProjection(bool render_bias) const {
    // Light-local Z, Y and X span the projector's horizontal, vertical
    // and forward directions. Preserve the roll of the authored frame.
    const Eigen::Matrix4f world = WorldTransform().cast<float>();
    const Eigen::Vector3f origin = world.block<3, 1>(0, 3);
    Eigen::Matrix4f view = Eigen::Matrix4f::Identity();
    for (int row = 0; row < 3; ++row) {
        const auto axis = ProjectorAxis(world.block<3, 1>(0, 2 - row));
        view.block<1, 3>(row, 0) = axis.transpose();
        view(row, 3) = -axis.dot(origin);
    }

    const float half_angle = std::max(outerCone(), 0.05f) * Deg2Rad();
    const float scale = static_cast<float>(1.0 / std::tan(static_cast<double>(half_angle)));
    const float far_plane = std::max(1.01f, radius());
    Eigen::Matrix4f clip = Eigen::Matrix4f::Zero();
    clip(0, 0) = clip(1, 1) = scale;
    clip(2, 2) = -1.0f / (far_plane - 1.0f);
    clip(2, 3) = far_plane / (far_plane - 1.0f);
    if (render_bias) clip(2, 3) += 0.0005f;
    clip(3, 2) = 1.0f;
    return clip * view;
}
} // namespace wallpaper
