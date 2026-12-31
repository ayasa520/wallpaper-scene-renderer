#pragma once

#include <array>
#include <Eigen/Geometry>

namespace wallpaper
{

struct SceneBoundingSphere {
    Eigen::Vector3d center { Eigen::Vector3d::Zero() };
    double radius { -1.0 };

    static SceneBoundingSphere FromBox(const Eigen::AlignedBox3f&, const Eigen::Matrix4d&);
};

class SceneFrustum {
public:
    explicit SceneFrustum(const Eigen::Matrix4d& view_projection);
    bool Intersects(const SceneBoundingSphere&) const;

private:
    std::array<Eigen::Vector4d, 6> m_planes;
};

// Each material chunk draws the same model owner. Only the color destinations include
// camera parallax. Shadow views test the undisplaced world sphere independently.
struct SceneModelVisibility {
    Eigen::AlignedBox3f local_bounds;
    SceneBoundingSphere world;
    bool main { true };
    bool reflection { true };
};

} // namespace wallpaper
