#include "Scene/SceneFrustum.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace wallpaper;

SceneBoundingSphere SceneBoundingSphere::FromBox(const Eigen::AlignedBox3f& bounds,
                                                  const Eigen::Matrix4d& model) {
    if (bounds.isEmpty() || !bounds.min().allFinite() || !bounds.max().allFinite() ||
        !model.allFinite()) return {};

    const Eigen::Vector3d min = bounds.min().cast<double>();
    const Eigen::Vector3d max = bounds.max().cast<double>();
    const Eigen::Vector3d center = model.topLeftCorner<3, 3>() * ((min + max) * 0.5) +
                                   model.topRightCorner<3, 1>();
    // Non-uniform parent scale followed by a child rotation can shear the box. Each pair
    // of opposite corners has the same radius, so four half-diagonals cover all eight.
    const Eigen::Matrix3d axes =
        model.topLeftCorner<3, 3>() * ((max - min) * 0.5).asDiagonal();
    const Eigen::Vector3d a = axes.col(0) + axes.col(1);
    const Eigen::Vector3d b = axes.col(0) - axes.col(1);
    const double squared = std::max({ (a + axes.col(2)).squaredNorm(),
                                      (a - axes.col(2)).squaredNorm(),
                                      (b + axes.col(2)).squaredNorm(),
                                      (b - axes.col(2)).squaredNorm() });
    return { center, std::sqrt(squared) };
}

SceneFrustum::SceneFrustum(const Eigen::Matrix4d& vp) {
    // Vulkan clip coordinates satisfy -w <= x,y <= w and 0 <= z <= w. Reversed
    // depth swaps the two Z planes without changing these inequalities.
    m_planes = { vp.row(3) + vp.row(0), vp.row(3) - vp.row(0),
                 vp.row(3) + vp.row(1), vp.row(3) - vp.row(1),
                 vp.row(2), vp.row(3) - vp.row(2) };
    for (auto& plane : m_planes) {
        const double length = plane.head<3>().norm();
        if (length > 0.0 && plane.allFinite()) plane /= length;
        else plane.setZero();
    }
}

bool SceneFrustum::Intersects(const SceneBoundingSphere& sphere) const {
    if (!(sphere.radius >= 0.0) || !sphere.center.allFinite()) return true;
    // The shader receives single-precision matrices. Keep tangent models visible
    // even when large world coordinates lose a few bits during projection.
    const double margin = 8.0 * std::numeric_limits<float>::epsilon() *
                          (1.0 + sphere.center.cwiseAbs().maxCoeff() + sphere.radius);
    for (const auto& plane : m_planes) {
        if (plane.head<3>().dot(sphere.center) + plane.w() < -sphere.radius - margin) return false;
    }
    return true;
}
