#pragma once

#include <Eigen/Geometry>

#include <cstddef>
#include <span>
#include <vector>

namespace wallpaper
{

inline constexpr std::size_t kDxcSkinningMatrixFloatCount = 16;

class SkinningUniformPacker {
public:
    // Draw and shadow uploads consume the packed view synchronously. Only the
    // storage survives the next pack, so a pose change never needs invalidation.
    std::span<const float> Pack(std::span<const Eigen::Affine3f> matrices) {
        // DXC uniforms store four 16-byte columns per affine transform. Copy
        // the three authored rows and leave every padding lane at zero.
        m_values.resize(matrices.size() * kDxcSkinningMatrixFloatCount);
        float* dst = m_values.data();
        for (const auto& affine : matrices) {
            Eigen::Map<Eigen::Matrix4f> matrix(dst);
            matrix.topRows<3>() = affine.matrix().topRows<3>();
            matrix.row(3).setZero();
            dst += kDxcSkinningMatrixFloatCount;
        }
        return m_values;
    }

private:
    std::vector<float> m_values;
};

} // namespace wallpaper
