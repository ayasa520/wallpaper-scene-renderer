#pragma once

#include <Eigen/Core>
#include <vector>

namespace wallpaper
{
// A layer path is a chain of cubic curves in the source layer's local coordinates.
// All followers share the distance table and retain their own playback clocks.
class SceneMotionPath {
public:
    enum class Mode { Automatic, Mirrored, Free, Linear };

    struct Point {
        Eigen::Vector3f position { Eigen::Vector3f::Zero() };
        Eigen::Vector3f incoming { Eigen::Vector3f::Zero() };
        Eigen::Vector3f outgoing { Eigen::Vector3f::Zero() };
        Mode mode { Mode::Automatic };
    };

    SceneMotionPath(std::vector<Point> points, bool closed, int quality);
    Eigen::Matrix4d Transform(float progress, bool align) const;

private:
    struct Sample {
        Eigen::Vector3f position;
        Eigen::Vector3f tangent;
        float           distance;
    };
    void Append(const Eigen::Vector3f& position, const Eigen::Vector3f& tangent);
    std::vector<Sample> m_samples;
    bool                m_closed;
};
} // namespace wallpaper
