#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace wallpaper
{
class SceneMesh;
class SceneMotionPath;

// A deformation maps an image or a laid-out text surface onto the path. Width and
// length are measured in the path's local coordinates, independently of texture size.
struct ScenePathDeformation {
    std::shared_ptr<const SceneMotionPath> path;
    int32_t source_id {};
    float width {};
    float length {};
    float progress { 1.0f };
    bool align_start { true };
    bool align_end { true };
};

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
    bool HasLength() const;
    Eigen::Matrix4d Transform(float progress, bool align) const;
    bool BuildStrip(SceneMesh& mesh, const ScenePathDeformation& deformation,
                    const std::array<float, 2>& size) const;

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
