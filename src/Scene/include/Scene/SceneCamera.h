#pragma once
#include <cstdint>
#include <vector>
#include <memory>
#include <Eigen/Dense>
#include "Core/Literals.hpp"

namespace wallpaper
{

class SceneNode;

class SceneCamera {
public:
    explicit SceneCamera(i32 width, i32 height, float near, float far)
        : m_width(width),
          m_height(height),
          m_aspect(m_width / m_height),
          m_nearClip(near),
          m_farClip(far),
          m_perspective(false) {}

    explicit SceneCamera(float aspect, float near, float far, float fov)
        : m_aspect(aspect), m_nearClip(near), m_farClip(far), m_fov(fov), m_perspective(true) {}

    SceneCamera(const SceneCamera&) = default;

    void Update();

    void AttatchNode(std::shared_ptr<SceneNode>,
                     const Eigen::Vector3d& canvas_center = Eigen::Vector3d::Zero());

    bool   IsPerspective() const { return m_perspective; }
    double Aspect() const { return m_aspect; }
    double Width() const { return m_width; }
    double Height() const { return m_height; }
    double NearClip() const { return m_nearClip; }
    double FarClip() const { return m_farClip; }
    double Fov() const { return m_fov; }

    void SetWidth(double value) {
        m_canvasScale.setZero();
        m_width  = value;
        m_aspect = m_width / m_height;
    }
    void SetHeight(double value) {
        m_canvasScale.setZero();
        m_height = value;
        m_aspect = m_width / m_height;
    }
    void SetAspect(double aspect) { m_aspect = aspect; }
    void SetFov(double value) { m_fov = value; }
    void SetNearClip(double value) { m_nearClip = value; }
    void SetFarClip(double value) { m_farClip = value; }
    void SetExplicitView(const Eigen::Vector3d& eye,
                         const Eigen::Vector3d& center,
                         const Eigen::Vector3d& up,
                         const Eigen::Vector3d& destination_offset = Eigen::Vector3d::Zero());
    void ClearExplicitView() { m_hasExplicitView = false; }
    // Scene camerashake adds the same translation to eye and center. Keep it off the authored
    // node/path pose so fill-mode framing and camera-layer origins stay stable.
    void SetShakeOffset(const Eigen::Vector3d& offset) { m_shakeOffset = offset; }
    Eigen::Vector3d ShakeOffset() const { return m_shakeOffset; }
    // Orthographic cameras normally derive a symmetric rectangle from width/height. Puppet
    // surfaces need an authored, asymmetric envelope because animation can extend beyond one edge
    // of the layer. Store that rectangle explicitly so the private raster and publication mesh use
    // exactly the same projection contract.
    void SetCanvasFrame(double width, double height, double zoom);
    void SetOrthographicViewRect(double left, double right, double bottom, double top);
    void ClearOrthographicViewRect() { m_hasExplicitOrthoRect = false; }
    bool HasOrthographicViewRect() const { return m_hasExplicitOrthoRect; }
    Eigen::Vector4d OrthographicViewRect() const {
        return { m_orthoLeft, m_orthoRight, m_orthoBottom, m_orthoTop };
    }

    Eigen::Vector3d GetPosition() const;
    Eigen::Vector3d GetDirection() const;
    Eigen::Vector3d GetUp() const;

    Eigen::Matrix4d GetViewMatrix() const;
    Eigen::Matrix4d GetProjectionMatrix() const { return m_projectionMat; }
    Eigen::Matrix4d GetViewProjectionMatrix() const;

    std::shared_ptr<SceneNode> GetAttachedNode() const { return m_node; }

    void Clone(const SceneCamera& cam) {
        m_width       = cam.m_width;
        m_height      = cam.m_height;
        m_aspect      = cam.m_aspect;
        m_canvasScale = cam.m_canvasScale;
        m_nearClip    = cam.m_nearClip;
        m_farClip     = cam.m_farClip;
        m_fov         = cam.m_fov;
        m_perspective = cam.m_perspective;
        m_hasExplicitView = cam.m_hasExplicitView;
        m_explicitEye = cam.m_explicitEye;
        m_explicitCenter = cam.m_explicitCenter;
        m_explicitUp = cam.m_explicitUp;
        m_explicitViewOffset = cam.m_explicitViewOffset;
        m_hasExplicitOrthoRect = cam.m_hasExplicitOrthoRect;
        m_orthoLeft = cam.m_orthoLeft;
        m_orthoRight = cam.m_orthoRight;
        m_orthoBottom = cam.m_orthoBottom;
        m_orthoTop = cam.m_orthoTop;
        m_shakeOffset = cam.m_shakeOffset;
    }

private:
    void CalculateViewProjectionMatrix();

    double m_width { 1.0f };
    double m_height { 1.0f };
    double m_aspect { 16.0f / 9.0f };
    Eigen::Vector2f m_canvasScale { Eigen::Vector2f::Zero() };
    double m_nearClip { 0.01f };
    double m_farClip { 1000.0f };
    double m_fov { 45.0f };
    bool   m_perspective;
    bool   m_hasExplicitView { false };
    Eigen::Vector3d m_explicitEye { Eigen::Vector3d::Zero() };
    Eigen::Vector3d m_explicitCenter { -Eigen::Vector3d::UnitZ() };
    Eigen::Vector3d m_explicitUp { Eigen::Vector3d::UnitY() };
    // Canvas framing translates the completed look-at destination, independently of the
    // authored eye and basis. Linked cameras retain that framing without changing frame uniforms.
    Eigen::Vector3d m_explicitViewOffset { Eigen::Vector3d::Zero() };
    bool   m_hasExplicitOrthoRect { false };
    double m_orthoLeft { -0.5 };
    double m_orthoRight { 0.5 };
    double m_orthoBottom { -0.5 };
    double m_orthoTop { 0.5 };
    Eigen::Vector3d m_shakeOffset { Eigen::Vector3d::Zero() };

    Eigen::Matrix4d m_viewMat { Eigen::Matrix4d::Identity() };
    Eigen::Matrix4d m_projectionMat { Eigen::Matrix4d::Identity() };
    Eigen::Matrix4d m_viewProjectionMat { Eigen::Matrix4d::Identity() };

    std::shared_ptr<SceneNode> m_node;
    // An orthographic camera layer moves relative to the canvas center. Keep that anchor
    // on the attachment so it cannot enter the layer transform or be inherited by children.
    Eigen::Vector3d m_nodeCanvasCenter { Eigen::Vector3d::Zero() };
};
} // namespace wallpaper
