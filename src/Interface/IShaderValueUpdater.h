#pragma once
#include "Core/Literals.hpp"
#include "Core/NoCopyMove.hpp"
#include "Core/MapSet.hpp"
#include "Scene/SceneDraw.h"

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

namespace wallpaper
{
class SceneNode;
class SceneCamera;
class SceneShader;
class SpriteAnimation;
struct SpriteProbeFrame;

using sprite_map_t    = Map<usize, SpriteAnimation>;
// The updater invokes this callback synchronously. The draw owns its uniform
// layout and the updater owns each value for the duration of the call.
using UpdateUniformOp = std::function<void(std::string_view, std::span<const float>)>;
using ExistsUniformOp = std::function<bool(std::string_view)>;

// Source rasterization selects geometry coordinates while retaining the same authored owner,
// animation palette and material data. This is draw state, never a second object transform.
// A source initializer samples the framebuffer with the aligned owner and incoming
// destination snapshot. A composition's later inverse-parent raster I does not enter that
// snapshot, and the private glyph camera only controls the subsequent glyph draw.
enum class ShaderModelSpace { Object, Geometry, LayerSnapshot };

struct ShaderUniformOverrides {
    std::string_view camera_name;
    // Some source-seed passes still write into an offscreen effect target owned by the node's
    // camera, but their shader samples screen-space data. Those passes need uniforms evaluated
    // against the live active camera without permanently changing the node's authored camera.
    bool             use_active_camera_for_uniforms { false };
    bool             use_active_camera_for_parallax { false };
    // A saved frame destination predates each layer's parallax displacement. Keep that
    // selection local to this draw while retaining the raw owner and current frame eye.
    bool             suppress_destination_parallax { false };
    ShaderModelSpace model_space { ShaderModelSpace::Object };
    // Frame vectors remain reflected inside private source/effect draws. Raster projection
    // follows the current destination, while effect snapshots follow the owner's incoming
    // destination before a private camera or composition child projection replaces it.
    bool             reflection_pass { false };
    bool             reflection_raster { false };
    bool             reflection_snapshot { false };
    // Empty selects scene state; a composition name selects its centered projection and
    // identity destination. Snapshots use the raw owner matrix, independently of the later
    // publication camera or the composition camera's attached inverse-owner transform.
    std::string_view effect_snapshot_camera;
    // The graph resolves command swaps and framebuffer copies for each invocation. Texture
    // dimensions must describe those exact bindings, even when another invocation of the
    // same authored material has since resolved a different FBO table.
    std::optional<std::span<const std::string>> textures;
    SpriteProbeFrame* spriteProbe { nullptr };
};

struct ShaderSkinningPose {
    // The matrices are immutable for the current prepared frame. Render passes must consume or copy
    // the span before the next PrepareFrame(), which is the only operation allowed to advance it.
    std::span<const Eigen::Affine3f> matrices;
    uint64_t                         revision { 0 };
    uint64_t                         frame_serial { 0 };
};

class IShaderValueUpdater : NoCopy, NoMove {
public:
    IShaderValueUpdater()          = default;
    virtual ~IShaderValueUpdater() = default;

    // Resource-affecting pose/surface preparation must finish before render-graph refresh. The
    // later FrameBegin hook remains the draw-phase boundary for uniform/cache consumers.
    virtual void PrepareFrame()                                                    = 0;
    virtual void FrameBegin()                                                      = 0;
    virtual void InitUniforms(const SceneDraw&, const ExistsUniformOp&)                  = 0;
    virtual void UpdateUniforms(const SceneDraw&, sprite_map_t&, const UpdateUniformOp&,
                                const ShaderUniformOverrides* overrides = nullptr) = 0;
    virtual void FrameEnd()                                                        = 0;

    // Projection-driven resources must use the same inherited-parent, attachment, and camera
    // parallax transform contract as shader uniforms. Exposing that matrix here keeps sizing code
    // independent from the concrete Wallpaper Engine updater implementation.
    virtual Eigen::Matrix4d ResolveModelTransformForProjection(
        const SceneDraw& draw, const SceneCamera* camera, bool apply_parallax) = 0;

    // Depth-only material passes need the exact palette selected for the visible material in the
    // same frame. Keeping this query on the updater interface prevents render backends from owning
    // or advancing Wallpaper Engine animation state.
    virtual std::optional<ShaderSkinningPose> SkinningPose(SceneNode* node) const = 0;

    virtual void MouseInput(double x, double y) = 0;
    virtual void SetTexelSize(float x, float y) = 0;
    virtual void SetScreenSize(i32 w, i32 h)    = 0;
};
} // namespace wallpaper
