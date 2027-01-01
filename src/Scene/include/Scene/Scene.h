#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <future>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "SceneTexture.h"
#include "SceneRenderTarget.h"
#include "SceneNode.h"
#include "SceneObject.h"
#include "SceneModelData.h"
#include "SceneLight.hpp"
#include "WPSceneScriptHost.hpp"
#include "WPTextLayer.hpp"
#include "WPUserProperties.hpp"

#include "Core/MapSet.hpp"
#include "Core/NoCopyMove.hpp"

namespace wallpaper
{
class ParticleSystem;
class ParticleSubSystem;
class IShaderValueUpdater;
class IImageParser;
struct Image;
struct ImageHeader;
struct SceneImageEffect;
namespace audio
{
class SoundManager;
class ScenePlaybackState;
}

namespace fs
{
class VFS;
}
class Scene : NoCopy, NoMove {
public:
    struct CameraPose {
        std::array<float, 3> eye { 0.0f, 0.0f, 1.0f };
        std::array<float, 3> center { 0.0f, 0.0f, 0.0f };
        std::array<float, 3> up { 0.0f, 1.0f, 0.0f };
    };

    struct CameraPathKeyframe {
        double timestamp { 0.0 };
        std::array<float, 3> eye { 0.0f, 0.0f, 1.0f };
        std::array<float, 3> center { 0.0f, 0.0f, 0.0f };
        std::array<float, 3> up { 0.0f, 1.0f, 0.0f };
        float zoom { 1.0f };
    };

    struct CameraPathSegment {
        // Camera paths retain pose and zoom on one scene-owned timeline. Both frame projections
        // consume the selected pose, while an active camera layer pauses the shared playback.
        std::string name;
        double      duration { 0.0 };
        std::vector<CameraPathKeyframe> keyframes;
    };

    // Image-layer runtime state now lives on the owning SceneObject; the alias keeps the
    // established Scene-facing type name for accessors and script-host call sites.
    using ImageLayerRuntimeState = SceneImageLayerRuntimeState;

    // Camera-layer runtime state now lives on the owning SceneObject; the alias keeps the
    // established Scene-facing type name for accessors and script-host call sites.
    using CameraLayerRuntimeState = SceneCameraLayerRuntimeState;

    struct LayerParentBinding {
        int32_t     parent_id { 0 };
        std::string attachment;
    };

    struct BloomSettings {
        // Bloom is a scene option in Wallpaper Engine. It must run after the whole layer tree has
        // produced `_rt_default`, so the render graph owns it as a dedicated global post-process
        // node instead of attaching it to any authored layer.
        bool                       enabled { false };
        float                      strength { 0.0f };
        float                      threshold { 1.0f };
        std::array<float, 3>       tint { 1.0f, 1.0f, 1.0f };
        // Authored HDR bloom metadata. Ultra/displayhdr host quality selects the HDR chain
        // when this flag is set; enabled quality stays on the LDR chain.
        bool                       hdr { false };
        float                      hdrStrength { 0.0f };
        float                      hdrThreshold { 1.0f };
        float                      hdrScatter { 1.0f };
        float                      hdrFeather { 0.0f };
        int32_t                    hdrIterations { 0 };
        std::shared_ptr<SceneNode> node;
        // Scene Bloom is a small post-process chain in Wallpaper Engine assets, not a single
        // shader. Keep the legacy `node` as the runtime-uniform anchor, and store the ordered
        // pass nodes plus their output targets so SceneToRenderGraph can reproduce the chain.
        std::vector<std::shared_ptr<SceneNode>> nodes;
        std::vector<std::string>                outputs;
        // Host post-processing quality: 0 disabled, 1 enabled, 2 ultra, 3 displayhdr.
        int                        quality { 1 };
        int                        built_quality { -1 };
    };

    // Dynamic layers must select the same shader stages as the initial scene.
    bool geometryShadersEnabled { true };

    // A single failed material can affect hundreds of instances. Keep the first
    // diagnostic for each shader visible even when other layers remain drawable.
    std::set<std::string> failedMaterialShaders;

    // HDR materials require both authored Bloom and HDR to be enabled when the scene loads.
    // Keep that initial eligibility separate from live Bloom properties: scripts can change
    // the post-process effect without changing an already compiled material's combinations
    // or descriptors. Host quality then selects the program family within that eligibility.
    // Attachment storage and output presentation remain separate decisions.
    bool hdrMaterialsEligible { false };
    static constexpr bool HdrMaterialsForQuality(int32_t postprocessing_quality,
                                                bool scene_hdr_eligible) {
        return scene_hdr_eligible && postprocessing_quality >= 2;
    }
    bool UsesHdrMaterials() const {
        return HdrMaterialsForQuality(bloom.quality, hdrMaterialsEligible);
    }

    enum class ParsedImageRequestState
    {
        Ready,
        Pending,
        Failed,
    };

    struct ParsedImageRequest {
        ParsedImageRequestState state { ParsedImageRequestState::Failed };
        std::shared_ptr<Image>  image;
    };

    Scene();
    ~Scene();

    // SceneObject is the authored layer identity: one per scene.json objects[] entry. The layer
    // parent/visibility/image-state accessors below are the behavior-facing API; they are backed
    // by the owning SceneObject instead of separate per-concern maps.
    SceneObject*       FindSceneObject(int32_t layer_id);
    const SceneObject* FindSceneObject(int32_t layer_id) const;
    SceneObject&       EnsureSceneObject(int32_t layer_id);
    void               DestroySceneObject(int32_t layer_id);
    void RetainLayerDestinationTargets(int32_t layer_id, std::array<std::string, 2> targets);
    void ReleaseLayerDestinationTargets(int32_t layer_id);
    void QueueDestinationChange(int32_t layer_id, const std::array<std::string, 2>& previous);
    // A missing result means the set of layers sharing a destination changed.
    std::optional<StringMap<std::string>> DestinationRenames() const;

    // Resolve any draw handle to its owning authored layer id. The node id is the single
    // back-reference: layer handles carry their authored id from parse, drawing-phase nodes
    // (detached effect sources, effect passes, the final composite) carry their owner's id, and
    // helper nodes (bloom, volumetrics) keep the default id 0, which callers treat as "no owner".
    int32_t LayerIdForNode(const SceneNode* node) const;

    // Sound-stream bookkeeping, backed by SceneObject::SoundHandle. Same semantics as the former
    // objectRuntimeSoundHandles map, including keeping a failed mount's 0 handle as "present".
    void                    SetLayerSoundHandle(int32_t layer_id, uint32_t handle);
    std::optional<uint32_t> GetLayerSoundHandle(int32_t layer_id) const;

    // Authored-config bookkeeping, backed by SceneObject::InitialConfigJson. Same semantics as
    // the former initialLayerConfigJson map; nullptr means no record.
    void               SetLayerInitialConfigJson(int32_t layer_id, std::string config_json);
    const std::string* GetLayerInitialConfigJson(int32_t layer_id) const;
    void               ClearAllLayerInitialConfigJson();

    // Layer-handle bookkeeping, backed by SceneObject's tri-state layer-node slot. Same semantics
    // as the former layerNodes map: HasLayerNodeSlot is the registration check (a slot may hold
    // nullptr for node-less sound layers), GetLayerNode returns nullptr both for an absent slot and
    // for a registered null handle, and FindLayerIdByNode is the reverse lookup over live handles
    // only.
    void       SetLayerNode(int32_t layer_id, SceneNode* node);
    SceneNode* GetLayerNode(int32_t layer_id) const;
    bool       HasLayerNodeSlot(int32_t layer_id) const;
    void       ClearAllLayerNodeSlots();
    int32_t    FindLayerIdByNode(const SceneNode* node) const;

    // Runtime light / particle-subsystem bookkeeping, backed by the owning SceneObject. Same
    // semantics as the former objectRuntime{Lights,ParticleSubsystems} maps: registration appends
    // a live pointer, an empty list means nothing is mounted (registration never stores an empty
    // entry), and the record dies with the SceneObject.
    void AddLayerRuntimeLight(int32_t layer_id, SceneLight* light);
    const std::vector<SceneLight*>& GetLayerRuntimeLights(int32_t layer_id) const;
    void AddLayerRuntimeParticleSubsystem(int32_t layer_id, ParticleSubSystem* subsystem);
    const std::vector<ParticleSubSystem*>&
    GetLayerRuntimeParticleSubsystems(int32_t layer_id) const;

    // Runtime draw-handle bookkeeping, backed by SceneObject::RuntimeNodes. Same semantics as the
    // former objectRuntimeNodes map: an empty list means the layer has no live draw handles (the
    // former map never stored an empty entry), and ClearLayerRuntimeNodes replaces the former
    // per-layer erase at the points where the nodes themselves are freed.
    void AddLayerRuntimeNode(int32_t layer_id, SceneNode* node);
    const std::vector<SceneNode*>& GetLayerRuntimeNodes(int32_t layer_id) const;
    void ClearLayerRuntimeNodes(int32_t layer_id);

    // Text-layer runtime-state bookkeeping, backed by SceneObject::TextRuntimeState. Same
    // semantics as the former textLayers map: registration overwrites the record, nullptr means
    // "not a registered text layer", and the record dies with the SceneObject.
    void SetTextLayerState(int32_t layer_id, TextLayerRuntimeState state);
    TextLayerRuntimeState*       FindTextLayerState(int32_t layer_id);
    const TextLayerRuntimeState* FindTextLayerState(int32_t layer_id) const;

    // Camera-layer runtime-state bookkeeping, backed by SceneObject::CameraRuntimeState. Same
    // semantics as the former cameraLayers map: registration overwrites the record, nullptr means
    // "not a camera layer", and records are never erased at runtime. The scene-wide precedence
    // order (cameraLayerOrder) stays on Scene because it is cross-layer state.
    void SetCameraLayerState(int32_t layer_id, CameraLayerRuntimeState state);
    CameraLayerRuntimeState*       FindCameraLayerState(int32_t layer_id);
    const CameraLayerRuntimeState* FindCameraLayerState(int32_t layer_id) const;
    bool HasCameraLayers() const { return ! cameraLayerOrder.empty(); }

    // Offscreen-dependency bookkeeping, backed by SceneObject::IsOffscreenDependencySource.
    // Marked once per layer from the parse-time dependency scan; unlike the former Scene-level
    // id set, the record dies with the SceneObject, so a dynamic layer that reuses a destroyed
    // dependency source's id starts clean instead of inheriting the stale exemption.
    void MarkLayerOffscreenDependencySource(int32_t layer_id);
    bool IsLayerOffscreenDependencySource(int32_t layer_id) const;

    // Render-order proxy queries, derived from authored parent bindings instead of parse-time
    // node tables. A layer's handle is a proxy node when it is root-owned for transform
    // correctness while its authored binding routes it under a parent (parent_id != 0 with no
    // attachment); the render graph then draws it at the parent's authored sibling position and
    // skips its physical root visit. Deriving at query time keeps the answers correct across
    // dynamic layer replacement and script-driven reparenting without stale-table maintenance.
    bool IsRenderOrderProxyNode(const SceneNode* node) const;
    std::vector<SceneNode*> RenderOrderProxyChildrenOf(const SceneNode* parent_node) const;

    void                SetLayerParentBinding(int32_t layer_id, int32_t parent_id,
                                              std::string attachment = {});
    LayerParentBinding  GetLayerParentBinding(int32_t layer_id) const;
    void                ClearLayerParentBinding(int32_t layer_id);
    std::vector<int32_t> GetLayerChildren(int32_t layer_id) const;

    void SetLayerLocalVisibility(int32_t layer_id, bool visible);
    bool GetLayerLocalVisibility(int32_t layer_id) const;
    bool IsLayerVisible(int32_t layer_id) const;
    void ApplyLayerVisibility(int32_t layer_id);
    void ApplyAllLayerVisibility();
    void UpdateModelCameraPath();
    double ResolveOrthographicCameraZoom();
    void UpdateCameraShake();
    Eigen::Vector3f FrameEyePosition() const;
    DirectionalShadowView ShadowCascadeView() const {
        const SceneCamera* camera = activeCamera;
        if (! modelPerspectiveCameraName.empty()) {
            auto it = cameras.find(modelPerspectiveCameraName);
            if (it != cameras.end() && it->second) {
                camera = it->second.get();
            }
        }
        if (camera == nullptr) return {};

        DirectionalShadowView view;
        view.eye          = camera->GetPosition().cast<float>();
        view.forward      = camera->GetDirection().cast<float>().normalized();
        view.orthographic = cameraOrthographic;
        return view;
    }
    void UpdateActiveCameraLayer();

    // User msaa.quality is remembered, but multisampling is enabled only when scene.json
    // objects[] contains a non-null "model" key.
    int EffectiveMsaaQuality() const { return has3dModels ? msaa.quality : 0; }
    int MsaaSampleCount() const { return msaa.SampleCount(has3dModels); }

    SceneImageEffect*       FindImageEffect(int32_t owner_layer_id, uint32_t effect_index);
    const SceneImageEffect* FindImageEffect(int32_t owner_layer_id, uint32_t effect_index) const;
    SceneImageEffect*       FindImageEffectById(int32_t owner_layer_id, int32_t effect_id);
    const SceneImageEffect* FindImageEffectById(int32_t owner_layer_id, int32_t effect_id) const;
    SceneImageEffectLayer*       FindImageEffectLayer(int32_t owner_layer_id);
    const SceneImageEffectLayer* FindImageEffectLayer(int32_t owner_layer_id) const;
    void                    RefreshImageSourceTextures();
    bool                    SetEffectLocalVisibility(int32_t owner_layer_id,
                                                     uint32_t effect_index, bool visible);
    bool                    SetEffectLocalVisibilityById(int32_t owner_layer_id,
                                                         int32_t effect_id, bool visible);

    struct RenderTargetClear {
        uint64_t sequence;
        std::string target;
        std::array<float, 4> color;
        int32_t owner_layer_id;
        int32_t effect_id;
        bool setup;
    };
    void QueueRenderTargetClear(std::string target, std::array<float, 4> color,
                                 int32_t owner_layer_id, int32_t effect_id, bool setup);
    const std::vector<RenderTargetClear>& PendingRenderTargetClears() const {
        return m_pending_render_target_clears;
    }
    void CommitRenderTargetClears(uint64_t through_sequence);

    std::shared_ptr<Image>  GetParsedImageIfReady(const std::string& texture_key);
    std::shared_ptr<Image>  ParseImageBlockingCached(const std::string& texture_key);
    ParsedImageRequest      RequestParsedImageAsync(const std::string& texture_key);
    void                    DropParsedImageCache(std::string_view texture_key);
    void                    ClearParsedImageCache();
    std::shared_ptr<const std::string> GetSystemTextureBinding(const std::string& name);
    void SetSystemTextureBinding(const std::string& name, const std::string& texture_key);
    using TextureKeyResolver = std::function<std::string(Scene&, std::string)>;
    std::shared_ptr<const std::optional<std::string>> RegisterUserTextureBinding(
        std::string property, std::string authored_key, std::optional<std::string> selected_key,
        TextureKeyResolver resolve, bool has_authored_input = true);
    struct UserTextureUpdate {
        bool accepted { true };
        bool rebuildMaterials { false };
    };
    // On failure the affected properties retain their last committed values in requested.
    UserTextureUpdate RefreshUserTextureBindings(UserPropertyMap& requested);
    void RegisterTextureFromHeader(const std::string& name, const ImageHeader& header);

    std::unordered_map<std::string, SceneTexture>      textures;
    StringMap<SceneRenderTarget> renderTargets;

    StringMap<std::shared_ptr<SceneCamera>> cameras;
    std::unordered_map<std::string, std::vector<std::string>>     linkedCameras;

    std::vector<std::unique_ptr<SceneLight>> lights;

    std::shared_ptr<SceneNode>           sceneGraph;
    std::unique_ptr<IShaderValueUpdater> shaderValueUpdater;
    std::unique_ptr<IImageParser>        imageParser;
    std::unique_ptr<fs::VFS>             vfs;
    std::unique_ptr<WPSceneScriptHost>   scriptHost;
    std::vector<WPSceneScriptRegistration> bindingRegistrations;
    std::vector<WPSceneScriptRegistration> scriptRegistrations;
    std::vector<WPSceneScriptRegistration> propertyAnimationRegistrations;
    std::vector<int32_t>                 layerOrder;
    // Only the main perspective draw can reorder transparent owners. Keep the graph's
    // order separate from the scene list used by scripts, compositions and reflections.
    bool                                 transparentSorting { false };
    std::vector<int32_t>                 transparentLayerOrder;
    // Authored objects by layer id. unique_ptr keeps SceneObject addresses stable so script-host
    // callers may hold pointers to an object's image runtime state across rehashes.
    std::unordered_map<int32_t, std::unique_ptr<SceneObject>> sceneObjects;
    SceneModelDataRegistry modelData;
    // Reverse index over live layer-handle nodes for FindLayerIdByNode. Scene scripts resolve a
    // handle node back to its layer id on every property write, so the reverse lookup must stay
    // O(1); the index is maintained by SetLayerNode, ClearAllLayerNodeSlots, and
    // DestroySceneObject, and only ever holds non-null registered handles.
    std::unordered_map<const SceneNode*, int32_t> layerNodeIndex;
    // First-registration order of camera layers; the bottom-most visible one wins as the active
    // view. Entries are appended once per layer id and never removed at runtime.
    std::vector<int32_t> cameraLayerOrder;
    std::unordered_map<std::string, int32_t> layerNameToId;
    UserPropertyMap                      userProperties;
    std::set<std::string>                dirtyImportedTextureKeys;
    std::unordered_set<std::string>      dirtyRenderTargetKeys;
    struct DestinationChange {
        std::array<std::string, 2> previous;
        std::array<std::string, 2> current;
    };
    std::unordered_map<int32_t, DestinationChange> pendingDestinationChanges;
    // Runtime imported images can replace their TextureCache allocation when dimensions or slot
    // layout change. Prepared passes keep copied Vulkan image/view handles, so they must rebind any
    // imported key whose CPU image changed before the next draw records uploads and executes.
    std::unordered_set<std::string>      dirtyImportedTextureResourceKeys;
    // Scene mutation records resource retirement candidates without destroying GPU storage.
    // The render thread drains them after completed prior use and graph replacement, before new
    // passes prepare their descriptors. Imported inputs are checked against the final retained
    // material references there: hidden owners keep their resources, and callbacks can reacquire
    // a candidate after it was queued. Named targets follow destination ownership separately.
    std::unordered_set<std::string>      pendingStaticTextureReleaseKeys;
    std::unordered_set<std::string>      pendingVideoTextureReleaseKeys;
    // The census releases images after their remaining sampling/command references end.
    // Destination slots independently end named-allocation eligibility at their last release.
    // Re-registering a released name queues its previous GPU allocation for replacement even
    // when live material readers will consume the new descriptor during graph preparation.
    std::unordered_set<std::string>      pendingRenderTargetRetirementKeys;
    std::unordered_set<std::string>      pendingRenderTargetReleaseKeys;
    // Direct text rerastering changes pass-owned atlas and mesh resources without naming a
    // render-target dependency, so text layers need their own resource-refresh dirty key set.
    std::unordered_set<int32_t>          dirtyTextLayerIds;
    // Hidden leaf text may have no layout yet. Coalesce visibility
    // changes so transient states in a property batch do not load fonts.
    std::unordered_set<int32_t> deferredTextLayerIds;
    bool                        deferredTextVisibilityDirty { false };
    std::string                 textLayoutError;
    bool                                 renderGraphDirty { false };
    bool                                 renderGraphResourcesDirty { false };
    bool                                 renderGraphTopologyDirty { false };
    bool                                 renderGraphAllResourcesDirty { false };
    // Wallpaper Engine scene scripts can pause and resume video textures independently from layer
    // visibility. Keep the desired playback state on the scene so the script host can update it
    // during the QuickJS tick while the Vulkan video cache consumes the same state on the render
    // thread before polling GStreamer.
    std::unordered_map<std::string, bool> videoTexturePaused;
    // stop() is stronger than pause(): authors use it for finished intro videos that should stop
    // consuming decoder/upload work entirely. Keep it separate from pause so play() can clear the
    // stopped state while pause() can still preserve the current decoded frame.
    std::unordered_set<std::string>        videoTextureStopped;
    // Wallpaper Engine exposes getVideoTexture().setCurrentTime() as an imperative decoder
    // command rather than a persistent property. Store pending seeks separately from pause state so
    // scripts can queue a seek during init before the render graph has created the video cache
    // entry, and let the Vulkan render thread erase each request only after the matching decoder
    // has accepted it.
    std::unordered_map<std::string, double> videoTextureSeekRequests;
    // Playback rate is a persistent IVideoTexture property. QuickJS writes the desired value here,
    // and the Vulkan render thread applies it to the matching GStreamer entries before polling the
    // next decoded frame.
    std::unordered_map<std::string, double> videoTextureRates;
    std::unordered_map<std::string, bool> videoTextureLoops;
    // A naturally completed nonlooping video remains stopped even if its persistent pause value
    // is false. Only a new play() command may restart it; keep commands until the decoder exists.
    std::unordered_set<std::string> videoTexturePlayRequests;
    // Decoder timing belongs to GStreamer, while scripts execute before the render-thread poll.
    // Publish a coherent previous-frame snapshot instead of exposing pipeline objects across the
    // script/render boundary. Only requested keys are queried so unrelated video wallpapers pay no
    // synchronous position/duration query cost.
    VideoTextureRuntimeStates videoTextureRuntimeStates;

    std::string scene_id { "unknown_id" };
    // Utility material selection reads the containing scene's authored version, including for
    // layers created after loading.
    uint32_t authoredVersion { 0 };

    bool first_frame_ok { false };

    SceneMesh default_effect_mesh;

    std::unique_ptr<ParticleSystem> paritileSys;
    audio::SoundManager*            soundManager { nullptr };
    std::shared_ptr<audio::ScenePlaybackState> soundPlayback;
    std::array<float, 2>            mousePositionNormalized { 0.5f, 0.5f };
    bool                            cursorLeftDown { false };

    SceneCamera* activeCamera;
    std::shared_ptr<SceneNode> defaultGlobalCameraNode;
    double                     defaultGlobalCameraZoom { 1.0 };
    int32_t                    activeCameraLayerId { 0 };
    std::string                modelPerspectiveCameraName;
    // The authored scene pose is independent of the mutable frame camera. Layer selection and
    // path playback may replace the effective view, but must not overwrite the pose selected when
    // neither applies.
    CameraPose                     authoredCameraPose;
    std::vector<CameraPathSegment> modelCameraPathSegments;
    bool                           modelCameraPathEnabled { false };
    int32_t                        activeModelCameraPathSegment { -1 };
    // Playback time belongs to the path, not the scene: camera-layer ownership pauses it.
    // Only the frame preparation path sample advances this clock, after publishing the pose.
    double                         modelCameraPathTime { 0.0 };
    // Keep the sampled pose outside either mutable frame camera. A selected layer can replace
    // either view without losing the path state needed by a later release or another consumer.
    // Orthographic projection additionally consumes the scalar from that same sample.
    CameraPose                     cameraPathPose;
    float                          cameraPathZoom { 1.0f };

    i32                  ortho[2] { 1920, 1080 }; // w, h
    // The authored canvas and the physical renderer output are independent. Text bridge
    // projection uses the final pixel extent after fill-mode framing, while layout, cameras, and
    // effect sampling continue to use authored scene units.
    std::array<uint32_t, 2> physicalOutputExtent { 0u, 0u };
    bool                 clearEnabled { true };
    std::array<float, 3> clearColor { 1.0f, 1.0f, 1.0f };
    std::array<float, 3> ambientColor { 0.2f, 0.2f, 0.2f };
    std::array<float, 3> skylightColor { 0.3f, 0.3f, 0.3f };
    BloomSettings        bloom;
    // The reflection quality setting gates the mirrored producer pass that populates
    // _rt_Reflection. The render target stays registered when receivers exist.
    bool                 reflectionsEnabled { true };
    void SetReflectionsEnabled(bool enabled) {
        // Keep disable events even when quality is re-enabled before another frame is
        // submitted. An existing mip history still needs its requested reset before
        // either traversal can sample it; graph construction must not consume the event.
        if (reflectionsEnabled && !enabled) ++m_reflection_disable_revision;
        reflectionsEnabled = enabled;
    }
    uint64_t ReflectionDisableRevision() const { return m_reflection_disable_revision; }
    // A graph containing FBO swaps plans command bindings from the admitted owner sequence.
    // Parent or owner visibility changes must rebuild that plan before the next submission,
    // even when two invocations cancel their swaps and leave persistent history unchanged.
    bool                 effectCommandPlanUsesVisibility { false };

    struct VolumetricLightPass {
        SceneLight*                light { nullptr };
        std::shared_ptr<SceneNode> back;
        std::shared_ptr<SceneNode> front;
        std::shared_ptr<SceneNode> fullscreen;
    };

    // volumetricsfront QUALITY + (SHADOW||COOKIE): 12/24/32/64 vs 2/3/5/8.
    static int VolumetricRaySampleCount(int quality, bool shadow_or_cookie) {
        if (quality <= 0) return 0;
        if (shadow_or_cookie) {
            if (quality >= 4) return 64;
            if (quality >= 3) return 32;
            if (quality >= 2) return 24;
            return 12;
        }
        if (quality >= 4) return 8;
        if (quality >= 3) return 5;
        if (quality >= 2) return 3;
        return 2;
    }

    struct VolumetricSettings {
        // QUALITY combo is the host enum 1–4. Disabled (0) skips the entire graph
        // and allocates no volumetric render targets.
        int  quality { 2 };
        int  built_quality { -1 };
        bool active { false };
        std::vector<VolumetricLightPass>          lights;
        std::vector<std::shared_ptr<SceneNode>>   nodes;
        std::vector<std::string>                  outputs;
        std::shared_ptr<SceneNode>                blur_h;
        std::shared_ptr<SceneNode>                blur_v;
        std::shared_ptr<SceneNode>                combine;
    };

    VolumetricSettings   volumetrics;

    struct ShadowSettings {
        // Shadows quality: disabled=0, low=1, medium=2 (default), high=3, ultra=4.
        int  quality { 2 };
        int  built_quality { -1 };
        bool atlas_active { false };
    };
    ShadowSettings       shadows;

    struct MsaaSettings {
        // MSAA quality values: none=0, x2=1, x4=2, x8=3. Sample count is 1 << quality. quality is
        // the user-requested value; pass has3dModels into SampleCount().
        int quality { 1 };
        int built_quality { -1 };
        // Device-clamped sample count written by the Vulkan backend. 0 means not yet queried.
        int device_samples { 0 };

        static int RequestedSampleCount(int quality) {
            if (quality <= 0) return 1;
            if (quality >= 3) return 8;
            return 1 << quality;
        }

        int SampleCount(bool has_3d_models) const {
            const int q = has_3d_models ? quality : 0;
            if (q <= 0) return 1;
            if (device_samples > 0) return device_samples;
            return RequestedSampleCount(q);
        }
    };
    MsaaSettings         msaa;

    struct TextureResolutionSettings {
        // generalSettings.resolution: 0=full (High Quality), 1=half (High
        // Performance), 2=auto. Independent of Low/Medium/High/Ultra quality
        // presets.
        int      quality { 0 };
        bool     drop_mip0 { false };
        uint32_t output_width { 0 };
        uint32_t output_height { 0 };
        uint64_t epoch { 1 };
    };
    TextureResolutionSettings textureResolution;
    int videoUpscale { 0 };
    int imageUpscale { 0 };

    void ApplyTextureResolution(int quality, uint32_t output_width, uint32_t output_height);
    void ApplyTextureResolutionForCurrentOutput();
    void PrepareParsedImageForGpu(Image& image);
    std::array<i32, 4> EffectiveImportedTextureResolution(const SceneTexture& texture) const;
    // The MSAA model-presence gate is true when any objects[] entry has a non-null "model" field.
    // An "image": "models/foo.json" entry is not a model.
    bool                 has3dModels { false };

    struct LightingInventory {
        int point { 0 };
        int spot { 0 };
        int directional { 0 };
        int tube { 0 };
        std::vector<char> point_shadow;
        std::vector<char> spot_shadow;
        std::vector<char> spot_cookie;
        std::string       cookie_texture;
        std::vector<char> directional_shadow;
    };
    LightingInventory    lighting;
    bool                 cameraParallax { false };
    float                cameraParallaxAmount { 0.0f };
    float                cameraParallaxDelay { 0.0f };
    float                cameraParallaxMouseInfluence { 0.0f };
    bool                 cameraOrthographic { true };
    // Script/property access addresses the raw scene values, not a raster camera. Camera-layer
    // selection and the per-frame FOV limit must never write back into these properties,
    // including while a layer owns the view. Defaults match the scene-general schema; parsing
    // supplies authored values.
    struct GeneralProjectionSettings {
        float fov { 50.0f };
        float perspectiveOverrideFov { 95.0f };
        float nearClip { 0.01f };
        float farClip { 10000.0f };
    };
    GeneralProjectionSettings generalProjection;
    bool                 cameraShake { false };
    float                cameraShakeAmplitude { 0.5f };
    float                cameraShakeRoughness { 1.0f };
    float                cameraShakeSpeed { 3.0f };
    double               textRenderScale { 1.0 };

    double elapsingTime { 0.0f }, frameTime { 0.0f };
    uint64_t frameSerial { 0 };
    void AdvanceSpriteAnimations();
    void   PassFrameTime(double t) {
          ++frameSerial;
          frameTime = t;
          elapsingTime += t;
    }

    bool HasTargetedResourceRefresh() const {
        return renderGraphResourcesDirty && !renderGraphTopologyDirty &&
               !renderGraphAllResourcesDirty &&
               (!dirtyRenderTargetKeys.empty() || !dirtyImportedTextureResourceKeys.empty() ||
                !dirtyTextLayerIds.empty());
    }

    // Render targets can be transient. After the last reader releases a name,
    // a new lookup may return another image from the same effect chain. During
    // a partial refresh keep every unaffected binding on its compiled image.
    bool NeedsRenderTargetRefresh(const std::string& key) const {
        return !HasTargetedResourceRefresh() || dirtyRenderTargetKeys.contains(key);
    }

    void MarkRenderGraphResourcesDirty() {
        // Global resource refreshes are still available for broad image-layer edits whose affected
        // render-target set is not known locally. Clearing the selective target set here makes the
        // renderer intentionally refresh every prepared pass instead of accidentally treating a
        // previous text-bridge target as the only dirty dependency.
        renderGraphDirty = true;
        renderGraphResourcesDirty = true;
        renderGraphAllResourcesDirty = true;
        dirtyRenderTargetKeys.clear();
        dirtyImportedTextureResourceKeys.clear();
        dirtyTextLayerIds.clear();
    }

    void MarkRenderTargetResourcesDirty(std::string render_target_key) {
        // Text bridges resize like particle-owned resources: the graph topology stays stable and
        // only passes that write or sample the changed render target need their framebuffer and
        // descriptor handles refreshed. Keeping this target list explicit prevents one clock tick
        // from refreshing every unrelated wallpaper effect pass.
        renderGraphDirty = true;
        renderGraphResourcesDirty = true;
        if (!renderGraphAllResourcesDirty && !render_target_key.empty()) {
            dirtyRenderTargetKeys.insert(std::move(render_target_key));
        }
    }

    void MarkImportedTextureResourcesDirty(std::string imported_texture_key) {
        // Keep imported-image rebinding selective. Media thumbnails affect only the passes that
        // sample their system texture keys; refreshing every prepared pass would turn a cover
        // change into a scene-wide resource rebuild.
        renderGraphDirty = true;
        renderGraphResourcesDirty = true;
        if (!renderGraphAllResourcesDirty && !imported_texture_key.empty()) {
            dirtyImportedTextureResourceKeys.insert(std::move(imported_texture_key));
        }
    }

    void MarkTextLayerResourcesDirty(int32_t layer_id) {
        // Direct text layers can change glyph atlas textures and vertex meshes while keeping the
        // same render target. Track the owning layer separately so the renderer refreshes the exact
        // TextPass before the next frame upload instead of discovering the atlas change during draw.
        renderGraphDirty = true;
        renderGraphResourcesDirty = true;
        if (!renderGraphAllResourcesDirty && layer_id != 0) {
            dirtyTextLayerIds.insert(layer_id);
        }
    }

    void MarkRenderGraphTopologyDirty() {
        // Topology rebuilds are the heavy path: the set of render passes or runtime scene nodes
        // changed, so the renderer must rebuild the graph structure and recreate its resources.
        // A topology change also implies a resource refresh, so both flags rise together here.
        renderGraphDirty = true;
        renderGraphResourcesDirty = true;
        renderGraphTopologyDirty = true;
    }

    void ClearRenderGraphDirty() {
        renderGraphDirty = false;
        renderGraphResourcesDirty = false;
        renderGraphTopologyDirty = false;
        renderGraphAllResourcesDirty = false;
        pendingDestinationChanges.clear();
        dirtyRenderTargetKeys.clear();
        dirtyImportedTextureResourceKeys.clear();
        dirtyTextLayerIds.clear();
    }

    void UpdateLinkedCamera(const std::string& name) {
        if (linkedCameras.count(name) != 0) {
            auto& cams = linkedCameras.at(name);
            for (auto& cam : cams) {
                if (cameras.count(cam) != 0) {
                    cameras.at(cam)->Clone(*cameras.at(name));
                    cameras.at(cam)->Update();
                }
            }
        }
    }

private:
    bool ApplyEffectLocalVisibility(SceneImageEffect& effect, bool visible);

    // Count destination slots independently of pass/material readers. A setup operation drops
    // both old slots before interning its replacements, including an unchanged shared name.
    std::unordered_map<int32_t, std::array<std::string, 2>> m_layer_destination_targets;
    std::unordered_map<std::string, std::size_t> m_destination_target_references;

    // Script/setup calls precede GPU work. Retain their ordered target references until an
    // actual submission acknowledges the recorded prefix, independently of owner visibility,
    // graph warm-up and deletion callbacks. Later requests keep their own sequence numbers.
    uint64_t m_render_target_clear_sequence { 0 };
    std::vector<RenderTargetClear> m_pending_render_target_clears;

    uint64_t m_reflection_disable_revision { 0 };
    std::unordered_map<std::string, std::shared_ptr<std::string>> m_system_texture_bindings;

    struct UserTextureBinding {
        std::string property;
        std::string authoredKey;
        std::weak_ptr<std::optional<std::string>> selection;
        TextureKeyResolver resolve;
        bool hasAuthoredInput;
    };
    // Only material consumers own a selection. A discarded program variant or destroyed owner
    // must not keep receiving texture updates; copied resident materials share its live handle.
    // The resolver carries the parser's immutable key policy, independently of material lifetime.
    std::vector<UserTextureBinding> m_user_texture_bindings;

    struct PendingParsedImageRequest {
        std::future<std::shared_ptr<Image>>    future;
        std::chrono::steady_clock::time_point  started_at;
    };

    std::shared_ptr<Image> CacheParsedImageResultLocked(
        const std::string& texture_key,
        std::shared_ptr<Image> image,
        std::chrono::steady_clock::time_point started_at,
        const char* success_event,
        const char* failure_event);

    mutable std::mutex m_parsed_image_mutex;
    std::unordered_map<std::string, std::shared_ptr<Image>> m_parsed_image_cache;
    std::unordered_map<std::string, PendingParsedImageRequest> m_pending_parsed_images;
    std::unordered_set<std::string> m_failed_parsed_images;
};
} // namespace wallpaper
