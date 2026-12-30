#include "SceneWallpaper.hpp"
#include "SceneWallpaperSurface.hpp"

#include "Core/Determinism.hpp"
#include "Utils/AssetComparison.h"
#include "Utils/Logging.h"
#include "Looper/Looper.hpp"

#include "Timer/FrameTimer.hpp"
#include "Utils/FpsCounter.h"
#include "WPSceneParser.hpp"
#include "WPSceneScriptMedia.hpp"
#include "WPTextLayer.hpp"
#include "WPUserProperties.hpp"
#include "Scene/Scene.h"
#include "Particle/ParticleSystem.h"
#include "Interface/IShaderValueUpdater.h"

#include "Fs/VFS.h"
#include "Fs/PhysicalFs.h"
#include "Fs/SharedAssetsFs.h"
#include "WPPkgFs.hpp"

#include "Audio/SoundManager.h"

#include "RenderGraph/RenderGraph.hpp"

#include "VulkanRender/Msaa.hpp"
#include "VulkanRender/SceneToRenderGraph.hpp"
#include "VulkanRender/VulkanRender.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <malloc.h>
#include <atomic>
#include <exception>
#include <future>
#include <optional>
#include <utility>
#include <vector>

using namespace wallpaper;

#define CASE_CMD(cmd) \
    case CMD::CMD_##cmd: handle_##cmd(msg); break;
#define MHANDLER_CMD(cmd) void handle_##cmd(const std::shared_ptr<looper::Message>& msg)
#define MHANDLER_CMD_IMPL(cl, cmd) \
    void impl_##cl::handle_##cmd(const std::shared_ptr<looper::Message>& msg)
#define CALL_MHANDLER_CMD(cmd, msg) handle_##cmd(msg)

namespace
{
constexpr int64_t SCENE_MEDIA_APPLY_SLOW_THRESHOLD_US  = 16000;
constexpr int64_t SCENE_RENDER_GRAPH_SLOW_THRESHOLD_US = 16000;

void TrimHeap() { malloc_trim(0); }

#if WESCENE_ENABLE_DIAGNOSTICS
// Trace successful reads at the shared mount. Project overrides, optional
// existence checks and shader-cache hits do not count as shared file reads.
class SharedAssetTrace final : public fs::Fs {
public:
    explicit SharedAssetTrace(std::unique_ptr<fs::Fs> source) : m_source(std::move(source)) {}

    bool Contains(std::string_view path) const override { return m_source->Contains(path); }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view path) override {
        auto stream = m_source->Open(path);
        if (stream) LOG_INFO("SceneSharedAsset: %.*s", static_cast<int>(path.size()), path.data());
        return stream;
    }
    std::shared_ptr<fs::IBinaryStreamW> OpenW(std::string_view path) override {
        return m_source->OpenW(path);
    }
private:
    std::unique_ptr<fs::Fs> m_source;
};
#endif

template<typename T>
void AddMsgCmd(looper::Message& msg, T cmd) {
    msg.setInt32("cmd", (int32_t)cmd);
}
template<typename T>
std::shared_ptr<looper::Message> CreateMsgWithCmd(const std::shared_ptr<looper::Handler>& handler,
                                                  T                                       cmd) {
    auto msg = looper::Message::create(static_cast<uint32_t>(cmd), handler);
    AddMsgCmd(*msg, cmd);
    return msg;
}

bool MediaThumbnailChanged(const std::shared_ptr<WPSceneScriptMediaState>& previous,
                           const std::shared_ptr<WPSceneScriptMediaState>& next) {
    if (previous == next) return false;
    if (! previous || ! next) return true;

    return previous->has_thumbnail != next->has_thumbnail ||
           previous->thumbnail_width != next->thumbnail_width ||
           previous->thumbnail_height != next->thumbnail_height ||
           previous->thumbnail_rgba != next->thumbnail_rgba ||
           previous->previous_thumbnail_width != next->previous_thumbnail_width ||
           previous->previous_thumbnail_height != next->previous_thumbnail_height ||
           previous->previous_thumbnail_rgba != next->previous_thumbnail_rgba;
}

void PopulatePreviousMediaThumbnail(const std::shared_ptr<WPSceneScriptMediaState>& previous,
                                    const std::shared_ptr<WPSceneScriptMediaState>& next) {
    if (! next) return;

    if (! next->has_thumbnail) {
        next->previous_thumbnail_width  = 0;
        next->previous_thumbnail_height = 0;
        next->previous_thumbnail_rgba.clear();
        return;
    }

    const bool previous_has_current_thumbnail =
        previous != nullptr && previous->has_thumbnail && previous->thumbnail_width > 0 &&
        previous->thumbnail_height > 0 && ! previous->thumbnail_rgba.empty();
    const bool current_thumbnail_changed = previous == nullptr ||
                                           previous->thumbnail_width != next->thumbnail_width ||
                                           previous->thumbnail_height != next->thumbnail_height ||
                                           previous->thumbnail_rgba != next->thumbnail_rgba;

    if (previous_has_current_thumbnail && current_thumbnail_changed) {
        // Wallpaper Engine's `$mediaPreviousThumbnail` is derived from the last committed current
        // thumbnail, not from an authored JSON field. Supplying it here gives blend-gradient
        // transition passes real old-cover pixels while keeping JavaScript payloads focused on the
        // active track metadata.
        next->previous_thumbnail_width  = previous->thumbnail_width;
        next->previous_thumbnail_height = previous->thumbnail_height;
        next->previous_thumbnail_rgba   = previous->thumbnail_rgba;
    } else if (previous != nullptr) {
        // Metadata-only updates should keep the old previous texture stable so a later thumbnail
        // change still transitions from the last visible cover instead of an empty transparent
        // placeholder.
        next->previous_thumbnail_width  = previous->previous_thumbnail_width;
        next->previous_thumbnail_height = previous->previous_thumbnail_height;
        next->previous_thumbnail_rgba   = previous->previous_thumbnail_rgba;
    }
}

std::string DescribeUserPropertyForLog(const UserPropertyMap& properties, std::string_view name) {
    // Reused scene switches are sensitive to the exact user-property snapshot
    // that MainHandler holds when PROPERTY_SOURCE triggers parsing.  This compact
    // formatter gives switch logs enough detail to prove whether a tracked combo
    // such as hrbigb2 was staged as the intended string value.
    const auto iter = properties.find(std::string(name));
    if (iter == properties.end()) return "missing";

    if (const auto* string_value = std::get_if<std::string>(&iter->second.value)) {
        return std::string("string:") + *string_value;
    }

    const auto* shader_value = std::get_if<ShaderValue>(&iter->second.value);
    if (shader_value == nullptr) return "unknown";

    std::string description = "shader:[";
    for (size_t index = 0; index < shader_value->size(); index++) {
        if (index != 0) description += ",";
        description += std::to_string((*shader_value)[index]);
        if (index >= 3 && shader_value->size() > 4) {
            description += ",...";
            break;
        }
    }
    description += "]";
    return description;
}

std::string DescribeUserPropertyKeysForLog(const UserPropertyMap& properties) {
    // Live user-property debugging must stay independent from individual wallpapers. A compact
    // key list at the SceneWallpaper boundary proves that the C++ bridge delivered a payload,
    // while the material-uniform logs prove which registered bindings consumed it.
    std::string description = "[";
    size_t      count       = 0;
    for (const auto& [name, _] : properties) {
        if (count != 0) description += ",";
        description += name;
        count++;
        if (count >= 12 && properties.size() > count) {
            description += ",...";
            break;
        }
    }
    description += "]";
    return description;
}

struct OffscreenExportReconfigureRequest {
    uint32_t                      width { 0 };
    uint32_t                      height { 0 };
    TexTiling                     tiling { TexTiling::LINEAR };
    ExternalFrameExportMode       export_mode { ExternalFrameExportMode::DMA_BUF };
    uint32_t                      export_drm_fourcc { 0 };
    std::vector<uint64_t>         export_drm_modifiers;
    ExternalFrameMemoryPreference memory_preference {
        ExternalFrameMemoryPreference::Default
    };
    std::promise<bool>            result;
};

} // namespace

namespace wallpaper
{
class RenderHandler;

// A path can be reloaded several times while the preceding render graph is
// still being retired. Keep completion and failure attached to that particular
// load, including failures discovered during script initialization.
struct SceneLoad {
    enum State { Pending, Loaded, Failed };
    std::atomic<State> state { Pending };
    bool retry_user_textures { false };
};

struct LiveProperties {
    UserPropertyMap values;
    bool            retry_user_textures { false };
    bool            rebuild_materials { false };
};

class MainHandler : public looper::Handler {
public:
    enum class CMD
    {
        CMD_LOAD_SCENE,
        CMD_RENDER_READY,
        CMD_SET_PROPERTY,
        CMD_STOP,
        CMD_FIRST_FRAME,
        CMD_LOAD_FAILED,
        CMD_PROPERTIES_APPLIED,
        CMD_FLUSH,
        CMD_NO
    };

public:
    MainHandler();
    virtual ~MainHandler();

    bool init();
    void stopWorkers();
    auto renderHandler() const { return m_render_handler; }
    bool inited() const { return m_inited; }

public:
    void onMessageReceived(const std::shared_ptr<looper::Message>& msg) override {
        int32_t cmd_int = (int32_t)CMD::CMD_NO;
        if (msg->findInt32("cmd", &cmd_int)) {
            CMD cmd = static_cast<CMD>(cmd_int);
            switch (cmd) {
                CASE_CMD(SET_PROPERTY);
                CASE_CMD(LOAD_SCENE);
                CASE_CMD(RENDER_READY);
                CASE_CMD(STOP);
                CASE_CMD(FIRST_FRAME);
                CASE_CMD(LOAD_FAILED);
                CASE_CMD(PROPERTIES_APPLIED);
            case CMD::CMD_FLUSH:
                if constexpr (diagnostics::Enabled) handle_FLUSH(msg);
                break;
            default: break;
            }
        }
    }

    void        sendRenderReady();
    void        sendFirstFrameOk(const std::shared_ptr<SceneLoad>&);
    void        sendLoadFailure(const std::shared_ptr<SceneLoad>&, const std::string& reason);
    void        sendPropertiesApplied(const std::shared_ptr<LiveProperties>&);
    auto        loadState() const { return m_load.load()->state.load(); }
    bool        isGenGraphviz() const { return m_gen_graphviz; }

private:
    void loadScene();
    void reportLoadError(const char* reason) const;

    MHANDLER_CMD(LOAD_SCENE);
    MHANDLER_CMD(RENDER_READY);
    MHANDLER_CMD(SET_PROPERTY);
    MHANDLER_CMD(STOP);
    MHANDLER_CMD(FIRST_FRAME);
    MHANDLER_CMD(LOAD_FAILED);
    MHANDLER_CMD(PROPERTIES_APPLIED);
    MHANDLER_CMD(FLUSH);

private:
    bool m_inited { false };
    bool m_render_ready { false };
    bool m_staged_scene_load { false };
    bool m_reload_after_properties { false };
    bool m_retry_user_textures { false };
    std::shared_ptr<LiveProperties> m_pending_properties;
    std::atomic<std::shared_ptr<SceneLoad>> m_load { std::make_shared<SceneLoad>() };
    bool m_loaded_hdr_materials_eligible { false };
    std::optional<bool> m_loaded_material_hdr;
    std::optional<int32_t> m_loaded_shadow_material_quality;

    std::string                              m_assets;
    bool                                     m_builtin_shaders { true };
    std::string                              m_source;
    std::string                              m_cache_path;
    UserPropertyMap                          m_user_properties;
    std::shared_ptr<WPSceneScriptMediaState> m_media_state;
    std::shared_ptr<std::vector<float>>      m_audio_samples;
    bool                                     m_gen_graphviz { false };
    bool                                     m_reflections_enabled { true };
    int32_t                                  m_volumetrics_quality { 2 };
    int32_t                                  m_shadows_quality { 2 };
    int32_t                                  m_postprocessing_quality { 1 };
    int32_t                                  m_antialiasing_quality { 1 };
    int32_t                                  m_video_upscale { 0 };
    int32_t                                  m_image_upscale { 0 };
    int32_t                                  m_texture_resolution_quality { 0 };

    WPSceneParser                        m_scene_parser;
    std::unique_ptr<audio::SoundManager> m_sound_manager;
    FirstFrameCallback                   m_first_frame_callback;
    SceneLoadErrorCallback               m_load_error_callback;

private:
    std::shared_ptr<looper::Looper> m_main_loop;
    std::shared_ptr<looper::Looper> m_render_loop;
    std::shared_ptr<RenderHandler>  m_render_handler;
};
// for macro
using impl_MainHandler = MainHandler;

class RenderHandler : public looper::Handler {
public:
    enum class CMD
    {
        CMD_INIT_VULKAN,
        CMD_MOUSE_INPUT,
        CMD_MOUSE_LEFT_BUTTON,
        CMD_SET_SCENE,
        CMD_APPLY_USER_PROPERTIES,
        CMD_APPLY_MEDIA_STATE,
        CMD_APPLY_AUDIO_SAMPLES,
        CMD_SET_FPS,
        CMD_SET_FILLMODE,
        CMD_SET_REFLECTIONS,
        CMD_SET_VOLUMETRICS,
        CMD_SET_SHADOWS,
        CMD_SET_POSTPROCESSING,
        CMD_SET_ANTIALIASING,
        CMD_SET_UPSCALE,
        CMD_SET_TEXTURE_RESOLUTION,
        CMD_SET_SPEED,
        CMD_SET_OFFSCREEN_RELEASE_CALLBACK,
        CMD_SET_OFFSCREEN_READY_CALLBACK,
        CMD_RECONFIGURE_OFFSCREEN_EXPORT,
        CMD_STOP,
        CMD_DRAW,
        CMD_FLUSH,
        CMD_NO
    };
    MainHandler& main_handler;
    RenderHandler(MainHandler& m)
        : main_handler(m), m_render(std::make_unique<vulkan::VulkanRender>()) {}
    virtual ~RenderHandler() {
        frame_timer.Stop();
        if (m_render && m_rg) {
            m_render->clearLastRenderGraph(true);
        }
        m_rg.reset();
        m_scene.reset();
        m_applied_media_state.reset();
        if (m_render) {
            m_render->destroy();
            m_render.reset();
        }
        TrimHeap();
    }

    void onMessageReceived(const std::shared_ptr<looper::Message>& msg) override {
        int32_t cmd_int = (int32_t)CMD::CMD_NO;
        if (msg->findInt32("cmd", &cmd_int)) {
            CMD cmd = static_cast<CMD>(cmd_int);
            switch (cmd) {
                CASE_CMD(DRAW);
                CASE_CMD(STOP);
                CASE_CMD(MOUSE_INPUT);
                CASE_CMD(MOUSE_LEFT_BUTTON);
                CASE_CMD(SET_FPS);
                CASE_CMD(SET_FILLMODE);
                CASE_CMD(SET_REFLECTIONS);
                CASE_CMD(SET_VOLUMETRICS);
                CASE_CMD(SET_SHADOWS);
                CASE_CMD(SET_POSTPROCESSING);
                CASE_CMD(SET_ANTIALIASING);
                CASE_CMD(SET_UPSCALE);
                CASE_CMD(SET_TEXTURE_RESOLUTION);
                CASE_CMD(SET_SCENE);
                CASE_CMD(APPLY_USER_PROPERTIES);
                CASE_CMD(APPLY_MEDIA_STATE);
                CASE_CMD(APPLY_AUDIO_SAMPLES);
                CASE_CMD(SET_SPEED);
                CASE_CMD(SET_OFFSCREEN_RELEASE_CALLBACK);
                CASE_CMD(SET_OFFSCREEN_READY_CALLBACK);
                CASE_CMD(RECONFIGURE_OFFSCREEN_EXPORT);
                CASE_CMD(INIT_VULKAN);
            case CMD::CMD_FLUSH:
                if constexpr (diagnostics::Enabled) handle_FLUSH(msg);
                break;
            default: break;
            }
        }
    }

    // Initialization runs on the render thread. A consumer polling for the
    // first export must never observe a partially constructed swapchain.
    enum class InitState { Pending, Ready, Failed };
    bool vulkanInitFailed() const {
        return m_init_state.load(std::memory_order_acquire) == InitState::Failed;
    }
    bool userTextureRetryPending() const {
        return m_retry_user_textures.load(std::memory_order_acquire);
    }
    ExSwapchain* exSwapchain() const {
        return m_init_state.load(std::memory_order_acquire) == InitState::Ready
            ? m_render->exSwapchain() : nullptr;
    }

    bool renderInited() const { return m_render->inited(); }

    WPSceneParser::RenderOptions renderOptions(int32_t quality, int32_t shadows,
                                               int32_t volumetrics) const {
        return { .output_extent = { m_output_width, m_output_height },
                 .postprocessing_quality = quality,
                 .geometry_shaders = m_render->supportsGeometryShaders(),
                 .shadows_quality = shadows,
                 .volumetrics_quality = volumetrics };
    }

private:
    bool RejectSceneOnReadError(bool finish) {
        if (!m_scene->vfs) return false;
        auto error = finish ? m_scene->vfs->FinishTrackingReads() : m_scene->vfs->FirstReadError();
        if (error.empty()) error = m_scene->textLayoutError;
        if (error.empty()) return false;
        if (m_rg) m_render->clearLastRenderGraph(true);
        m_rg.reset();
        m_scene.reset();
        m_applied_media_state.reset();
        main_handler.sendLoadFailure(m_load, error);
        return true;
    }

    void RefreshRenderGraphIfNeeded() {
        if (! m_scene || ! m_scene->renderGraphDirty) return;

        // Timing is diagnostic work too; removing the log alone would retain clock reads.
        std::chrono::steady_clock::time_point started_at;
        if constexpr (diagnostics::Enabled) started_at = std::chrono::steady_clock::now();
        // Imported allocations are already current at this frame boundary. Refresh source
        // metadata and then its named-source readers before deciding whether descriptors alone
        // suffice: a same-key dimension change can require new destination slots and projection.
        // No GPU work is submitted between these CPU updates and the graph's resource handoff.
        m_scene->RefreshImageSourceTextures();
        PrepareImageEffectUpscaling(*m_scene);
        const bool requires_topology_rebuild = m_rg == nullptr || m_scene->renderGraphTopologyDirty;
        if (m_rg) {
            if (requires_topology_rebuild) {
                // Effect visibility changes the destination sequence and its final writer. Like
                // dynamic object edits and render-feature changes, it diffs the new graph against
                // the resident graph so unaffected prepared passes retain their Vulkan state.
            } else {
                // Minute-level effect text updates only resize existing offscreen resources.
                // Reusing the compiled graph topology while recreating pass-owned GPU resources
                // avoids the old "full graph rebuild" hitch where every static mesh buffer in the
                // scene was torn down even though the pass list itself had not changed.
                m_render->clearRenderGraphResources();
            }
        }
        if (requires_topology_rebuild) {
            m_rg = sceneToRenderGraph(*m_scene);
        }
        // Custom shader uniforms are written during pass preparation and uploaded before the first
        // draw after a graph rebuild. Keep the framebuffer-relative camera dimensions current
        // before preparing passes, otherwise the first uploaded UBO can still contain the project's
        // native orthographic aspect and only correct itself on the following frame.
        m_render->UpdateCameraFillMode(*m_scene, m_fillmode);
        m_render->compileRenderGraph(*m_scene, *m_rg, ! requires_topology_rebuild);
        m_scene->ClearRenderGraphDirty();
        if constexpr (diagnostics::Enabled) {
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - started_at).count();
            if (elapsed_us >= SCENE_RENDER_GRAPH_SLOW_THRESHOLD_US) {
                LOG_INFO("SceneWallpaper: render graph rebuild slow duration=%.2fms mode=%s",
                         elapsed_us / 1000.0,
                         requires_topology_rebuild ? "topology" : "resources");
            }
        }
    }

    MHANDLER_CMD(MOUSE_INPUT) {
        float x { 0.5f };
        float y { 0.5f };
        if (! msg->findFloat("x", &x) || ! msg->findFloat("y", &y)) return;

        m_mouse_pos.store(std::array { x, y });
        if (! m_scene) return;

        m_scene->mousePositionNormalized = { x, y };
        m_scene->shaderValueUpdater->MouseInput(x, y);
        m_scene->paritileSys->SetMousePos(x, y);
        if (m_scene->scriptHost) {
            m_scene->scriptHost->HandleCursorMove();
        }
    }
    MHANDLER_CMD(MOUSE_LEFT_BUTTON) {
        bool down { false };
        if (! msg->findBool("down", &down)) return;

        m_cursor_left_down.store(down);
        if (! m_scene) return;

        m_scene->cursorLeftDown = down;
        if (m_scene->scriptHost) {
            m_scene->scriptHost->HandleCursorButton(down);
        }
    }
    MHANDLER_CMD(APPLY_AUDIO_SAMPLES) {
        std::shared_ptr<std::vector<float>> audio_samples;
        if (! msg->findObject("value", &audio_samples) || ! m_scene || ! m_scene->scriptHost ||
            ! audio_samples)
            return;

        m_scene->scriptHost->ApplyAudioSamples(*audio_samples);
    }
    MHANDLER_CMD(STOP) {
        bool stop { false };
        if (msg->findBool("value", &stop)) {
            if (m_render) {
                m_render->setPaused(stop);
            }
            if (stop)
                frame_timer.Stop();
            else
                frame_timer.Run();
        }
    }
    MHANDLER_CMD(APPLY_USER_PROPERTIES) {
        std::shared_ptr<LiveProperties> update;
        if (!msg->findObject("value", &update) || !update) return;
        if (m_scene) {
            const auto textures = m_scene->RefreshUserTextureBindings(update->values);
            update->retry_user_textures = !textures.accepted;
            update->rebuild_materials = textures.rebuildMaterials;
            m_retry_user_textures.store(update->retry_user_textures, std::memory_order_release);
        }
        const bool apply = m_scene && !update->rebuild_materials &&
            (!update->retry_user_textures || update->values != m_scene->userProperties);
        if (apply) m_scene->userProperties = update->values;
        main_handler.sendPropertiesApplied(update);
        if (!apply) return;
        LOG_INFO("SceneWallpaper: render thread applying live user-properties count=%zu keys=%s",
                 m_scene->userProperties.size(),
                 DescribeUserPropertyKeysForLog(m_scene->userProperties).c_str());
        if (m_scene->scriptHost) {
            m_scene->scriptHost->ApplyUserProperties(m_scene->userProperties, false);
        }
    }
    MHANDLER_CMD(APPLY_MEDIA_STATE) {
        std::shared_ptr<WPSceneScriptMediaState> media_state;
        if (! msg->findObject("value", &media_state)) return;
        if (! m_scene || ! m_scene->scriptHost || ! media_state) return;

        const bool thumbnail_changed = MediaThumbnailChanged(m_applied_media_state, media_state);
        const bool render_graph_dirty_before = m_scene->renderGraphDirty;
        std::chrono::steady_clock::time_point started_at;
        if constexpr (diagnostics::Enabled) started_at = std::chrono::steady_clock::now();
        m_scene->scriptHost->ApplyMediaState(*media_state);
        const bool render_graph_dirty_after = m_scene->renderGraphDirty;
        m_applied_media_state               = media_state;

        if (thumbnail_changed && ! render_graph_dirty_after) {
            LOG_INFO("SceneScript: media state applied without render graph rebuild");
        } else if (! render_graph_dirty_before && render_graph_dirty_after) {
            LOG_INFO("SceneScript: media state requested render graph rebuild");
        }

        if constexpr (diagnostics::Enabled) {
            const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - started_at).count();
            if (elapsed_us >= SCENE_MEDIA_APPLY_SLOW_THRESHOLD_US) {
                LOG_INFO("SceneScript: media state apply slow duration=%.2fms thumbnail-changed=%s "
                         "render-graph-dirty-before=%s after=%s title='%s' artist='%s'",
                         elapsed_us / 1000.0,
                         thumbnail_changed ? "true" : "false",
                         render_graph_dirty_before ? "true" : "false",
                         render_graph_dirty_after ? "true" : "false",
                         media_state->title.c_str(),
                         media_state->artist.c_str());
            }
        }
    }
    MHANDLER_CMD(DRAW) {
        frame_timer.FrameBegin();
        if (m_rg) {
            // Lockstep capture owns the clock: every draw advances the scene by the configured
            // fixed step so frame N always shows the same scene time, independent of how long the
            // GPU or the harness took. Production keeps the measured-duration clock.
            const bool   lockstep   = determinism::LockstepEnabled();
            const double frame_time = (lockstep ? determinism::FixedFrameTime(
                                                      1.0 / std::max<double>(
                                                                1.0, frame_timer.RequiredFps()))
                                                : frame_timer.IdeaTime()) *
                                      m_speed;
            m_scene->PassFrameTime(frame_time);
            if (lockstep) {
                ++m_lockstep_draw_count;
                LOG_INFO("SceneLockstep: draw=%llu scene-time=%.6f dt=%.6f",
                         static_cast<unsigned long long>(m_lockstep_draw_count),
                         m_scene->elapsingTime,
                         frame_time);
            }
            // Scene camerashake is a view-space translation of the authored camera. Apply it after
            // the clock advances and before scripts/parallax/fill-mode read camera position.
            m_scene->UpdateCameraShake();
            if (m_scene->scriptHost) {
                m_scene->scriptHost->FrameBegin(frame_time);
            }
            // Visibility and text can both change several times in one
            // update. Only materialize the final visible set, before the
            // graph refresh consumes glyph pages and bridge dimensions.
            ResolveVisibleTextLayouts(*m_scene);
            if (!m_scene->textLayoutError.empty() && RejectSceneOnReadError(false)) {
                frame_timer.FrameEnd();
                return;
            }
            m_scene->AdvanceSpriteAnimations();
            // Parallax and puppet state can change the projected size of a text bridge. Advance that
            // resource-affecting state before UpdateCameraFillMode() recomputes backing extents and
            // before a resource-only graph refresh prepares resized framebuffers.
            m_scene->shaderValueUpdater->PrepareFrame();
            // Wallpaper Engine scene scripts are allowed to mutate an ancestor of an authored
            // camera layer (the Sonic wallpaper rotates CameraBoneMoveMesh, which owns Camera_0).
            // PrepareFrame() has also completed this frame's puppet and camera-path updates, so
            // rebuild the active perspective camera from the final routed world matrix before
            // camera-dependent uniforms or render passes are prepared. Without this handoff the
            // scene graph reports the new roll while SceneCamera keeps its parse-time view/up
            // vectors, making the authored mouse tilt invisible in the rendered frame.
            m_scene->UpdateActiveCameraLayer();
            // Property animations update camera-layer zoom/origin through the script host before
            // shader uniforms are refreshed. Reapplying the renderer-side fill-mode camera
            // framing here keeps those animated camera values in monitor-relative coordinates
            // instead of letting the animation path snap the shared global camera back to the
            // project's native aspect until a later resize/fill-mode event repairs it.
            m_render->UpdateCameraFillMode(*m_scene, m_fillmode);
            // Imported images must finish their TextureCache allocation decision before prepared
            // passes copy the resulting Vulkan image/view handles. A media transition can change
            // either thumbnail's dimensions, which replaces that key's allocation. Refreshing the
            // pass first makes correctness depend on whichever pass happens to parse the dirty key
            // first and leaves the explicit imported-texture phase capable of replacing it again.
            // Keeping allocation, rebinding, upload recording, and execution in this order gives
            // every consumer one coherent resource generation in the submitted frame.
            m_render->refreshImportedTextures(*m_scene);
            RefreshRenderGraphIfNeeded();

            // A first update can select a font or texture that was never
            // referenced during initialization. Reject the load before the
            // first frame or any of the scene's audio channels are published.
            if (!m_scene->first_frame_ok && RejectSceneOnReadError(true)) {
                frame_timer.FrameEnd();
                return;
            }

            // LOG_INFO("frame info, fps: %.1f, frametime: %.1f", 1.0f, 1000.0f*m_scene->frameTime);
            m_scene->shaderValueUpdater->FrameBegin();
            {
                auto pos = m_mouse_pos.load();
                m_scene->paritileSys->SetMousePos(pos[0], pos[1]);
            }
            if (m_scene->paritileSys->NeedsAudioSpectrum()) {
                // Particle responses consume the same normalized 16-band snapshot as SceneScript
                // and stock audio shaders. A missing source is cleared to zero-strength response;
                // mode zero remains the explicit authored bypass.
                const auto spectrum = m_scene->scriptHost
                    ? m_scene->scriptHost->GetAudioSpectrum(kParticleAudioBandCount)
                    : SceneAudioSpectrum {};
                m_scene->paritileSys->SetAudioSpectrum(spectrum.left, spectrum.right);
            }
            m_scene->paritileSys->Emitt();

            m_render->drawFrame(*m_scene);

            m_scene->shaderValueUpdater->FrameEnd();
            // fps_counter.RegisterFrame();

            if (! m_scene->first_frame_ok) {
                m_scene->first_frame_ok = true;
                // Audio requests may have been mounted on the loading thread several seconds
                // before this frame. Publish this scene's channels only after the normal script
                // update and frame submission, preserving their requested gain/playback state.
                // The scene-owned latch also prevents an old frame from releasing a newer load.
                m_scene->soundPlayback->Publish();
                main_handler.sendFirstFrameOk(m_load);
            }
        }
        frame_timer.FrameEnd();
    }
    MHANDLER_CMD(FLUSH) {
        // Second half of the two-looper barrier: by the time this message is dequeued, every
        // message the main looper forwarded ahead of it (property, media, audio and playback
        // state) and every message posted directly to this looper before the barrier was
        // requested (pointer input, scene install) has been handled.
        std::shared_ptr<std::promise<void>> barrier;
        if (msg->findObject("barrier", &barrier) && barrier) barrier->set_value();
    }
    MHANDLER_CMD(SET_FPS) {
        int32_t fps;
        if (msg->findInt32("value", &fps)) frame_timer.SetRequiredFps(static_cast<u16>(fps));
    }
    MHANDLER_CMD(SET_FILLMODE) {
        int32_t value;
        if (msg->findInt32("value", &value)) {
            const bool changed = m_fillmode != static_cast<FillMode>(value);
            m_fillmode = static_cast<FillMode>(value);
            if (m_scene && renderInited()) {
                m_render->UpdateCameraFillMode(*m_scene, m_fillmode);
                if (changed && (m_scene->videoUpscale || m_scene->imageUpscale))
                    m_scene->MarkRenderGraphResourcesDirty();
            }
        }
    }
    MHANDLER_CMD(SET_REFLECTIONS) {
        bool enabled { true };
        if (! msg->findBool("value", &enabled) || ! m_scene) return;
        if (m_scene->reflectionsEnabled == enabled) return;
        m_scene->SetReflectionsEnabled(enabled);
        // Enabling the reflected invocation changes the ordered effect-command stream before
        // the main draw. Rebuild its bindings while retaining the registered reflection target.
        m_scene->MarkRenderGraphTopologyDirty();
        LOG_INFO("SceneWallpaper: reflections %s (draw sequence rebuilt, RT kept)",
                 enabled ? "enabled" : "disabled");
    }
    MHANDLER_CMD(SET_VOLUMETRICS) {
        int32_t quality { 2 };
        if (! msg->findInt32("value", &quality) || ! m_scene) return;
        quality = std::clamp(quality, 0, 4);
        if (m_scene->volumetrics.quality == quality &&
            m_scene->volumetrics.built_quality == quality)
            return;
        m_scene->volumetrics.quality = quality;
        if (m_scene->vfs) {
            ConfigureSceneVolumetrics(*m_scene, *m_scene->vfs);
        }
        m_scene->MarkRenderGraphTopologyDirty();
        LOG_INFO("SceneWallpaper: volumetrics quality=%d (rebuild graph)", quality);
    }
    MHANDLER_CMD(SET_SHADOWS) {
        int32_t quality { 2 };
        if (! msg->findInt32("value", &quality) || ! m_scene) return;
        quality = std::clamp(quality, 0, 4);
        if (m_scene->shadows.quality == quality && m_scene->shadows.built_quality == quality &&
            m_scene->volumetrics.built_quality == m_scene->volumetrics.quality)
            return;
        m_scene->shadows.quality = quality;
        if (m_scene->vfs) {
            ConfigureSceneVolumetrics(*m_scene, *m_scene->vfs);
        }
        m_scene->MarkRenderGraphTopologyDirty();
        LOG_INFO("SceneWallpaper: shadows quality=%d (rebuild graph)", quality);
    }
    MHANDLER_CMD(SET_POSTPROCESSING) {
        int32_t quality { 1 };
        if (! msg->findInt32("value", &quality) || ! m_scene) return;
        quality = std::clamp(quality, 0, 3);
        if (m_scene->bloom.quality == quality && m_scene->bloom.built_quality == quality) return;
        m_scene->bloom.quality = quality;
        if (m_scene->vfs) {
            ConfigureSceneBloom(*m_scene, *m_scene->vfs);
        }
        m_scene->MarkRenderGraphTopologyDirty();
        LOG_INFO("SceneWallpaper: postprocessing quality=%d (rebuild graph)", quality);
    }
    MHANDLER_CMD(SET_ANTIALIASING) {
        int32_t quality { 1 };
        if (! msg->findInt32("value", &quality) || ! m_scene) return;
        quality = std::clamp(quality, 0, 3);
        const int effective = m_scene->has3dModels ? quality : 0;
        if (m_scene->msaa.quality == quality && m_scene->msaa.built_quality == effective) return;
        m_scene->msaa.quality        = quality;
        m_scene->msaa.device_samples = 0;
        ConfigureSceneMsaa(*m_scene);
        m_scene->MarkRenderGraphResourcesDirty();
        LOG_INFO("SceneWallpaper: antialiasing requested=%d effective=%d samples=%d has3d=%s "
                 "(refresh resources)",
                 quality,
                 m_scene->EffectiveMsaaQuality(),
                 m_scene->MsaaSampleCount(),
                 m_scene->has3dModels ? "true" : "false");
    }
    MHANDLER_CMD(SET_UPSCALE) {
        int32_t video {}, image {};
        if (!m_scene || !msg->findInt32("video", &video) || !msg->findInt32("image", &image))
            return;
        if (m_scene->videoUpscale == video && m_scene->imageUpscale == image) return;
        m_scene->videoUpscale = video;
        m_scene->imageUpscale = image;
        m_scene->MarkRenderGraphResourcesDirty();
    }
    MHANDLER_CMD(SET_TEXTURE_RESOLUTION) {
        int32_t quality { 0 };
        if (! msg->findInt32("value", &quality) || ! m_scene) return;
        quality = std::clamp(quality, 0, 2);
        if (m_scene->textureResolution.quality == quality) return;
        m_scene->textureResolution.quality = quality;
        m_scene->ApplyTextureResolutionForCurrentOutput();
    }
    MHANDLER_CMD(SET_SCENE) {
        if (msg->findObject("scene", &m_scene)) {
            msg->findObject("load", &m_load);
            m_retry_user_textures.store(m_load->retry_user_textures, std::memory_order_release);
            // Per-frame particle emission draws from this thread's random engine. Restart it at
            // the same seed for every scene so a lockstep capture replays the same emission
            // sequence from frame one regardless of what rendered before.
            determinism::SeedThreadRandom();
            m_lockstep_draw_count = 0;
            std::shared_ptr<WPSceneScriptMediaState> media_state;
            std::shared_ptr<std::vector<float>>      audio_samples;
            msg->findObject("media_state", &media_state);
            msg->findObject("audio_samples", &audio_samples);

            // Scene text arrives with authoring geometry already resolved by WPSceneParser. Keep
            // that authored density for later rerasterization; desktop render scale must not
            // rebuild glyphs or enlarge effect ping-pong.
            m_scene->textRenderScale = 1.0;
            LOG_INFO("SceneLoad: stage=script-host-begin scripts=%zu",
                     m_scene->scriptRegistrations.size());
            m_scene->scriptHost = std::make_unique<WPSceneScriptHost>(
                m_scene.get(), static_cast<int32_t>(m_output_width),
                static_cast<int32_t>(m_output_height));
            for (const auto& registration : m_scene->bindingRegistrations) {
                m_scene->scriptHost->RegisterPropertyBinding(registration);
            }
            for (const auto& registration : m_scene->propertyAnimationRegistrations) {
                m_scene->scriptHost->RegisterPropertyAnimation(registration);
            }
            for (const auto& registration : m_scene->scriptRegistrations) {
                m_scene->scriptHost->RegisterPropertyScript(registration);
            }
            LOG_INFO("SceneLoad: stage=script-initialize-begin");
            m_scene->scriptHost->Initialize();
            LOG_INFO("SceneLoad: stage=script-initialize-complete");
            if (media_state) {
                m_scene->scriptHost->ApplyMediaState(*media_state);
                m_applied_media_state = std::move(media_state);
            }
            if (audio_samples) {
                m_scene->scriptHost->ApplyAudioSamples(*audio_samples);
            }
            // Output metadata is already available to module and init callbacks. Deliver the
            // initial resize event after their initialization, preserving the ordering needed
            // by scripts that allocate their callback state in init.
            m_scene->scriptHost->ResizeScreen(static_cast<int32_t>(m_output_width),
                                              static_cast<int32_t>(m_output_height));

            // Initial media replay happens after the parser has sized image owners and their
            // private targets from authored textures. Resolve those changed sources before the
            // first graph is warmed or compiled, using the same dependency-ordered setup as a
            // later media update. Otherwise graph compilation binds the new image but clears
            // its pending refresh with old display geometry, source cards and target extents.
            // Unchanged descriptors remain inert, preserving script-authored sizes and history.
            m_scene->RefreshImageSourceTextures();
            if (m_scene->imageUpscale || m_scene->videoUpscale) {
                // Destination slots are part of graph identity. Resolve the
                // actual camera crop before selecting them for the first draw.
                m_render->UpdateCameraFillMode(*m_scene, m_fillmode);
                PrepareImageEffectUpscaling(*m_scene);
            }

            if (m_rg) {
                m_render->clearLastRenderGraph(true);
                m_rg.reset();
            }
            // Scene initialization can select a different font, load another
            // material or create a layer. Keep dependency checking alive until
            // those callbacks and the initial media bindings have run.
            if (RejectSceneOnReadError(false)) return;
            LOG_INFO("SceneLoad: stage=pipeline-warmup-begin");
            {
                auto warmup_rg = sceneToPipelineWarmupRenderGraph(*m_scene);
                m_render->warmupRenderGraphPipelines(*m_scene, *warmup_rg);
            }
            LOG_INFO("SceneLoad: stage=pipeline-warmup-complete");
            m_rg = sceneToRenderGraph(*m_scene);

            if (main_handler.isGenGraphviz()) m_rg->ToGraphviz("graph.dot");
            // The initial render graph compile performs the first uniform write and immediately
            // submits the dynamic-buffer upload. Apply fill mode first so scene switches do not
            // show a one-frame native-aspect projection before draw-time uniform refreshes catch
            // up.
            m_render->UpdateCameraFillMode(*m_scene, m_fillmode);
            LOG_INFO("SceneLoad: stage=graph-compile-begin");
            m_render->compileRenderGraph(*m_scene, *m_rg, false);
            LOG_INFO("SceneLoad: stage=graph-compile-complete");
            m_scene->ClearRenderGraphDirty();

            auto pos                         = m_mouse_pos.load();
            m_scene->mousePositionNormalized = pos;
            m_scene->cursorLeftDown          = m_cursor_left_down.load();
            m_scene->shaderValueUpdater->MouseInput(pos[0], pos[1]);
            m_scene->paritileSys->SetMousePos(pos[0], pos[1]);
            m_scene->scriptHost->HandleCursorMove();
            if (RejectSceneOnReadError(false)) return;
            if constexpr (diagnostics::Enabled)
                m_load->state.store(SceneLoad::Loaded, std::memory_order_release);
        }
    }
    MHANDLER_CMD(SET_SPEED) { msg->findFloat("value", &m_speed); }
    MHANDLER_CMD(SET_OFFSCREEN_RELEASE_CALLBACK) {
        std::shared_ptr<vulkan::OffscreenFrameReleaseCallback> callback;
        if (msg->findObject("value", &callback) && callback) {
            m_render->setOffscreenFrameReleaseCallback(*callback);
        } else {
            m_render->setOffscreenFrameReleaseCallback({});
        }
    }
    MHANDLER_CMD(SET_OFFSCREEN_READY_CALLBACK) {
        std::shared_ptr<vulkan::OffscreenFrameReadyCallback> callback;
        if (msg->findObject("value", &callback) && callback) {
            m_render->setOffscreenFrameReadyCallback(*callback);
        } else {
            m_render->setOffscreenFrameReadyCallback({});
        }
    }
    MHANDLER_CMD(RECONFIGURE_OFFSCREEN_EXPORT) {
        std::shared_ptr<OffscreenExportReconfigureRequest> request;
        if (!msg->findObject("request", &request) || !request) return;

        bool ok = false;
        try {
            ok = m_render->reconfigureOffscreenExport(request->width,
                                                      request->height,
                                                      request->tiling,
                                                      request->export_mode,
                                                      request->export_drm_fourcc,
                                                      request->export_drm_modifiers,
                                                      request->memory_preference);
        } catch (...) {
            ok = false;
        }
        if (ok) {
            const bool extent_changed = m_output_width != request->width ||
                                        m_output_height != request->height;
            m_output_width  = request->width;
            m_output_height = request->height;
            if (m_scene && extent_changed) {
                // Resize callbacks observe the new screen-target metadata and
                // projection through the existing scene. Refresh GPU bindings on
                // the next draw after these callbacks have finished, preserving
                // fixed targets, script state and the current camera-path cursor.
                m_render->resizeSceneOutput(*m_scene, m_fillmode);
                if (m_scene->scriptHost) {
                    m_scene->scriptHost->ResizeScreen(static_cast<int32_t>(m_output_width),
                                                      static_cast<int32_t>(m_output_height));
                }
            }
        }
        request->result.set_value(ok);
    }
    MHANDLER_CMD(INIT_VULKAN) {
        std::shared_ptr<RenderInitInfo> info;
        if (msg->findObject("info", &info)) {
            m_render_scale  = std::max(1.0, info->render_scale);
            m_output_width  = info->width;
            m_output_height = info->height;
            const bool ready = m_render->init(*info);
            m_init_state.store(ready ? InitState::Ready : InitState::Failed, std::memory_order_release);
            if (ready) main_handler.sendRenderReady();
        }
    }

public:
    FrameTimer frame_timer;
    FpsCounter fps_counter;

private:
    std::shared_ptr<Scene>                   m_scene { nullptr };
    std::shared_ptr<SceneLoad>               m_load;
    std::shared_ptr<WPSceneScriptMediaState> m_applied_media_state;
    float                                    m_speed { 1.0f };
    double                                   m_render_scale { 1.0 };
    // Physical wallpaper output extent, forwarded to scene scripts as engine.screenResolution.
    // Distinct from the authored canvas (scene ortho / engine.canvasSize).
    uint32_t                                 m_output_width { 1920 };
    uint32_t                                 m_output_height { 1080 };
    std::atomic<bool>                        m_cursor_left_down { false };
    // Draws since the current scene was installed; only maintained in lockstep mode.
    uint64_t                                 m_lockstep_draw_count { 0 };

    std::atomic<InitState> m_init_state { InitState::Pending };
    std::atomic<bool> m_retry_user_textures { false };
    std::unique_ptr<vulkan::VulkanRender> m_render;
    std::unique_ptr<rg::RenderGraph>      m_rg { nullptr };

    FillMode m_fillmode { FillMode::ASPECTCROP };

    std::atomic<std::array<float, 2>> m_mouse_pos { std::array { 0.5f, 0.5f } };
};
} // namespace wallpaper

SceneWallpaper::SceneWallpaper(): m_main_handler(std::make_shared<MainHandler>()) {}
SceneWallpaper::~SceneWallpaper() {
    // Message delivery temporarily owns its handler. Join while the scene still
    // holds the main handler so the last dispatch cannot take over GPU teardown
    // after the host has returned from shutdown.
    m_main_handler->stopWorkers();
}

bool SceneWallpaper::inited() const { return m_main_handler->inited(); }

bool SceneWallpaper::init() { return m_main_handler->init(); }

void SceneWallpaper::initVulkan(const RenderInitInfo& info) {
    m_offscreen                             = info.offscreen;
    std::shared_ptr<RenderInitInfo> sp_info = std::make_shared<RenderInitInfo>(info);
    auto                            msg =
        CreateMsgWithCmd(m_main_handler->renderHandler(), RenderHandler::CMD::CMD_INIT_VULKAN);
    msg->setObject("info", sp_info);
    msg->post();
}

bool SceneWallpaper::vulkanInitFailed() const {
    return m_main_handler->renderHandler()->vulkanInitFailed();
}

bool SceneWallpaper::userTextureRetryPending() const {
    return m_main_handler->renderHandler()->userTextureRetryPending();
}

void SceneWallpaper::setOffscreenFrameReleaseCallback(
    vulkan::OffscreenFrameReleaseCallback callback) {
    auto msg = CreateMsgWithCmd(m_main_handler->renderHandler(),
                                RenderHandler::CMD::CMD_SET_OFFSCREEN_RELEASE_CALLBACK);
    msg->setObject("value",
                   std::make_shared<vulkan::OffscreenFrameReleaseCallback>(
                       std::move(callback)));
    msg->post();
}

void SceneWallpaper::setOffscreenFrameReadyCallback(
    vulkan::OffscreenFrameReadyCallback callback) {
    auto msg = CreateMsgWithCmd(m_main_handler->renderHandler(),
                                RenderHandler::CMD::CMD_SET_OFFSCREEN_READY_CALLBACK);
    msg->setObject("value",
                   std::make_shared<vulkan::OffscreenFrameReadyCallback>(
                       std::move(callback)));
    msg->post();
}

bool SceneWallpaper::reconfigureOffscreenExport(
    uint32_t width,
    uint32_t height,
    TexTiling tiling,
    ExternalFrameExportMode export_mode,
    uint32_t export_drm_fourcc,
    const std::vector<uint64_t>& export_drm_modifiers,
    ExternalFrameMemoryPreference memory_preference) {
    auto request = std::make_shared<OffscreenExportReconfigureRequest>();
    request->width = width;
    request->height = height;
    request->tiling = tiling;
    request->export_mode = export_mode;
    request->export_drm_fourcc = export_drm_fourcc;
    request->export_drm_modifiers = export_drm_modifiers;
    request->memory_preference = memory_preference;

    auto future = request->result.get_future();
    auto msg = CreateMsgWithCmd(m_main_handler->renderHandler(),
                                RenderHandler::CMD::CMD_RECONFIGURE_OFFSCREEN_EXPORT);
    msg->setObject("request", request);
    if (msg->post() != looper::status_t::OK) return false;

    /*
     * Reconfiguration is part of the synchronous BIND_BUFFERS path.  Waiting
     * here keeps renderer-side allocation failures in the existing negotiation
     * flow, while the actual Vulkan image allocation still runs on the render
     * thread that owns TextureCache and the renderer Device.
     */
    if (future.wait_for(std::chrono::seconds(2)) != std::future_status::ready) {
        LOG_ERROR("SceneWallpaper: timed out waiting for offscreen export reconfigure");
        return false;
    }
    return future.get();
}

void SceneWallpaper::play() {
    auto msg = CreateMsgWithCmd(m_main_handler, MainHandler::CMD::CMD_STOP);
    msg->setBool("value", false);
    msg->post();
}
void SceneWallpaper::pause() {
    auto msg = CreateMsgWithCmd(m_main_handler, MainHandler::CMD::CMD_STOP);
    msg->setBool("value", true);
    msg->post();
}
bool SceneWallpaper::requestFrame() {
    return m_main_handler->renderHandler()->frame_timer.RequestFrame();
}

#if WESCENE_ENABLE_DIAGNOSTICS
bool SceneWallpaper::sceneLoaded() const { return m_main_handler->loadState() == SceneLoad::Loaded; }
bool SceneWallpaper::sceneLoadFailed() const { return m_main_handler->loadState() == SceneLoad::Failed; }

uint64_t SceneWallpaper::publishedFrameCount() const {
    auto* swapchain = exSwapchain();
    return swapchain ? swapchain->publishedCount() : 0;
}

bool SceneWallpaper::flush(std::chrono::milliseconds timeout) {
    // Barrier through both loopers in message order. The main looper forwards the same promise
    // to the render looper when it reaches the marker, so everything queued on either looper at
    // the time of this call (including main-to-render hops) has run before the wait returns.
    auto barrier = std::make_shared<std::promise<void>>();
    auto future  = barrier->get_future();
    auto msg     = CreateMsgWithCmd(m_main_handler, MainHandler::CMD::CMD_FLUSH);
    msg->setObject("barrier", barrier);
    if (msg->post() != looper::status_t::OK) return false;
    return future.wait_for(timeout) == std::future_status::ready;
}

#endif

void SceneWallpaper::mouseInput(double x, double y) {
    auto msg =
        CreateMsgWithCmd(m_main_handler->renderHandler(), RenderHandler::CMD::CMD_MOUSE_INPUT);
    msg->setFloat("x", (float)x);
    msg->setFloat("y", (float)y);
    // Fixed-step playback delivers every scripted input, independent of thread timing.
    msg->post(determinism::LockstepEnabled() ? looper::Delivery::All
                                            : looper::Delivery::LatestConsecutive);
}

void SceneWallpaper::mouseLeftButton(bool down) {
    auto msg = CreateMsgWithCmd(m_main_handler->renderHandler(),
                                RenderHandler::CMD::CMD_MOUSE_LEFT_BUTTON);
    msg->setBool("down", down);
    msg->post();
}

#define BASIC_TYPE(NAME, TYPENAME)                                                       \
    void SceneWallpaper::setProperty##NAME(std::string_view name, TYPENAME value) {      \
        auto msg = CreateMsgWithCmd(m_main_handler, MainHandler::CMD::CMD_SET_PROPERTY); \
        msg->setString("property", std::string(name));                                   \
        msg->set##NAME("value", value);                                                  \
        msg->post();                                                                     \
    }

BASIC_TYPE(Bool, bool);
BASIC_TYPE(Int32, int32_t);
BASIC_TYPE(Float, float);
BASIC_TYPE(String, std::string);
BASIC_TYPE(Object, std::shared_ptr<void>);

ExSwapchain* SceneWallpaper::exSwapchain() const {
    return m_main_handler->renderHandler()->exSwapchain();
}

MHANDLER_CMD_IMPL(MainHandler, LOAD_SCENE) {
    if (m_render_ready) {
        loadScene();
    } else {
        LOG_INFO("SceneWallpaper: deferring scene load until renderer ready source=%s assets=%s",
                 m_source.empty() ? "missing" : "ready",
                 m_assets.empty() ? "missing" : "ready");
    }
}

MHANDLER_CMD_IMPL(MainHandler, RENDER_READY) {
    m_render_ready = true;
    LOG_INFO("SceneWallpaper: renderer ready source=%s assets=%s",
             m_source.empty() ? "missing" : "ready",
             m_assets.empty() ? "missing" : "ready");
    if (!m_staged_scene_load) loadScene();
}

MHANDLER_CMD_IMPL(MainHandler, SET_PROPERTY) {
    std::string property;
    if (msg->findString("property", &property)) {
        if (property == PROPERTY_SOURCE) {
            msg->findString("value", &m_source);
            m_staged_scene_load = false;
            LOG_INFO("source: %s load-user-properties=%zu hrbigb2=%s",
                     m_source.c_str(),
                     m_user_properties.size(),
                     DescribeUserPropertyForLog(m_user_properties, "hrbigb2").c_str());
            CALL_MHANDLER_CMD(LOAD_SCENE, msg);
        } else if (property == PROPERTY_BUILTIN_SHADERS) {
            msg->findBool("value", &m_builtin_shaders);
        } else if (property == PROPERTY_ASSETS) {
            // KDE keeps one SceneWallpaper alive and updates assets before source.
            // Treat assets as load context only; source is the authoritative reload
            // trigger so a project switch cannot parse old source with new assets.
            msg->findString("value", &m_assets);
        } else if (property == PROPERTY_FPS) {
            int32_t fps;
            if (msg->findInt32("value", &fps) && fps >= 5 && std::in_range<u16>(fps)) {
                // Changing the rate resets frame timing history. Serialize it
                // with FrameEnd on the render looper, just like draw settings.
                auto nmsg = CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_FPS);
                nmsg->setInt32("value", fps);
                nmsg->post();
            }
        } else if (property == PROPERTY_REFLECTIONS) {
            bool enabled { true };
            if (msg->findBool("value", &enabled)) {
                m_reflections_enabled = enabled;
                auto nmsg =
                    CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_REFLECTIONS);
                nmsg->setBool("value", enabled);
                nmsg->post();
            }
        } else if (property == PROPERTY_VOLUMETRICS) {
            int32_t quality { 2 };
            if (msg->findInt32("value", &quality)) {
                m_volumetrics_quality = std::clamp(quality, 0, 4);
                if (m_staged_scene_load) return;
                auto nmsg =
                    CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_VOLUMETRICS);
                nmsg->setInt32("value", m_volumetrics_quality);
                nmsg->post();
            }
        } else if (property == PROPERTY_SHADOWS) {
            int32_t quality { 2 };
            if (msg->findInt32("value", &quality)) {
                m_shadows_quality = std::clamp(quality, 0, 4);
                if (m_staged_scene_load) return;
                // A shadow caster changes compiled light projections and the
                // comparison sampler layout. Rebuild those materials together
                // with the graph so an old pass cannot sample an absent atlas.
                if (m_loaded_shadow_material_quality &&
                    *m_loaded_shadow_material_quality != m_shadows_quality) {
                    LOG_INFO("SceneWallpaper: shadows quality=%d (reload scene materials)",
                             m_shadows_quality);
                    loadScene();
                    return;
                }
                auto nmsg =
                    CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_SHADOWS);
                nmsg->setInt32("value", m_shadows_quality);
                nmsg->post();
            }
        } else if (property == PROPERTY_POSTPROCESSING) {
            int32_t quality { 1 };
            if (msg->findInt32("value", &quality)) {
                m_postprocessing_quality = std::clamp(quality, 0, 3);
                // A staged project load commits its complete settings at PROPERTY_SOURCE.
                // Do not reparse the outgoing project with the incoming project's properties
                // while that transaction is still being assembled by the producer.
                if (m_staged_scene_load) return;
                const bool material_hdr = Scene::HdrMaterialsForQuality(
                    m_postprocessing_quality, m_loaded_hdr_materials_eligible);
                if (m_loaded_material_hdr.has_value() && *m_loaded_material_hdr != material_hdr) {
                    // HDR is a compile-time material choice, including descriptor membership.
                    // Crossing that choice reconstructs the scene through its existing load/
                    // retirement boundary; changing bloom quality within one shader family
                    // keeps the current scene, scripts and dynamic layer owners alive.
                    LOG_INFO("SceneWallpaper: postprocessing quality=%d material-hdr=%s "
                             "previous-material-hdr=%s (reload scene materials)",
                             m_postprocessing_quality, material_hdr ? "true" : "false",
                             *m_loaded_material_hdr ? "true" : "false");
                    loadScene();
                    return;
                }
                auto nmsg =
                    CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_POSTPROCESSING);
                nmsg->setInt32("value", m_postprocessing_quality);
                nmsg->post();
            }
        } else if (property == PROPERTY_ANTIALIASING) {
            int32_t quality { 1 };
            if (msg->findInt32("value", &quality)) {
                m_antialiasing_quality = std::clamp(quality, 0, 3);
                auto nmsg =
                    CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_ANTIALIASING);
                nmsg->setInt32("value", m_antialiasing_quality);
                nmsg->post();
            }
        } else if (property == PROPERTY_VIDEO_UPSCALE || property == PROPERTY_IMAGE_UPSCALE) {
            int32_t value {};
            if (msg->findInt32("value", &value)) {
                auto& mode = property == PROPERTY_VIDEO_UPSCALE ? m_video_upscale : m_image_upscale;
                mode = std::clamp(value, 0, 4);
                auto nmsg = CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_UPSCALE);
                nmsg->setInt32("video", m_video_upscale);
                nmsg->setInt32("image", m_image_upscale);
                nmsg->post();
            }
        } else if (property == PROPERTY_TEXTURE_RESOLUTION) {
            int32_t quality { 0 };
            if (msg->findInt32("value", &quality)) {
                m_texture_resolution_quality = std::clamp(quality, 0, 2);
                auto nmsg = CreateMsgWithCmd(m_render_handler,
                                             RenderHandler::CMD::CMD_SET_TEXTURE_RESOLUTION);
                nmsg->setInt32("value", m_texture_resolution_quality);
                nmsg->post();
            }
        } else if (property == PROPERTY_FILLMODE) {
            int32_t value;
            if (msg->findInt32("value", &value)) {
                auto nmsg =
                    CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_FILLMODE);
                nmsg->setInt32("value", value);
                nmsg->post();
            }
        } else if (property == PROPERTY_GRAPHIVZ) {
            msg->findBool("value", &m_gen_graphviz);
        } else if (property == PROPERTY_MUTED) {
            bool muted { false };
            msg->findBool("value", &muted);
            m_sound_manager->SetMuted(muted);
        } else if (property == PROPERTY_VOLUME) {
            float volume { 1.0f };
            msg->findFloat("value", &volume);
            m_sound_manager->SetVolume(volume);
        } else if (property == PROPERTY_CACHE_PATH) {
            std::string path;
            msg->findString("value", &path);
            m_cache_path = path;
        } else if (property == PROPERTY_FIRST_FRAME_CALLBACK) {
            std::shared_ptr<FirstFrameCallback> cb;
            msg->findObject("value", &cb);
            m_first_frame_callback = *cb;
        } else if (property == PROPERTY_LOAD_ERROR_CALLBACK) {
            std::shared_ptr<SceneLoadErrorCallback> cb;
            msg->findObject("value", &cb);
            m_load_error_callback = cb ? *cb : SceneLoadErrorCallback {};
        } else if (property == PROPERTY_LOAD_USER_PROPERTIES) {
            // Load-time user properties are committed to MainHandler only.  The
            // next PROPERTY_SOURCE will parse the new scene with these values,
            // while the outgoing render scene avoids a live ApplyUserProperties
            // pass that can create a visible switch-only intermediate state.
            m_staged_scene_load = true;
            m_load.store(std::make_shared<SceneLoad>());
            m_pending_properties.reset();
            m_retry_user_textures = false;
            m_reload_after_properties = false;
            std::shared_ptr<UserPropertyMap> user_properties;
            if (msg->findObject("value", &user_properties) && user_properties) {
                m_user_properties = *user_properties;
            } else {
                m_user_properties.clear();
            }
            LOG_INFO("SceneWallpaper: staged load user-properties count=%zu hrbigb2=%s",
                     m_user_properties.size(),
                     DescribeUserPropertyForLog(m_user_properties, "hrbigb2").c_str());
        } else if (property == PROPERTY_USER_PROPERTIES) {
            auto update = std::make_shared<LiveProperties>();
            std::shared_ptr<UserPropertyMap> user_properties;
            if (msg->findObject("value", &user_properties) && user_properties)
                update->values = *user_properties;
            LOG_INFO("SceneWallpaper: live PROPERTY_USER_PROPERTIES count=%zu keys=%s",
                     update->values.size(), DescribeUserPropertyKeysForLog(update->values).c_str());
            // The render looper owns the values until validation returns. This looper
            // only compares identities so a later update or a new project wins.
            m_pending_properties = update;
            auto nmsg =
                CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_APPLY_USER_PROPERTIES);
            nmsg->setObject("value", update);
            nmsg->post();
        } else if (property == PROPERTY_MEDIA_STATE) {
            std::shared_ptr<WPSceneScriptMediaState> next_media_state;
            msg->findObject("value", &next_media_state);
            PopulatePreviousMediaThumbnail(m_media_state, next_media_state);
            m_media_state = std::move(next_media_state);
            auto nmsg =
                CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_APPLY_MEDIA_STATE);
            nmsg->setObject("value", m_media_state);
            nmsg->post();
        } else if (property == PROPERTY_AUDIO_SAMPLES) {
            msg->findObject("value", &m_audio_samples);
            auto nmsg =
                CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_APPLY_AUDIO_SAMPLES);
            nmsg->setObject("value", m_audio_samples);
            nmsg->post();
        } else if (property == PROPERTY_SPEED) {
            float speed { 1.0f };
            if (msg->findFloat("value", &speed)) {
                auto nmsg = CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_SPEED);
                nmsg->setFloat("value", speed);
                nmsg->post();
            }
        }
    }
}

MHANDLER_CMD_IMPL(MainHandler, STOP) {
    bool stop { false };
    if (msg->findBool("value", &stop)) {
        if (stop) {
            m_sound_manager->Pause();
        } else {
            m_sound_manager->Play();
        }

        auto msg_r = CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_STOP);
        msg_r->setBool("value", stop);
        msg_r->post();
    }
}

MHANDLER_CMD_IMPL(MainHandler, FIRST_FRAME) {
    std::shared_ptr<SceneLoad> load;
    if (msg->findObject("load", &load) && load == m_load.load() && m_first_frame_callback)
        m_first_frame_callback();
}

MHANDLER_CMD_IMPL(MainHandler, LOAD_FAILED) {
    std::shared_ptr<SceneLoad> load;
    std::string reason;
    if (msg->findObject("load", &load) && load == m_load.load() &&
        msg->findString("reason", &reason))
        reportLoadError(reason.c_str());
}

MHANDLER_CMD_IMPL(MainHandler, PROPERTIES_APPLIED) {
    std::shared_ptr<LiveProperties> update;
    if (!msg->findObject("value", &update) || update != m_pending_properties) return;
    m_pending_properties.reset();
    m_user_properties = std::move(update->values);
    m_retry_user_textures = update->retry_user_textures;
    if (std::exchange(m_reload_after_properties, false) || update->rebuild_materials) loadScene();
}

#if WESCENE_ENABLE_DIAGNOSTICS
MHANDLER_CMD_IMPL(MainHandler, FLUSH) {
    // First half of the barrier: everything this looper queued before the marker has run. Hand
    // the same promise to the render looper so it completes only after the forwarded messages.
    std::shared_ptr<std::promise<void>> barrier;
    if (! msg->findObject("barrier", &barrier) || ! barrier) return;
    auto forwarded = CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_FLUSH);
    forwarded->setObject("barrier", barrier);
    if (forwarded->post() != looper::status_t::OK) barrier->set_value();
}

#endif

void MainHandler::reportLoadError(const char* reason) const {
    const std::string message = "Failed to load scene '" + m_source + "': " + reason;
    LOG_ERROR("%s", message.c_str());
    if constexpr (diagnostics::Enabled) m_load.load()->state.store(SceneLoad::Failed);
    if (m_load_error_callback) m_load_error_callback(message);
}

void MainHandler::loadScene() try {
    if (m_source.empty()) return;
    auto load = std::make_shared<SceneLoad>();
    m_load.store(load);
    // A single configure can submit a file selection and a quality setting
    // that requires recompilation. Reparse with the accepted files, without
    // blocking either looper while the renderer checks the new selection.
    if (m_pending_properties) {
        m_reload_after_properties = true;
        return;
    }
    load->retry_user_textures = m_retry_user_textures;

    // Particle range parsing and start-time prewarm draw from this thread's random engine.
    // Restarting it here makes the parsed scene identical on every lockstep run.
    determinism::SeedThreadRandom();

    LOG_INFO("loading scene: %s user-properties=%zu hrbigb2=%s",
             m_source.c_str(),
             m_user_properties.size(),
             DescribeUserPropertyForLog(m_user_properties, "hrbigb2").c_str());

    // Muted scenes can mount sound streams before an audio device exists. Retire every
    // outgoing stream before replacing its scene-owned asset filesystem; otherwise a later
    // unmute can make the device read a stream whose asset owner has already been destroyed.
    // Device readiness controls initialization, independently of scene sound ownership.
    m_sound_manager->UnMountAll();
    if (! m_sound_manager->IsInited()) {
        m_sound_manager->Init();
        m_sound_manager->Play();
    }

    std::shared_ptr<Scene> scene { nullptr };

    // Self-contained scenes can resolve all of their files from the project.
    auto pVfs = std::make_unique<fs::VFS>(m_builtin_shaders && !diagnostics::PreferSharedAssets());
    auto& vfs = *pVfs;
    const bool standalone = m_assets.empty() || diagnostics::IgnoreSharedAssets();
    if (standalone) {
        if (diagnostics::PreferSharedAssets())
            return reportLoadError("reference capture requires an assets directory");
    } else {
        if (!std::filesystem::is_directory(m_assets))
            return reportLoadError(("assets directory is unavailable: " + m_assets).c_str());
        std::unique_ptr<fs::Fs> shared = std::make_unique<fs::SharedAssetsFs>(m_assets);
#if WESCENE_ENABLE_DIAGNOSTICS
        if (shared && diagnostics::TraceSharedAssets())
            shared = std::make_unique<SharedAssetTrace>(std::move(shared));
#endif
        if (!vfs.Mount("/assets", std::move(shared), "assets")) {
            return reportLoadError("cannot mount assets directory");
        }
    }
    // An existing folder may be empty or contain only part of the scene's
    // dependencies. Its presence alone cannot establish that loading worked.
    vfs.TrackRequiredReads("/assets");
    if (diagnostics::TraceSharedAssets()) {
        LOG_INFO("SceneAssetSource: %s", standalone ? "standalone" :
                 vfs.UsesBuiltinShaders() ? "builtin" : "library");
    }
    // Keep the exact filename selected by the manifest on case-sensitive file systems.
    // A loose project can sit next to an older export with the same basename.
    const std::filesystem::path source { m_source };
    const auto                  directory = source.parent_path();
    const auto                  scene_id  = directory.filename().native();
    const auto                  extension = LowerString(source.extension().native());
    const bool loose = extension == ".json" && std::filesystem::is_regular_file(source);
    auto package = source;
    if (extension != ".pkg") package.replace_extension("pkg");
    auto document = source.filename();
    if (extension != ".json") document.replace_extension("json");

    if (!loose && std::filesystem::is_regular_file(package)) {
        auto archive = fs::WPPkgFs::CreatePkgFs(package.native());
        if (!archive) return reportLoadError("cannot open scene package");
        if (!archive->Contains("/" + document.native())) {
            if (!archive->Contains("/scene.json"))
                return reportLoadError("scene document is missing from package");
            document = "scene.json";
        }
        if (!vfs.Mount("/assets", std::move(archive)))
            return reportLoadError("cannot mount scene package");
    } else if (!vfs.Mount("/assets", std::make_unique<fs::SharedAssetsFs>(directory.native()))) {
        return reportLoadError("cannot mount project directory");
    }
    if (! m_cache_path.empty()) {
        if (! vfs.Mount("/cache", fs::CreatePhysicalFs(m_cache_path, true), "cache")) {
            LOG_ERROR("can't load cache folder: %s", m_cache_path.c_str());
        } else {
            LOG_INFO("cache folder: %s", m_cache_path.c_str());
        }
    }

    {
        std::string       scene_src;
        const std::string base { "/assets/" };
        {
            std::string scenePath = base + document.native();
            if (vfs.Contains(scenePath)) {
                auto f = vfs.Open(scenePath);
                if (f) scene_src = f->ReadAllStr();
            }
        }
        if (scene_src.empty()) {
            return reportLoadError("scene data is missing or empty");
        }
        // These load milestones keep parser, script and GPU preparation distinguishable
        // in startup logs. INFO diagnostics are removed by the Release build policy.
        LOG_INFO("SceneLoad: stage=parse-begin");
        scene = m_scene_parser.Parse(scene_id,
                                     scene_src,
                                     vfs,
                                     *m_sound_manager,
                                     &m_user_properties,
                                     m_render_handler->renderOptions(m_postprocessing_quality,
                                                                     m_shadows_quality,
                                                                     m_volumetrics_quality));
        if (const auto error = vfs.FirstReadError(); !error.empty())
            return reportLoadError(error.c_str());
        if (! scene) return reportLoadError("invalid scene JSON");
        if (!scene->failedMaterialShaders.empty()) {
            std::string names;
            for (const auto& name : scene->failedMaterialShaders) {
                if (!names.empty()) names += ", ";
                names += name;
            }
            const std::string source = vfs.UsesBuiltinShaders() ? "built-in" : "library";
            return reportLoadError(("unresolved " + source + " scene shaders: " + names).c_str());
        }
        LOG_INFO("SceneLoad: stage=parse-complete");
        scene->SetReflectionsEnabled(m_reflections_enabled);
        m_loaded_shadow_material_quality = SceneHasShadowLights(*scene)
                                               ? std::optional { m_shadows_quality }
                                               : std::nullopt;
        m_loaded_hdr_materials_eligible = scene->hdrMaterialsEligible;
        m_loaded_material_hdr     = scene->UsesHdrMaterials();
        scene->msaa.quality        = m_antialiasing_quality;
        scene->videoUpscale = m_video_upscale;
        scene->imageUpscale = m_image_upscale;
        scene->textureResolution.quality = m_texture_resolution_quality;
        ConfigureSceneMsaa(*scene);
        LOG_INFO("SceneWallpaper: antialiasing requested=%d effective=%d samples=%d has3d=%s",
                 m_antialiasing_quality,
                 scene->EffectiveMsaaQuality(),
                 scene->MsaaSampleCount(),
                 scene->has3dModels ? "true" : "false");
        scene->vfs.swap(pVfs);
        if (scene->vfs && (scene->volumetrics.built_quality != m_volumetrics_quality ||
                           scene->shadows.built_quality != m_shadows_quality)) {
            ConfigureSceneVolumetrics(*scene, *scene->vfs);
        }
        if (scene->vfs && scene->bloom.built_quality != m_postprocessing_quality) {
            ConfigureSceneBloom(*scene, *scene->vfs);
        }
    }

    {
        auto msg = CreateMsgWithCmd(m_render_handler, RenderHandler::CMD::CMD_SET_SCENE);
        msg->setObject("load", load);
        msg->setObject("scene", scene);
        msg->setObject("media_state", m_media_state);
        msg->setObject("audio_samples", m_audio_samples);
        msg->post();
    }

    // The timer owns the single outstanding draw gate. Startup and producer-triggered requests use
    // that same path so scene parsing or initial Vulkan setup cannot accumulate dozens of stale
    // CMD_DRAW messages in front of live pointer input. In lockstep mode the embedding requests
    // every draw itself, including the first one: an implicit startup draw would publish a frame
    // the driver never asked for and shift its step numbering by one.
    if (! determinism::LockstepEnabled()) {
        m_render_handler->frame_timer.RequestFrame();
    }
} catch (const std::exception& error) {
    // Project data is read on the main looper. Return the failure to the caller
    // before it starts waiting for a frame from a scene that was never installed.
    reportLoadError(error.what());
}
void MainHandler::sendRenderReady() {
    auto self = weak_from_this().lock();
    if (! self) return;

    auto msg = CreateMsgWithCmd(self, MainHandler::CMD::CMD_RENDER_READY);
    msg->post();
}
void MainHandler::sendFirstFrameOk(const std::shared_ptr<SceneLoad>& load) {
    auto self = weak_from_this().lock();
    if (! self) return;

    auto msg = CreateMsgWithCmd(self, MainHandler::CMD::CMD_FIRST_FRAME);
    msg->setObject("load", load);
    msg->post();
}

void MainHandler::sendLoadFailure(const std::shared_ptr<SceneLoad>& load, const std::string& reason) {
    auto self = weak_from_this().lock();
    if (!self) return;
    auto msg = CreateMsgWithCmd(self, CMD::CMD_LOAD_FAILED);
    msg->setObject("load", load);
    msg->setString("reason", reason);
    msg->post();
}

void MainHandler::sendPropertiesApplied(const std::shared_ptr<LiveProperties>& update) {
    auto self = weak_from_this().lock();
    if (!self) return;
    auto msg = CreateMsgWithCmd(self, CMD::CMD_PROPERTIES_APPLIED);
    msg->setObject("value", update);
    msg->post();
}

bool MainHandler::init() {
    if (m_inited) return true;
    m_main_loop->setName("main");
    m_render_loop->setName("render");

    m_main_loop->start();
    m_render_loop->start();

    m_main_loop->registerHandler(shared_from_this());
    m_render_loop->registerHandler(m_render_handler);

    {
        auto& frameTimer = m_render_handler->frame_timer;
        std::weak_ptr<RenderHandler> render_handler = m_render_handler;
        frameTimer.SetCallback([render_handler]() {
            if (auto handler = render_handler.lock()) {
                auto msg = CreateMsgWithCmd(handler, RenderHandler::CMD::CMD_DRAW);
                msg->post();
            }
        });
        frameTimer.SetRequiredFps(15);
        // Lockstep capture drives every draw through requestFrame(); the periodic timer must
        // never run, otherwise the number of draws between two captured frames follows the wall
        // clock. play()/pause() still toggle sound and video, but no longer start the timer.
        frameTimer.SetExternallyDriven(determinism::LockstepEnabled());
        if (determinism::LockstepEnabled()) {
            LOG_INFO("SceneLockstep: enabled fixed-dt=%.6f seed=%s epoch=%s",
                     determinism::FixedFrameTime(1.0 / 15.0),
                     determinism::RandomSeed() ? "set" : "unset",
                     determinism::FixedEpoch() ? "set" : "unset");
        }
        frameTimer.Run();
    }

    m_inited = true;
    return true;
}
MainHandler::MainHandler()
    : m_sound_manager(std::make_unique<audio::SoundManager>()),
      m_main_loop(std::make_shared<looper::Looper>()),
      m_render_loop(std::make_shared<looper::Looper>()),
      m_render_handler(std::make_shared<RenderHandler>(*this)) {}

void MainHandler::stopWorkers() {
    m_main_loop->stop();
    m_render_loop->stop();
    // A play command already running on the render looper can restart the timer.
    // Stop it after that dispatch finishes, before releasing either handler.
    m_render_handler->frame_timer.Stop();

    if (id() != looper::Handler::INVALID_HANDLER_ID)
        m_main_loop->unregisterHandler(id());
    if (m_render_handler->id() != looper::Handler::INVALID_HANDLER_ID)
        m_render_loop->unregisterHandler(m_render_handler->id());
}

MainHandler::~MainHandler() {
    m_media_state.reset();
    m_audio_samples.reset();
    m_user_properties.clear();
    m_sound_manager.reset();
    m_render_handler.reset();
    m_render_loop.reset();
    m_main_loop.reset();

    TrimHeap();
}
