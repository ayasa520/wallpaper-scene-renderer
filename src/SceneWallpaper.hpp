#pragma once
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <functional>
#include <vector>
#include "Type.hpp"
#include "Swapchain/ExSwapchain.hpp"
#include "VulkanRender/OffscreenFrameReleaseCallback.hpp"

namespace wallpaper
{

using FirstFrameCallback = std::function<void()>;
using SceneLoadErrorCallback = std::function<void(const std::string&)>;

constexpr std::string_view PROPERTY_SOURCE               = "source";
constexpr std::string_view PROPERTY_ASSETS               = "assets";
constexpr std::string_view PROPERTY_BUILTIN_SHADERS      = "builtin-shaders";
constexpr std::string_view PROPERTY_FPS                  = "fps";
constexpr std::string_view PROPERTY_REFLECTIONS          = "reflections";
constexpr std::string_view PROPERTY_VOLUMETRICS          = "volumetrics";
constexpr std::string_view PROPERTY_SHADOWS              = "shadows";
constexpr std::string_view PROPERTY_POSTPROCESSING       = "postprocessing";
constexpr std::string_view PROPERTY_ANTIALIASING         = "antialiasing";
constexpr std::string_view PROPERTY_TEXTURE_RESOLUTION   = "texture-resolution";
constexpr std::string_view PROPERTY_VIDEO_UPSCALE        = "video-upscale";
constexpr std::string_view PROPERTY_IMAGE_UPSCALE        = "image-upscale";
constexpr std::string_view PROPERTY_FILLMODE             = "fillmode";
constexpr std::string_view PROPERTY_SPEED                = "speed";
constexpr std::string_view PROPERTY_GRAPHIVZ             = "graphivz";
constexpr std::string_view PROPERTY_VOLUME               = "volume";
constexpr std::string_view PROPERTY_MUTED                = "muted";
constexpr std::string_view PROPERTY_CACHE_PATH           = "cache_path";
constexpr std::string_view PROPERTY_FIRST_FRAME_CALLBACK = "first_frame_callback";
constexpr std::string_view PROPERTY_LOAD_ERROR_CALLBACK  = "load_error_callback";
// Load-time user properties update the MainHandler state that the next scene
// parse consumes, but they deliberately do not send live script updates to the
// scene that is currently still on screen during a reused-backend project switch.
constexpr std::string_view PROPERTY_LOAD_USER_PROPERTIES = "load_user_properties";
constexpr std::string_view PROPERTY_USER_PROPERTIES      = "user_properties";
constexpr std::string_view PROPERTY_MEDIA_STATE          = "media_state";
constexpr std::string_view PROPERTY_AUDIO_SAMPLES        = "audio_samples";

#include "Core/NoCopyMove.hpp"
class MainHandler;
struct RenderInitInfo;

class SceneWallpaper : NoCopy {
public:
    SceneWallpaper();
    ~SceneWallpaper();
    bool init();
    bool inited() const;

    void initVulkan(const RenderInitInfo&);
    bool vulkanInitFailed() const;
    bool userTextureRetryPending() const;
    void setOffscreenFrameReleaseCallback(
        vulkan::OffscreenFrameReleaseCallback callback);
    void setOffscreenFrameReadyCallback(
        vulkan::OffscreenFrameReadyCallback callback);
    bool reconfigureOffscreenExport(uint32_t width,
                                    uint32_t height,
                                    TexTiling tiling,
                                    ExternalFrameExportMode export_mode,
                                    uint32_t export_drm_fourcc,
                                    const std::vector<uint64_t>& export_drm_modifiers,
                                    ExternalFrameMemoryPreference memory_preference);

    void play();
    void pause();
    // Posts one draw. Returns false when a draw is already outstanding (the request is dropped,
    // matching the periodic timer's latest-frame contract).
    bool requestFrame();
    void mouseInput(double x, double y);
    void mouseLeftButton(bool down);

#if WESCENE_ENABLE_DIAGNOSTICS
    // Lockstep capture support (see Core/Determinism.hpp). flush() returns once every message
    // queued on the main and render loopers at call time has been handled; sceneLoaded() reports
    // whether the render thread has installed the parsed scene; publishedFrameCount() counts
    // frames made visible to the exported swapchain so a consumer can prove none were skipped.
    bool     flush(std::chrono::milliseconds timeout);
    bool     sceneLoaded() const;
    bool     sceneLoadFailed() const;
    uint64_t publishedFrameCount() const;
#endif

    void setPropertyBool(std::string_view, bool);
    void setPropertyInt32(std::string_view, int32_t);
    void setPropertyFloat(std::string_view, float);
    void setPropertyString(std::string_view, std::string);
    void setPropertyObject(std::string_view, std::shared_ptr<void>);

    ExSwapchain* exSwapchain() const;

private:
    bool m_inited { false };

private:
    friend class MainHandler;

    bool                         m_offscreen { false };
    std::shared_ptr<MainHandler> m_main_handler;
};
} // namespace wallpaper
