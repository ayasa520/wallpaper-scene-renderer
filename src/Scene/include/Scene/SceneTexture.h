#pragma once
#include "SpriteAnimation.hpp"
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>
#include "Type.hpp"

namespace wallpaper
{

enum class VideoTexturePlaybackState {
    Playing,
    Paused,
    Stopped,
};

struct VideoTextureRuntimeState {
    double   currentTime { 0.0 };
    double   duration { 0.0 };
    double   rate { 1.0 };
    bool     isPlaying { false };
    // The decoder assigns a new serial only at natural completion. Scripts consume it from the
    // published frame snapshot, so polling a stopped video cannot repeatedly fire its callbacks.
    uint64_t completionSerial { 0 };
};

// A script requests updates by inserting a key. Its value stays empty
// until a decoder exists and becomes empty again when the layer retires.
using VideoTextureRuntimeStates =
    std::unordered_map<std::string, std::optional<VideoTextureRuntimeState>>;

struct SceneTexture {
    std::string     url;
    TextureSample   sample;
    // Keep the authored texture format next to the runtime texture record. Shader diagnostics and
    // material binding decisions need the same channel-layout metadata that WPSceneParser already
    // reads from the .tex header; storing it here avoids re-parsing images on the render thread.
    TextureFormat   format { TextureFormat::RGBA8 };
    u8              shaderComponents { 0 };
    bool            isVideo { false };
    bool            isSprite { false };
    bool            canPrefetch { false };
    i32             width { 0 };
    i32             height { 0 };
    i32             mapWidth { 0 };
    i32             mapHeight { 0 };
    i32             mipmapCount { 0 };
    bool            mipmap_larger { false };
    // Actual uploaded GPU extent after optional mip0 drop. 0 means not uploaded yet.
    i32             gpuWidth { 0 };
    i32             gpuHeight { 0 };
    // All layers using a color source share one reconstruction. Once a
    // direct draw needs smaller mip levels, keep them across camera motion.
    bool            upscaleMips { false };
    SpriteAnimation spriteAnim;
    std::shared_ptr<SpritePlayback> spritePlayback;
};
} // namespace wallpaper
