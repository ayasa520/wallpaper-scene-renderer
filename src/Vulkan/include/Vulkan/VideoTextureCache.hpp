#pragma once

#include "Core/NoCopyMove.hpp"
#include "Parameters.hpp"
#include "Scene/SceneTexture.h"

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

typedef struct _GstSample GstSample;

namespace wallpaper
{

class IImageParser;
struct SceneTexture;

namespace vulkan
{

class Device;

enum class VideoTextureDecoderRoute {
    Nvidia,
    Va,
};

struct VideoTextureDecoderSettings {
    VideoTextureDecoderRoute decoder_route { VideoTextureDecoderRoute::Nvidia };
    /* DRM render node backing the renderer device; selects per-device VA factories. */
    std::string              render_node;
};

class VideoTextureCache : NoCopy, NoMove {
public:
    VideoTextureCache(const Device&, VideoTextureDecoderSettings settings = {});
    ~VideoTextureCache();

    ImageSlotsRef Acquire(const std::string& key,
                          const SceneTexture&,
                          IImageParser*,
                          VideoTexturePlaybackState initial_state =
                              VideoTexturePlaybackState::Playing);
    void          ApplyPlaybackStates(const std::unordered_map<std::string, bool>& paused_by_key,
                                      const std::unordered_set<std::string>& stopped_keys,
                                      const std::unordered_map<std::string, double>& rates_by_key,
                                      const std::unordered_map<std::string, bool>& loops_by_key);
    void          ApplyPlayRequests(std::unordered_set<std::string>& keys);
    void          SetGlobalPaused(bool paused);
    void          ApplySeekRequests(std::unordered_map<std::string, double>& seek_seconds_by_key);
    void          Poll();
    void          PublishRuntimeStates(
                 std::unordered_map<std::string, VideoTextureRuntimeState>& states,
                 const std::unordered_set<std::string>& requested_keys);
    void          RecordUploads(vvk::CommandBuffer&);
    void          Clear();
    bool          Release(std::string_view key);
    std::size_t   GetTrackedBytes() const;
    std::size_t   GetTrackedEntryCount() const;

private:
    struct Entry;

    Entry*       find(std::string_view key);
    const Entry* find(std::string_view key) const;
    bool         startPipeline(Entry&);
    bool         preroll(Entry&);
    bool         restartPipeline(Entry&);
    bool         loopPipeline(Entry&);
    bool         applyPipelinePlaybackState(Entry&);
    bool         setPaused(Entry&, bool paused);
    bool         stopPlayback(Entry&);
    bool         setPlaybackRate(Entry&, double rate);
    bool         seekTo(Entry&, double seconds);
    void         pullLatestSample(Entry&);
    bool         uploadSample(Entry&, ::GstSample*);

    const Device& m_device;
    VideoTextureDecoderSettings m_settings;
    std::vector<std::unique_ptr<Entry>> m_entries;
    bool m_globally_paused { false };
    // Keep completion identities unique across decoder retirement and recreation within this
    // cache. Reusing a texture key must not hide its next completion from an existing listener.
    uint64_t m_completion_serial { 0 };
};

} // namespace vulkan
} // namespace wallpaper
