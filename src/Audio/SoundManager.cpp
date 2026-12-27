#include "Audio/SoundManager.h"
#include "miniaudio-wrapper.hpp"
#include "Fs/IBinaryStream.h"
#include "Core/Literals.hpp"
#include "Utils/Logging.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <unordered_map>

using namespace wallpaper;
using namespace wallpaper::audio;

namespace
{

SoundStream::Desc ToSSDesc(const miniaudio::DeviceDesc& d) {
    return { .channels = d.phyChannels, .sampleRate = d.sampleRate };
}
miniaudio::DeviceDesc ToSSDesc(const SoundStream::Desc& d) {
    return { .phyChannels = d.channels, .sampleRate = d.sampleRate };
}

} // namespace

void ScenePlaybackState::Publish() {
    // The render thread publishes once, after its first script update and frame submission.
    // Release/acquire makes those initial channel-property writes visible to the audio thread.
    // Log before opening the latch so the first decoder read cannot precede this witness.
    if (miniaudio::TraceSoundMixEnabled()) {
        LOG_INFO("SceneSoundPlaybackPublish: playback=%p", static_cast<void*>(this));
    }
    m_ready.store(true, std::memory_order_release);
}

class Channel_Impl : public miniaudio::Channel {
public:
    Channel_Impl(std::unique_ptr<SoundStream>&& ss, std::shared_ptr<ScenePlaybackState> playback,
                 float volume, bool autoplay)
        : m_ss(std::move(ss)), m_playback(std::move(playback)), m_playing(autoplay),
          m_volume(std::clamp(volume, 0.0f, 1.0f)) {}
    virtual ~Channel_Impl() = default;

    ma_uint64 NextPcmData(void* pData, ma_uint32 frameCount) override {
        // Readiness is independent of the authored playing state and gain. A script can inspect,
        // play or stop this channel during initialization without releasing any PCM, consuming
        // its intro, or making a not-yet-published stream look like it has reached EOF.
        if (! m_playback->Ready()) {
            if (miniaudio::TraceSoundMixEnabled() && ! m_pending_traced) {
                LOG_INFO("SceneSoundAwaitingFrame: channel=%p playback=%p",
                         static_cast<void*>(this), static_cast<void*>(m_playback.get()));
                m_pending_traced = true;
            }
            return 0;
        }
        std::lock_guard<std::mutex> lock { m_stream_mutex };
        // Read controls after acquiring both publication and stream ownership. The mixer's earlier
        // IsPlaying() snapshot may precede an initialization script's stop or pause; using
        // that snapshot here would let one decoded buffer escape after publication.
        if (!m_playing || m_ended) return 0;
        const ma_uint64 frames_read = m_ss->NextPcmData(pData, frameCount);
        if (frames_read == 0) MarkEnded();
        return frames_read;
    }
    void PassDeviceDesc(const miniaudio::DeviceDesc& desc) override {
        std::lock_guard<std::mutex> lock { m_stream_mutex };
        m_ss->PassDesc(ToSSDesc(desc));
    }
    bool IsPlaying() const override { return m_playing && !m_ended; }
    bool IsEnded() const override { return m_ended; }
    float Volume() const override { return m_volume; }

    void Play() {
        std::lock_guard<std::mutex> lock { m_stream_mutex };
        if (m_ended) {
            m_ss->Reset();
            m_ended = false;
        }
        m_playing = true;
    }

    void Pause() { m_playing = false; }

    void Stop() {
        std::lock_guard<std::mutex> lock { m_stream_mutex };
        m_ss->Reset();
        m_playing = false;
        m_ended = false;
    }

    void MarkEnded() {
        m_playing = false;
        m_ended = true;
    }

    void SetVolume(float volume) { m_volume = std::clamp(volume, 0.0f, 1.0f); }

private:
    // A stream reset may destroy its active decoder. Keep decoder reads, format updates,
    // resets and EOF publication in one critical section so script controls cannot invalidate
    // an in-flight read or have that read overwrite a completed stop/restart with stale EOF.
    // The device callback/initialization path takes its channel-list lock before this lock. Script
    // controls take only this lock and never enter the device, preserving that lock order.
    std::mutex                  m_stream_mutex;
    miniaudio::DeviceDesc        m_desc;
    std::unique_ptr<SoundStream> m_ss;
    std::shared_ptr<ScenePlaybackState> m_playback;
    bool                         m_pending_traced { false };
    // Scripts publish scalar control changes while the callback observes them and marks EOF.
    // The scene latch orders initial publication; these atomic snapshots also cover later live
    // gain/control writes, including isPlaying() checks made before the decoder's readiness check.
    std::atomic<bool>             m_playing { true };
    std::atomic<bool>             m_ended { false };
    std::atomic<float>            m_volume { 1.0f };
};

struct BStreamWrapper {
    std::shared_ptr<wallpaper::fs::IBinaryStream> stream;
    idx audio_end { -1 };

    bool ExcludeId3v1Trailer() {
        constexpr idx tag_size = 128;
        if (!stream || stream->Size() <= tag_size || !stream->SeekEnd(-tag_size)) return false;
        std::array<char, 3> marker {};
        const bool tagged = stream->Read(marker.data(), marker.size()) == marker.size() &&
                            marker == std::array<char, 3> { 'T', 'A', 'G' };
        if (!stream->Rewind() || !tagged) return false;
        audio_end = stream->Size() - tag_size;
        return true;
    }

    size_t Read(void* pBufferOut, size_t bytesToRead) {
        if (! stream) return 0;
        if (audio_end >= 0) {
            const auto pos = stream->Tell();
            if (pos < 0 || pos >= audio_end) return 0;
            bytesToRead = std::min(bytesToRead, static_cast<size_t>(audio_end - pos));
        }
        return stream->Read(pBufferOut, bytesToRead);
    }
    bool Seek(idx offset, ma_seek_origin origin) {
        if (! stream) return false;
        // Keep all seek origins consistent with the shortened stream, including on replay.
        if (audio_end >= 0) {
            const idx base = origin == ma_seek_origin_end ? audio_end :
                             origin == ma_seek_origin_current ? stream->Tell() : 0;
            if (base < 0 || base > audio_end || offset < -base || offset > audio_end - base)
                return false;
            return stream->SeekSet(base + offset);
        }
        switch (origin) {
        case ma_seek_origin_start: return stream->SeekSet(offset);
        case ma_seek_origin_current: return stream->SeekCur(offset);
        case ma_seek_origin_end: return stream->SeekEnd(offset);
        }
        return false;
    }
};

template<typename T>
class SoundStream_impl : public SoundStream {
public:
    SoundStream_impl(std::unique_ptr<T>&& ss): m_ss(std::move(ss)) {}
    virtual ~SoundStream_impl() {}

    uint64_t NextPcmData(void* pData, uint32_t frameCount) override {
        return m_ss->NextPcmData(pData, frameCount);
    }
    void PassDesc(const Desc&) override {}
    void Reset() override { m_ss->Reset(); }

private:
    std::unique_ptr<T> m_ss;
};

std::unique_ptr<SoundStream>
wallpaper::audio::CreateSoundStream(std::shared_ptr<wallpaper::fs::IBinaryStream> stream,
                                    const SoundStream::Desc&                      desc) {
    if (! stream) {
        // Audio assets are often opened lazily by scene scripts.  Returning nullptr instead of
        // constructing a decoder over a null stream lets the caller log the authored asset path and
        // prevents a silent null dereference inside miniaudio callbacks.
        LOG_ERROR("CreateSoundStream: stream is null");
        return nullptr;
    }

    BStreamWrapper sw { stream };
    auto           decoder = std::make_unique<miniaudio::Decoder<BStreamWrapper>>(std::move(sw));
    if (! decoder->Init(ToSSDesc(desc))) {
        // Propagate decoder initialization failure to the sound-layer wrapper.  The wrapper owns
        // the Wallpaper Engine asset path, so it can emit a more useful per-layer diagnostic after
        // this generic audio layer reports the codec failure.
        return nullptr;
    }
    return std::make_unique<SoundStream_impl<miniaudio::Decoder<BStreamWrapper>>>(
        std::move(decoder));
}

class SoundManager::impl : NoCopy, NoMove {
public:
    impl(): device() {};
    ~impl() = default;
    miniaudio::Device                                      device {};
    SoundHandle                                            next_handle { 1 };
    std::unordered_map<SoundHandle, std::shared_ptr<Channel_Impl>> channels;
};

SoundManager::SoundManager(): pImpl(std::make_unique<impl>()) {}
SoundManager::~SoundManager() {}

SoundHandle SoundManager::MountStream(std::unique_ptr<SoundStream>&& ss,
                                      std::shared_ptr<ScenePlaybackState> playback,
                                      float volume, bool autoplay) {
    if (! ss) {
        // Dynamic and authored sound layers share this entry point.  A zero handle keeps callers
        // from registering a script-visible layer whose backing audio stream cannot ever play.
        LOG_ERROR("SoundManager::MountStream failed: null sound stream");
        return 0;
    }

    const SoundHandle handle = pImpl->next_handle++;
    auto channel = std::make_shared<Channel_Impl>(std::move(ss), playback, volume, autoplay);
    pImpl->channels.emplace(handle, channel);
    if (miniaudio::TraceSoundMixEnabled()) {
        LOG_INFO("SceneSoundChannelMount: handle=%u channel=%p volume=%.6f autoplay=%s "
                 "playback=%p ready=%s",
                 handle,
                 static_cast<void*>(channel.get()),
                 channel->Volume(),
                 autoplay ? "true" : "false",
                 static_cast<void*>(playback.get()),
                 playback->Ready() ? "true" : "false");
    }
    pImpl->device.MountChannel(std::move(channel));
    return handle;
}

void SoundManager::Test(std::shared_ptr<fs::IBinaryStream> stream) {
    BStreamWrapper sw { stream };
    auto           decoder = std::make_unique<miniaudio::Decoder<BStreamWrapper>>(std::move(sw));
}
bool SoundManager::Init() {
    if (Muted()) {
        LOG_INFO("muted, not init sound device");
        return false;
    }
    return pImpl->device.Init({});
}
bool SoundManager::IsInited() const { return pImpl->device.IsInited(); }
void SoundManager::Play() { pImpl->device.Start(); }
void SoundManager::Pause() { pImpl->device.Stop(); }

bool SoundManager::UnmountStream(SoundHandle handle) {
    auto it = pImpl->channels.find(handle);
    if (it == pImpl->channels.end() || !it->second) return false;
    pImpl->device.UnmountChannel(it->second.get());
    pImpl->channels.erase(it);
    return true;
}

bool SoundManager::Play(SoundHandle handle) {
    auto it = pImpl->channels.find(handle);
    if (it == pImpl->channels.end() || !it->second) return false;
    it->second->Play();
    return true;
}

bool SoundManager::Pause(SoundHandle handle) {
    auto it = pImpl->channels.find(handle);
    if (it == pImpl->channels.end() || !it->second) return false;
    it->second->Pause();
    return true;
}

bool SoundManager::Stop(SoundHandle handle) {
    auto it = pImpl->channels.find(handle);
    if (it == pImpl->channels.end() || !it->second) return false;
    it->second->Stop();
    return true;
}

bool SoundManager::IsPlaying(SoundHandle handle) const {
    auto it = pImpl->channels.find(handle);
    return it != pImpl->channels.end() && it->second && it->second->IsPlaying();
}

float SoundManager::StreamVolume(SoundHandle handle) const {
    auto it = pImpl->channels.find(handle);
    return it != pImpl->channels.end() && it->second ? it->second->Volume() : 0.0f;
}

bool SoundManager::SetStreamVolume(SoundHandle handle, float volume) {
    auto it = pImpl->channels.find(handle);
    if (it == pImpl->channels.end() || !it->second) return false;
    it->second->SetVolume(volume);
    return true;
}

void SoundManager::UnMountAll() {
    // Keep the owners alive while the device waits for its final mixer read. Clear
    // the owning references afterwards so stream teardown does not run under its lock.
    pImpl->device.UnmountAll();
    pImpl->channels.clear();
}
float SoundManager::Volume() const { return pImpl->device.Volume(); }

bool SoundManager::Muted() const { return pImpl->device.Muted(); }
void SoundManager::SetMuted(bool v) {
    pImpl->device.SetMuted(v);
    // Keep mounted streams alive across mute/unmute. Recreate the device only
    // when audio was never initialized, such as scenes loaded while muted.
    if (! Muted() && ! pImpl->device.IsInited()) {
        Init();
    }
}
void SoundManager::SetVolume(float v) { pImpl->device.SetVolume(v); }
void SoundManager::GetSpectrum(uint32_t resolution,
                               std::vector<float>* left,
                               std::vector<float>* right,
                               std::vector<float>* average) const {
    pImpl->device.GetSpectrum(resolution, left, right, average);
}
