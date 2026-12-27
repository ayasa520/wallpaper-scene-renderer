#pragma once
#include <memory>
#include <array>
#include <vector>
#include <mutex>
#include <cstdint>
#include <algorithm>
#include <functional>
#include <cstring>
#include <cstdlib>
#include <atomic>
#include <cmath>
#include <numbers>
#include <utility>

#include "Utils/Logging.h"
#include "Core/NoCopyMove.hpp"

#define MA_NO_WASAPI
#define MA_NO_DSOUND
#define MA_NO_WINMM
#define MA_NO_COREAUDIO
#define MA_NO_ENCODING
#define STB_VORBIS_HEADER_ONLY
#include <miniaudio/extras/stb_vorbis.c> /* Enables Vorbis decoding. */
#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio/miniaudio.h>
/* stb_vorbis implementation must come after the implementation of miniaudio. */
#undef STB_VORBIS_HEADER_ONLY
#include <miniaudio/extras/stb_vorbis.c> /* Enables Vorbis decoding. */

namespace miniaudio
{

inline bool TraceSoundMixEnabled() {
    return wallpaper::diagnostics::Options().trace_sound_mix;
}

struct DeviceDesc {
    ma_uint32              phyChannels;
    ma_uint32              sampleRate;
    static const ma_format format { ma_format_f32 };
};

// The decoder keeps this object's address for its read and seek callbacks.
template<typename TStream>
class Decoder : NoCopy, NoMove {
public:
    Decoder(TStream&& s): m_stream(std::move(s)) {}
    ~Decoder() {
        if (m_inited) ma_decoder_uninit(&m_decoder);
    }
    bool Init(const DeviceDesc& d) {
        ma_decoder_config config =
            ma_decoder_config_init(DeviceDesc::format, d.phyChannels, d.sampleRate);
        ma_result result = ma_decoder_init(Read, Seek, this, &config, &m_decoder);
        // A short MP3 can reach an ID3v1 tag while the decoder is still checking
        // consecutive frame headers. Retry only failed probes, and only as MP3.
        if (result != MA_SUCCESS && m_stream.ExcludeId3v1Trailer()) {
            config.encodingFormat = ma_encoding_format_mp3;
            result = ma_decoder_init(Read, Seek, this, &config, &m_decoder);
        }
        m_inited = result == MA_SUCCESS;
        if (! m_inited) {
            LOG_ERROR("init decoder failed: %s", ma_result_description(result));
        }
        return m_inited;
    }
    ma_uint64 NextPcmData(void* pData, ma_uint64 frameCount) {
        if (! m_inited) return 0;
        decltype(frameCount) readed { 0 };
        ma_result result = ma_decoder_read_pcm_frames(&m_decoder, pData, frameCount, &readed);
        return result == MA_SUCCESS ? readed : 0;
    }
    bool IsInited() { return m_inited; }
    void Reset() {
        if (! m_inited) return;
        ma_decoder_seek_to_pcm_frame(&m_decoder, 0);
    }

private:
    static ma_result Read(ma_decoder* pMaDecoder, void* pBufferOut, size_t bytesToRead,
                          size_t* pBytesRead) {
        auto* pDecoder = static_cast<Decoder<TStream>*>(pMaDecoder->pUserData);
        *pBytesRead    = pDecoder->m_stream.Read(pBufferOut, bytesToRead);
        return MA_SUCCESS;
    }
    static ma_result Seek(ma_decoder* pMaDecoder, ma_int64 byteOffset, ma_seek_origin origin) {
        auto* pDecoder = static_cast<Decoder<TStream>*>(pMaDecoder->pUserData);
        bool  ok       = pDecoder->m_stream.Seek(byteOffset, origin);
        return ok ? MA_SUCCESS : MA_ERROR;
    }
    bool       m_inited { false };
    ma_decoder m_decoder {};
    TStream    m_stream;
};

class Channel : NoCopy {
public:
    Channel()          = default;
    virtual ~Channel() = default;

    virtual ma_uint64 NextPcmData(void* pData, ma_uint32 frameCount) = 0;
    virtual void      PassDeviceDesc(const DeviceDesc&)              = 0;
    virtual bool      IsPlaying() const                             = 0;
    virtual bool      IsEnded() const                               = 0;
    virtual float     Volume() const                                = 0;
};

class Device : NoCopy {
public:
    Device() {}
    ~Device() { UnInit(); }
    Device(Device&& o) noexcept: m_device(std::exchange(o.m_device, ma_device())) {}
    Device& operator=(Device&& o) noexcept {
        m_device = std::exchange(o.m_device, ma_device());
        return *this;
    }

public:
    bool Init(const DeviceDesc& d) {
        if (IsInited()) return true; // already inited
        ma_result result;
        auto      config = GenMaDeviceConfig(d);
        Stop();
        result = ma_device_init(NULL, &config, &m_device);
        if (result == MA_SUCCESS) {
            LOG_INFO("sound device inited");
        }
        if (result != MA_SUCCESS || ! IsInited()) {
            LOG_ERROR("can't init sound device");
            UnInit();
            return false;
        }
        if (m_device.playback.format != ma_format_f32) {
            LOG_ERROR("wrong playback format");
            UnInit();
            return false;
        }
        if (ma_device_start(&m_device) != MA_SUCCESS) {
            LOG_ERROR("can't start sound device");
            UnInit();
            return false;
        }
        {
            std::unique_lock<std::mutex> lock { m_mutex };
            for (auto& el : m_channels) {
                el.chn->PassDeviceDesc(GetDesc());
            }
        }
        Start();
        return true;
    }
    bool IsInited() const { return m_device.state.value != ma_device_state_uninitialized; }
    void UnInit() {
        if (IsInited()) {
            LOG_INFO("uninit sound device");
        }
        UnmountAll();
        ma_device_uninit(&m_device); // always do it
    }
    // bool IsStarted() const { return ma_device_is_started(&m_device); }
    // bool IsStopped() const { return ma_device_get_state(&m_device) == MA_STATE_STOPPED; }
    void Start() {
        m_running = true;
        /*
        if(!IsStopped()) return;
        LOG_INFO("state: %d", ma_device_get_state(&m_device));
        if (ma_device_start(&m_device) != MA_SUCCESS) {
            LOG_ERROR("can't start sound device");
            //ma_device_uninit(&m_device);
        }
        */
    }
    void Stop() {
        m_running = false;
        /*
        if(!IsStarted()) return;
        LOG_INFO("state: %d", ma_device_get_state(&m_device));
        if(ma_device_stop(&m_device) != MA_SUCCESS){
            LOG_ERROR("can't stop sound device");
        }*/
    }
    float Volume() const { return m_volume; }
    bool  Muted() const { return m_muted; }
    void  SetMuted(bool v) { m_muted = v; }

    void SetVolume(float v) { m_volume = v; };
    void GetSpectrum(ma_uint32 resolution,
                     std::vector<float>* left,
                     std::vector<float>* right,
                     std::vector<float>* average) const {
        if (left == nullptr || right == nullptr || average == nullptr) return;

        const auto size = static_cast<size_t>(resolution);
        left->assign(size, 0.0f);
        right->assign(size, 0.0f);
        average->assign(size, 0.0f);
        if (size == 0) return;

        std::lock_guard<std::mutex> lock { m_spectrum_mutex };
        if (size >= m_spectrum_left.size()) {
            left->assign(m_spectrum_left.begin(), m_spectrum_left.end());
            right->assign(m_spectrum_right.begin(), m_spectrum_right.end());
            average->assign(m_spectrum_average.begin(), m_spectrum_average.end());
            return;
        }

        const size_t source_size = m_spectrum_left.size();
        for (size_t i = 0; i < size; i++) {
            const size_t begin = (i * source_size) / size;
            const size_t end   = std::max(begin + 1, ((i + 1) * source_size) / size);
            float left_peak { 0.0f };
            float right_peak { 0.0f };
            float average_peak { 0.0f };
            for (size_t j = begin; j < std::min(end, source_size); j++) {
                left_peak = std::max(left_peak, m_spectrum_left[j]);
                right_peak = std::max(right_peak, m_spectrum_right[j]);
                average_peak = std::max(average_peak, m_spectrum_average[j]);
            }
            (*left)[i] = left_peak;
            (*right)[i] = right_peak;
            (*average)[i] = average_peak;
        }
    }
    void MountChannel(std::shared_ptr<Channel> chn) {
        ChannelWrap chnw;
        chnw.chn = chn;
        chnw.chn->PassDeviceDesc(GetDesc());
        {
            std::unique_lock<std::mutex> lock { m_mutex };
            m_channels.push_back(chnw);
        }
    }
    void UnmountChannel(const Channel* channel) {
        // Explicit unmount waits for the current mixer read, independently of playback,
        // pause or mute. The owner keeps its reference until this call returns, so the
        // decoder is destroyed after the list lock is released, on the owning thread.
        std::unique_lock<std::mutex> lock { m_mutex };
        std::erase_if(m_channels,
                      [channel](const auto& item) { return item.chn.get() == channel; });
    }
    void UnmountAll() {
        {
            std::unique_lock<std::mutex> lock { m_mutex };
            m_channels.clear();
        }
    }
    DeviceDesc GetDesc() const {
        return DeviceDesc { .phyChannels = m_device.playback.channels,
                            .sampleRate  = m_device.sampleRate };
    }

private:
    static void data_callback(ma_device* pMaDevice, void* pOutput, const void* pInput,
                              ma_uint32 frameCount) {
        Device* pDevice = static_cast<Device*>(pMaDevice->pUserData);
        if (! pDevice->IsInited()) return;
        pDevice->data_callback(pOutput, pInput, frameCount);
    }
    void data_callback(void* pOutput, const void* pInput, ma_uint32 frameCount) {
        (void)pInput;
        if (! m_running || m_muted) return;
        const auto phyChannels    = m_device.playback.channels;
        const auto framesSize     = frameCount * phyChannels;
        const auto framesByteSize = framesSize * sizeof(float);
        {
            if (m_frameBuffer.size() < framesByteSize) m_frameBuffer.resize(framesByteSize);
            // std::memset(pOutput, 0, framesByteSize);
        }
        {
            std::unique_lock<std::mutex> lock { m_mutex };

            float* pOutput_float = static_cast<float*>(pOutput);
            float* pBuffer_float = reinterpret_cast<float*>(m_frameBuffer.data());
            std::fill_n(pOutput_float, framesSize, 0.0f);
            for (ma_uint32 i = 0; i < m_channels.size(); i++) {
                if (! m_channels[i].chn->IsPlaying()) continue;
                ma_uint64 framesReaded =
                    m_channels[i].chn->NextPcmData(m_frameBuffer.data(), frameCount);
                if (framesReaded != 0) {
                    const float channel_volume = m_channels[i].chn->Volume();
                    const float master_volume = m_volume;
                    const float effective_volume = master_volume * channel_volume;
                    for (size_t i = 0; i < framesSize; i++)
                        pOutput_float[i] += effective_volume * pBuffer_float[i];

                    // Trace the gain actually consumed by the mixer, not merely a script's
                    // requested value. A zero-gain looping stream may continue decoding while
                    // contributing no samples. Emit only its first decoded buffer and gain
                    // transitions, plus its first audible contribution when an intro begins with
                    // silence. A positive-gain channel is scanned until that witness exists; muted
                    // loops do not incur a repeated peak scan. All extra work is opt-in.
                    auto& channel = m_channels[i];
                    if (TraceSoundMixEnabled() &&
                        (! channel.mix_traced || channel.traced_volume != channel_volume ||
                         channel.traced_master_volume != master_volume ||
                         (! channel.audible_traced && effective_volume != 0.0f))) {
                        float source_peak = 0.0f;
                        for (size_t sample = 0; sample < framesSize; sample++) {
                            source_peak = std::max(source_peak, std::abs(pBuffer_float[sample]));
                        }
                        const float contribution_peak = std::abs(effective_volume) * source_peak;
                        if (! channel.mix_traced || channel.traced_volume != channel_volume ||
                            channel.traced_master_volume != master_volume || contribution_peak > 0.0f) {
                            LOG_INFO("SceneSoundMix: channel=%p volume=%.6f master=%.6f frames=%llu "
                                     "source_peak=%.6f contribution_peak=%.6f",
                                     static_cast<void*>(channel.chn.get()),
                                     channel_volume,
                                     master_volume,
                                     static_cast<unsigned long long>(framesReaded),
                                     source_peak,
                                     contribution_peak);
                        }
                        channel.audible_traced = channel.audible_traced || contribution_peak > 0.0f;
                        channel.mix_traced = true;
                        channel.traced_volume = channel_volume;
                        channel.traced_master_volume = master_volume;
                    }
                }
            }
        }
        AnalyzeSpectrum(static_cast<const float*>(pOutput), frameCount, phyChannels, m_device.sampleRate);
    }
    ma_device_config GenMaDeviceConfig(const DeviceDesc& d) {
        ma_device_config config  = ma_device_config_init(ma_device_type_playback);
        config.sampleRate        = d.sampleRate;
        config.playback.format   = ma_format_f32;
        config.playback.channels = d.phyChannels;
        config.dataCallback      = data_callback;
        config.pUserData         = (void*)this;
        return config;
    }

    static float GoertzelMagnitude(const float* samples, ma_uint32 frame_count, ma_uint32 channels,
                                   ma_uint32 channel_index, ma_uint32 sample_rate,
                                   double target_frequency) {
        if (samples == nullptr || frame_count == 0 || channels == 0 || sample_rate == 0) return 0.0f;

        const auto actual_channel = std::min(channel_index, channels - 1);
        const double omega = (2.0 * std::numbers::pi * target_frequency) / static_cast<double>(sample_rate);
        const double coeff = 2.0 * std::cos(omega);
        double s_prev { 0.0 };
        double s_prev2 { 0.0 };

        for (ma_uint32 i = 0; i < frame_count; i++) {
            const double sample = samples[i * channels + actual_channel];
            const double s      = sample + coeff * s_prev - s_prev2;
            s_prev2             = s_prev;
            s_prev              = s;
        }

        const double power =
            std::max(0.0, s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2);
        return static_cast<float>(std::sqrt(power) / static_cast<double>(frame_count));
    }

    void AnalyzeSpectrum(const float* samples, ma_uint32 frame_count, ma_uint32 channels,
                         ma_uint32 sample_rate) {
        if (samples == nullptr || frame_count == 0 || channels == 0 || sample_rate == 0) return;

        constexpr double min_frequency = 20.0;
        const double nyquist = std::max(min_frequency, static_cast<double>(sample_rate) * 0.5);
        std::array<float, 64> left {};
        std::array<float, 64> right {};
        std::array<float, 64> average {};

        for (size_t band = 0; band < average.size(); band++) {
            const double t = (static_cast<double>(band) + 0.5) / static_cast<double>(average.size());
            const double frequency = min_frequency * std::pow(nyquist / min_frequency, t);
            left[band] = std::min(2.0f,
                                  GoertzelMagnitude(samples, frame_count, channels, 0, sample_rate, frequency) *
                                      4.0f);
            right[band] = std::min(2.0f,
                                   GoertzelMagnitude(samples,
                                                     frame_count,
                                                     channels,
                                                     channels > 1 ? 1u : 0u,
                                                     sample_rate,
                                                     frequency) *
                                       4.0f);
            average[band] = (left[band] + right[band]) * 0.5f;
        }

        std::lock_guard<std::mutex> lock { m_spectrum_mutex };
        m_spectrum_left = left;
        m_spectrum_right = right;
        m_spectrum_average = average;
    }

private:
    struct ChannelWrap {
        std::shared_ptr<Channel> chn;
        bool                    mix_traced { false };
        bool                    audible_traced { false };
        float                   traced_volume { 0.0f };
        float                   traced_master_volume { 0.0f };
    };
    ma_device         m_device {}; // must init c struct
    std::mutex        m_mutex;     // for operating channel vector
    std::atomic<bool> m_running { false };

    float m_volume { 1.0f };
    bool  m_muted { false };

    std::vector<ChannelWrap> m_channels;
    std::vector<uint8_t>     m_frameBuffer;
    mutable std::mutex       m_spectrum_mutex;
    std::array<float, 64>    m_spectrum_left {};
    std::array<float, 64>    m_spectrum_right {};
    std::array<float, 64>    m_spectrum_average {};
};

} // namespace miniaudio
