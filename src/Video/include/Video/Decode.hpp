#pragma once

#include <gst/gst.h>
#include <gst/video/video.h>

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace wallpaper::video {

// A packaged movie can be much larger than the decoder's working set.
// Reads use byte offsets relative to the start of the embedded track.
struct Stream {
    uint64_t size;
    std::function<bool(uint64_t, std::span<uint8_t>)> read;
    bool matroska {};
};
using Source = std::variant<const char*, Stream>;

struct Device {
    const char* render_node;
    std::span<const uint8_t> uuid;
    uint32_t vendor_id;
    bool export_memory_fd;
    bool va_import;
};

enum class Transfer { CudaYuv420, VaBgra, System };

struct Decoder {
    std::string factory;
    Transfer transfer;
    std::string postprocessor;
    int cuda_device { -1 };

    const char* name() const;
};

struct DecodePlan {
    std::string codec;
    std::string parser;
    std::vector<Decoder> decoders;
    size_t index { 0 };

    explicit operator bool() const { return index < decoders.size(); }
    const Decoder& current() const { return decoders[index]; }
    bool advance();
};

// Probing and playback use the same track. Only parser framing fields may
// change between demux and decode. Profile, bit depth and size still matter.
DecodePlan PlanPlayback(const Source& source, const Device& device);
DecodePlan SelectDecoders(const GstCaps* input, const Device& device);

// Returns a new pipeline in NULL state. The caller can attach optional audio
// to "demux" and install callbacks on "sink" before preroll.
GstElement* CreatePipeline(const Source& source, const DecodePlan& plan);

// Both GPU conversion kernels read eight significant bits per YUV sample.
// The matrix uses 8.8 fixed point and the chroma offsets are in 16.16 luma units.
struct YuvConversion {
    int32_t y_offset, y_scale, r_v, g_u, g_v, b_u;
    uint32_t chroma_off_x_fp, chroma_off_y_fp;
    GstVideoColorMatrix matrix;
};

// A decoder may renegotiate mid-stream. Holding the current caps makes
// identity comparison safe and avoids parsing caps for every GPU frame.
class FrameFormat {
public:
    FrameFormat() = default;
    ~FrameFormat() { reset(); }
    FrameFormat(const FrameFormat&) = delete;
    FrameFormat& operator=(const FrameFormat&) = delete;

    void reset();
    bool update(GstCaps* caps);
    const GstVideoInfo& info() const { return input_; }
    const YuvConversion& yuv() const { return yuv_; }

    struct Rect {
        int x, y, width, height;
        bool operator==(const Rect&) const = default;
    };
    struct Target {
        GstVideoFormat format;
        int width, height;
        Rect source {};
        Rect destination {};
        bool operator==(const Target&) const = default;
    };

    // Write packed pixels directly into the mapped Vulkan transfer buffer.
    // Empty rectangles select the full source and destination.
    bool convert(GstBuffer* buffer, void* mapped, const Target& target);

private:
    friend class DmaBufFrame;
    uint32_t drm_fourcc_ {};
    uint64_t drm_modifier_ {};
    GstCaps* caps_ {};
    GstVideoInfo input_ {};
    YuvConversion yuv_ {};
    GstVideoInfo output_ {};
    GstVideoConverter* converter_ {};
    Target target_ {};
};

} // namespace wallpaper::video
