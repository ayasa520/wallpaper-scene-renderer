#pragma once

#include "Video/Decode.hpp"

namespace wallpaper::video {

// A single packed plane borrowed for the duration of a Vulkan import. The
// caller holds the source GstBuffer until the GPU has finished reading it.
class DmaBufFrame {
public:
    DmaBufFrame(const FrameFormat& format, GstBuffer* buffer);
    ~DmaBufFrame();
    DmaBufFrame(const DmaBufFrame&) = delete;
    DmaBufFrame& operator=(const DmaBufFrame&) = delete;
    explicit operator bool() const { return fd >= 0; }

    int fd { -1 };
    uint32_t width {}, height {};
    uint32_t fourcc {};
    uint64_t modifier {}, size {};
    uint32_t offset {}, stride {};

private:
    bool exported_ {};
};

} // namespace wallpaper::video
