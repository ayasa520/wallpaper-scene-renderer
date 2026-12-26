#pragma once

#include "Video/Decode.hpp"

#include <utility>

namespace wallpaper::video {

// Own the packed plane fd until a Vulkan import consumes it. The caller
// also holds the GstBuffer until the GPU has finished reading the surface.
class DmaBufFrame {
public:
    DmaBufFrame(const FrameFormat& format, GstBuffer* buffer);
    ~DmaBufFrame();
    DmaBufFrame(const DmaBufFrame&) = delete;
    DmaBufFrame& operator=(const DmaBufFrame&) = delete;
    explicit operator bool() const { return fd >= 0; }
    int release_fd() { return std::exchange(fd, -1); }

    int fd { -1 };
    uint32_t width {}, height {};
    uint32_t fourcc {};
    uint64_t modifier {}, size {};
    uint32_t offset {}, stride {};
};

} // namespace wallpaper::video
