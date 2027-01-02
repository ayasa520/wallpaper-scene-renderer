#pragma once
#include "Image.hpp"
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace wallpaper
{
struct VideoPayload {
    uint64_t size {};
    i32 width {}, height {};
    std::function<bool(uint64_t, std::span<uint8_t>)> read;
    bool matroska {};
};

// Only inputs committed to the scene can fail its initial load. Probes
// include inactive sampler slots and uncommitted user selections. A prefetch
// can also decline a file outside its memory budget. The actual consumer
// retries any such miss through the ordinary required read.
enum class ImageRead { Required, RequiredInline, Probe, Prefetch };
constexpr bool IsRequiredRead(ImageRead mode) {
    return mode == ImageRead::Required || mode == ImageRead::RequiredInline;
}
inline constexpr size_t kImagePrefetchBytes = 96 * 1024 * 1024;

class IImageParser {
public:
    IImageParser()                                                 = default;
    virtual ~IImageParser()                                        = default;
    virtual std::shared_ptr<Image> Parse(const std::string&, ImageRead = ImageRead::Required) = 0;
    virtual ImageHeader ParseHeader(const std::string&, ImageRead = ImageRead::Required) = 0;
    virtual VideoPayload           OpenVideo(const std::string&)   = 0;
};
} // namespace wallpaper
