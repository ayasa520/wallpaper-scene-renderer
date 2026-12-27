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
// include inactive sampler slots and uncommitted user selections.
enum class ImageRead { Required, Probe };

class IImageParser {
public:
    IImageParser()                                                 = default;
    virtual ~IImageParser()                                        = default;
    virtual std::shared_ptr<Image> Parse(const std::string&, ImageRead = ImageRead::Required) = 0;
    virtual ImageHeader ParseHeader(const std::string&, ImageRead = ImageRead::Required) = 0;
    virtual VideoPayload           OpenVideo(const std::string&)   = 0;
};
} // namespace wallpaper
