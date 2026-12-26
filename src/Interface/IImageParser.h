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
};

class IImageParser {
public:
    IImageParser()                                                 = default;
    virtual ~IImageParser()                                        = default;
    virtual std::shared_ptr<Image> Parse(const std::string&)       = 0;
    virtual ImageHeader            ParseHeader(const std::string&) = 0;
    virtual VideoPayload           OpenVideo(const std::string&)   = 0;
};
} // namespace wallpaper
