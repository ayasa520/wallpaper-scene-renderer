#pragma once
#include "Interface/IImageParser.h"
#include "Fs/VFS.h"

namespace wallpaper
{

class WPTexImageParser : public IImageParser {
public:
    WPTexImageParser(fs::VFS* vfs, std::string cache_namespace = {})
        : m_vfs(vfs), m_cache_namespace(std::move(cache_namespace)) {}
    virtual ~WPTexImageParser() = default;

    std::shared_ptr<Image> Parse(const std::string&, ImageRead = ImageRead::Required) override;
    ImageHeader ParseHeader(const std::string&, ImageRead = ImageRead::Required) override;
    VideoPayload           OpenVideo(const std::string&) override;

private:
    fs::VFS* m_vfs;
    std::string m_cache_namespace;
};
} // namespace wallpaper
