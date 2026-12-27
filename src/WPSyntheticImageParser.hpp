#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "Interface/IImageParser.h"

namespace wallpaper
{

class WPSyntheticImageParser : public IImageParser {
public:
    explicit WPSyntheticImageParser(std::unique_ptr<IImageParser> fallback)
        : m_fallback(std::move(fallback)) {}
    ~WPSyntheticImageParser() override;

    std::shared_ptr<Image> Parse(const std::string& name, ImageRead = ImageRead::Required) override;
    ImageHeader ParseHeader(const std::string& name, ImageRead = ImageRead::Required) override;
    VideoPayload           OpenVideo(const std::string& name) override {
        return m_fallback ? m_fallback->OpenVideo(name) : VideoPayload {};
    }

    void RegisterImage(std::string key, std::shared_ptr<Image> image);
    void UnregisterImage(const std::string& key);
    void CacheHeadersDuringLoad(bool enabled);
    size_t TrackedImageCount() const;
    size_t TrackedBytes() const;

private:
    std::unique_ptr<IImageParser>                    m_fallback;
    std::unordered_map<std::string, std::shared_ptr<Image>> m_images;
    std::optional<std::unordered_map<std::string, ImageHeader>> m_loadHeaders;
    mutable std::mutex                               m_mutex;
};

WPSyntheticImageParser* AsSyntheticImageParser(IImageParser* parser);

} // namespace wallpaper
