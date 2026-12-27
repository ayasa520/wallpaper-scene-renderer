#pragma once

#include <unordered_map>
#include "Fs/Fs.h"
#include "Fs/CBinaryStream.h"

namespace wallpaper
{
namespace fs
{
class WPPkgFs : public Fs {
public:
    virtual ~WPPkgFs() = default;
    static std::unique_ptr<WPPkgFs> CreatePkgFs(std::string_view pkgpath);

private:
    WPPkgFs() = default;

public:
    bool                            Contains(std::string_view path) const override;
    std::shared_ptr<IBinaryStream>  Open(std::string_view path) override;
    std::shared_ptr<IBinaryStreamW> OpenW(std::string_view path) override;

private:
    struct PkgFile {
        std::string path;

        idx offset { 0 };
        idx length { 0 };
    };

    void AddEntry(const std::string& path, idx offset, idx length);

    std::shared_ptr<CBinaryStream<IBinaryStream>> m_package;
    // Keyed by the case-folded entry path (see PkgLookupKey); PkgFile::path keeps the authored name.
    std::unordered_map<std::string, PkgFile> m_files;
};
} // namespace fs
} // namespace wallpaper
