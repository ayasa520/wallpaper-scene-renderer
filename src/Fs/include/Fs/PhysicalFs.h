#pragma once

#include <filesystem>
#include "Fs.h"
#include "CBinaryStream.h"
#include "Utils/Logging.h"

namespace wallpaper
{
namespace fs
{

class PhysicalFs : public Fs {
public:
    PhysicalFs(std::string_view physicalPath): m_path(physicalPath) {}
    virtual ~PhysicalFs() = default;
    bool Contains(std::string_view path) const override {
        auto fullpath = m_path / path.substr(1);
        std::error_code error;
        return std::filesystem::exists(fullpath, error);
    }
    std::shared_ptr<IBinaryStream> Open(std::string_view path) override {
        return CreateCBinaryStream(FullPath(path));
    }
    std::shared_ptr<IBinaryStreamW> OpenW(std::string_view path) override {
        std::filesystem::path full_path { FullPath(path) };
        std::error_code error;
        std::filesystem::create_directories(full_path.parent_path(), error);
        if (error) return {};
        return CreateAtomicBinaryStreamW(full_path.native());
    }

private:
    std::string FullPath(std::string_view path) const {
        auto fullpath = m_path / path.substr(1);
        return fullpath.string();
    }
    std::filesystem::path m_path;
};

inline std::unique_ptr<PhysicalFs> CreatePhysicalFs(std::string_view path, bool create = false) {
    const std::filesystem::path directory(path);
    std::error_code error;
    if (create) {
        // Multiple outputs can open an empty cache at the same time. A
        // false return also means another worker already made the directory.
        std::filesystem::create_directories(directory, error);
        if (error) {
            LOG_ERROR("cannot create directory '%s': %s", directory.c_str(), error.message().c_str());
            return nullptr;
        }
    } else if (!std::filesystem::exists(directory, error)) {
        LOG_ERROR("missing directory '%s'", directory.c_str());
        return nullptr;
    }
    return std::make_unique<PhysicalFs>(path);
}
} // namespace fs
} // namespace wallpaper
