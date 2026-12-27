#pragma once

#include "PhysicalFs.h"
#include <map>
#include <mutex>

namespace wallpaper::fs
{
// A project can reference an effect material or program by its short path.
// An asset library can store these files at the root or inside the effect
// that owns them. Avoid scanning preview projects and unrelated subtrees.
class SharedAssetsFs final : public PhysicalFs {
public:
    explicit SharedAssetsFs(std::string_view root) : PhysicalFs(root), m_root(root) {}

    bool Contains(std::string_view path) const override {
        return !Resolve(path).empty();
    }

    std::shared_ptr<IBinaryStream> Open(std::string_view path) override {
        auto file = Resolve(path);
        if (file.empty()) return {};
        return PhysicalFs::Open(file);
    }

    std::shared_ptr<IBinaryStreamW> OpenW(std::string_view) override { return {}; }

private:
    std::string_view Resolve(std::string_view path) const {
        if (PhysicalFs::Contains(path)) return path;
        if (!path.starts_with("/shaders/") && !path.starts_with("/materials/") &&
            !path.starts_with("/models/") && !path.starts_with("/particles/"))
            return {};
        std::call_once(m_indexed, [this] {
            IndexPackages("effects");
            IndexPackages("quickeffects");
            IndexPackages("zcompat/scene/shaders", true);
        });
        const auto found = m_effectFiles.find(path);
        return found == m_effectFiles.end() ? std::string_view {} : std::string_view(found->second);
    }

    void IndexPackages(std::string_view family, bool compatibility = false) const {
        namespace sys = std::filesystem;
        std::error_code error;
        for (sys::directory_iterator dirs(m_root / family, error), end;
             !error && dirs != end; dirs.increment(error)) {
            std::error_code folder_error;
            if (!dirs->is_directory(folder_error)) continue;
            if (compatibility) {
                IndexFolder(dirs->path(), "/shaders/" + dirs->path().filename().string());
                continue;
            }
            for (const auto* section : { "materials", "shaders", "models", "particles" }) {
                const auto folder = dirs->path() / section / family;
                IndexFolder(folder, "/" + std::string(section) + "/" + std::string(family));
            }
        }
    }

    void IndexFolder(const std::filesystem::path& directory, const std::string& prefix) const {
        std::error_code ec;
        for (std::filesystem::directory_iterator files(directory, ec), end;
             !ec && files != end; files.increment(ec)) {
            std::error_code file_error;
            if (!files->is_regular_file(file_error)) continue;
            const auto key = prefix + "/" + files->path().filename().string();
            auto [entry, inserted] = m_effectFiles.try_emplace(
                key, "/" + files->path().lexically_relative(m_root).generic_string());
            // Ambiguous aliases must be resolved by an explicit root
            // file, independent of filesystem enumeration order.
            if (!inserted) entry->second.clear();
        }
    }

    const std::filesystem::path m_root;
    mutable std::once_flag m_indexed;
    mutable std::map<std::string, std::string, std::less<>> m_effectFiles;
};
} // namespace wallpaper::fs
