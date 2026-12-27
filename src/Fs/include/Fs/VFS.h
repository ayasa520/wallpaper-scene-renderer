#pragma once
#include <atomic>
#include <cstdint>
#include <vector>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <algorithm>
#include "Fs.h"
#include "Utils/Logging.h"
#include "Core/NoCopyMove.hpp"

namespace wallpaper
{
namespace  fs
{

/*
 * path like: /root/dir1/dir2/file
 * not resolve "." "..", empty dir name as this using full path match
 */

class VFS : NoCopy,NoMove {
public:
	struct MountedFs {
		std::string name;
		std::string mountPoint; // full path of mount point in "/", last char can't be "/"
		std::unique_ptr<Fs> fs;
		static bool CheckMountPoint(const std::string_view mountPoint) {
			return mountPoint[mountPoint.size()-1] != '/';
		}
		static bool InMountPoint(const std::string_view mountPoint, const std::string_view path) {
			return path.compare(0, mountPoint.size() + 1, std::string(mountPoint) + '/') == 0;
		}
		static std::string GetPathInMount(const std::string_view mountPoint, const std::string_view path) {
			return std::string(path.substr(mountPoint.size()));
		}
	};
public:
    explicit VFS(bool builtin_shaders = true)
        : m_builtinShaders(builtin_shaders),
          m_identity(s_next_identity.fetch_add(1, std::memory_order_relaxed)) {}
    bool UsesBuiltinShaders() const { return m_builtinShaders; }
	~VFS() = default;

    uint64_t Identity() const {
        // Scene reloads build a fresh VFS even when the same SceneWallpaper instance is reused.
        // Runtime caches can therefore use this stable per-VFS identity to keep same-path assets
        // isolated between wallpapers without re-reading large immutable files on every text tick.
        return m_identity;
    }

	bool Mount(std::string_view mountpoint, std::unique_ptr<Fs> fs, std::string_view name="") {
		if(!MountedFs::CheckMountPoint(mountpoint) || !fs) return false;

		m_mountedFss.push_back({std::string(name), std::string(mountpoint), std::move(fs)});
		return true;
	}
	bool Unmount(std::string_view mountpoint) {
		for(auto iter = m_mountedFss.rbegin();iter < m_mountedFss.rend();iter++) {
			if(iter->mountPoint == mountpoint) {
				m_mountedFss.erase((++iter).base());
				return true;
			}
		}
		LOG_INFO("mount point not exist");
		return false;
	}
	bool IsMounted(std::string_view name) {
		for(const auto& el:m_mountedFss) {
			if(el.name == name)
				return true;
		}
		return false;
	}
	// During loading the owner needs the first mandatory read
	// that failed. Ordinary Contains probes and misses in other mounts
	// (notably the cache) must never prevent a scene from loading.
	void TrackRequiredReads(std::string_view mountPoint) {
		std::lock_guard lock(m_readErrorMutex);
		m_trackedMount = mountPoint;
		m_firstReadError.clear();
	}
	std::string FirstReadError() {
		std::lock_guard lock(m_readErrorMutex);
		return m_firstReadError;
	}
	std::string FinishTrackingReads() {
		std::lock_guard lock(m_readErrorMutex);
		m_trackedMount.clear();
		return std::move(m_firstReadError);
	}
	void ReportInvalidFile(std::string_view path) {
		RecordReadError(path, "invalid file: ");
	}
	bool Require(std::string_view path) {
		if (Contains(path)) return true;
		RecordReadError(path, "missing file: ");
		return false;
	}
	std::shared_ptr<IBinaryStream> Open(std::string_view path) {
		auto file = TryOpen(path);
		if (!file) {
			RecordReadError(path, "missing file: ");
			LOG_ERROR("not found \"%.*s\" in vfs", static_cast<int>(path.size()), path.data());
		}
		return file;
	}
	std::shared_ptr<IBinaryStream> TryOpen(std::string_view path) {
        auto find_it = std::find_if(m_mountedFss.rbegin(), m_mountedFss.rend(), [this, &path](const auto& mfs) {
			return CanRead(mfs, path) &&
                   mfs.fs->Contains(MountedFs::GetPathInMount(mfs.mountPoint, path));
        });
        if (find_it == m_mountedFss.rend()) return nullptr;
        return find_it->fs->Open(MountedFs::GetPathInMount(find_it->mountPoint, path));
	}
	std::shared_ptr<IBinaryStreamW> OpenW(std::string_view path) {
        auto find_it = std::find_if(m_mountedFss.rbegin(), m_mountedFss.rend(), [this, &path](const auto& mfs) {
			return CanRead(mfs, path) &&
                   mfs.fs->Contains(MountedFs::GetPathInMount(mfs.mountPoint, path));
        });
        if (find_it == std::rend(m_mountedFss)) {
            find_it = std::find_if(m_mountedFss.rbegin(), m_mountedFss.rend(), [this, &path](const auto& mfs) {
			    return CanRead(mfs, path);
            });
        }
        if(find_it != std::rend(m_mountedFss))
            return find_it->fs->OpenW(MountedFs::GetPathInMount(find_it->mountPoint, path));
		LOG_ERROR("not found \"%s\" in vfs", path.data());
		return nullptr;
	}
	bool Contains(std::string_view path) const {
		return ContainsBeforeMount(path, {});
	}
	bool ContainsInMount(std::string_view path, std::string_view name) const {
		for (auto it = m_mountedFss.rbegin(); it != m_mountedFss.rend(); ++it) {
			// The effect profile can probe the library layout without opening
			// shader files or replacing a project stage.
			if (it->name == name && MountedFs::InMountPoint(it->mountPoint, path))
				return it->fs->Contains(MountedFs::GetPathInMount(it->mountPoint, path));
		}
		return false;
	}
	// A project may replace just one stage of a shader pair. Check for such
	// overrides in higher-priority mounts without opening the shared file.
	bool ContainsBeforeMount(std::string_view path, std::string_view fallback) const {
		for(auto iter = m_mountedFss.rbegin();iter < m_mountedFss.rend();iter++) {
			auto& el = *iter;
			if(!fallback.empty() && el.name == fallback) break;
			if(CanRead(el, path)) {
				auto mpath = MountedFs::GetPathInMount(el.mountPoint, path);
				if(el.fs->Contains(mpath))
					return true;
			}
		}
		return false;
	}
private:
    // The project mount can override either source. Library materials,
    // fonts and textures remain available even when shaders are embedded.
    bool CanRead(const MountedFs& mount, std::string_view path) const {
        if (!MountedFs::InMountPoint(mount.mountPoint, path)) return false;
        return mount.name != "assets" || !m_builtinShaders ||
               (path.find("/shaders/") == path.npos && !path.ends_with(".vert") &&
                !path.ends_with(".geom") && !path.ends_with(".frag") && !path.ends_with(".h"));
    }
    const bool m_builtinShaders;
	void RecordReadError(std::string_view path, std::string_view reason) {
		std::lock_guard lock(m_readErrorMutex);
		if (!m_trackedMount.empty() && m_firstReadError.empty() &&
		    MountedFs::InMountPoint(m_trackedMount, path))
			m_firstReadError = std::string(reason).append(path);
	}
	std::mutex m_readErrorMutex;
	std::string m_trackedMount;
	std::string m_firstReadError;
	std::vector<MountedFs> m_mountedFss;
    uint64_t m_identity { 0 };
    inline static std::atomic<uint64_t> s_next_identity { 1 };
};

inline std::string GetFileContent(fs::VFS& vfs, std::string_view path) {
	auto f = vfs.Open(path);
	if(f) return f->ReadAllStr();	
	return "";
} 

}
}
