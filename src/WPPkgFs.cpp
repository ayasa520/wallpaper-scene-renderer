#include "WPPkgFs.hpp"
#include "Utils/Logging.h"
#include "Fs/LimitedBinaryStream.h"
#include "Fs/CBinaryStream.h"
#include "Utils/Platform.hpp"
#include "Utils/Sha.hpp"
#include "WPCommon.hpp"
#include <filesystem>
#include <span>
#include <vector>

using namespace wallpaper;
using namespace wallpaper::fs;

namespace
{
constexpr std::string_view PKG_CACHE_DIR { "hanabi-scene/pkg-index01" };

constexpr int PKG_CACHE_VERSION = 2;

struct CachePkgFile {
    std::string path;
    idx         offset { 0 };
    idx         length { 0 };
};

bool ReadSizedString(IBinaryStream& file, isize end, std::string& value) {
    if (end - file.Tell() < 4) return false;
    const auto size = file.ReadInt32();
    if (size <= 0 || size > end - file.Tell()) return false;
    value.resize(static_cast<usize>(size));
    return file.Read(value.data(), value.size()) == value.size();
}

void WriteSizedString(IBinaryStreamW& file, std::string_view value) {
    file.WriteInt32(static_cast<i32>(value.size()));
    file.Write(value.data(), value.size());
}

template<typename T>
bool ReadPod(IBinaryStream& file, T& value) {
    return file.Read(&value, sizeof(value)) == sizeof(value);
}

template<typename T>
void WritePod(IBinaryStreamW& file, const T& value) {
    file.Write(&value, sizeof(value));
}

// A package stores offsets relative to the end of its directory. Cached
// offsets are already absolute and may extend past the signed 32-bit range.
bool ReadDirectory(IBinaryStream& input, isize end, isize package_size, bool cached,
                   std::string& version, std::vector<CachePkgFile>& files) {
    if (!ReadSizedString(input, end, version) || end - input.Tell() < 4) return false;
    const auto count = input.ReadInt32();
    const int record_size = cached ? 16 : 8;
    if (count < 0 || count > (end - input.Tell()) / (5 + record_size)) return false;

    files.clear();
    files.reserve(static_cast<usize>(count));
    for (i32 i = 0; i < count; ++i) {
        auto& file = files.emplace_back();
        if (!ReadSizedString(input, end, file.path) || end - input.Tell() < record_size)
            return false;
        if (cached) {
            int64_t offset, length;
            if (!ReadPod(input, offset) || !ReadPod(input, length) || offset < 0 || length < 0 ||
                offset > package_size || length > package_size - offset) return false;
            file.offset = static_cast<idx>(offset);
            file.length = static_cast<idx>(length);
        } else {
            file.path.insert(0, 1, '/');
            file.offset = input.ReadInt32();
            file.length = input.ReadInt32();
        }
    }
    if (cached) return input.Tell() == end;
    const auto start = input.Tell();
    for (auto& file : files) {
        if (file.offset < 0 || file.length < 0 || file.offset > package_size - start ||
            file.length > package_size - start - file.offset) return false;
        file.offset += start;
    }
    return true;
}

std::filesystem::path GetPkgCachePath(std::string_view pkgpath) {
    const auto sha = utils::genSha1(std::span<const char>(pkgpath.data(), pkgpath.size()));
    return platform::GetCachePath(PKG_CACHE_DIR) / (sha + ".wpkg");
}

// Package lookups are case-insensitive: entry names and requested paths are both folded to
// lowercase before they meet. Only ASCII A-Z is folded, so UTF-8 multibyte sequences in
// authored directory names pass through untouched and keep hashing to the same key.
std::string PkgLookupKey(std::string_view path) {
    std::string key(path);
    for (auto& ch : key) {
        if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + ('a' - 'A'));
    }
    return key;
}

bool LoadPkgFilesFromCache(std::string_view pkgpath, std::string_view identity, isize package_size,
                           std::string& version, std::vector<CachePkgFile>& files) {
    const auto cache_path = GetPkgCachePath(pkgpath);
    std::error_code ec;
    // The index is optional on first package load. Its absence is a normal miss, so do not
    // send a missing path to the mandatory-file opener. Existing paths and metadata errors
    // still reach that opener, preserving diagnostics for actual I/O failures.
    if (! std::filesystem::exists(cache_path, ec) && ! ec) return false;

    auto cache_file = CreateCBinaryStream(cache_path.string());
    if (! cache_file) return false;

    if (ReadVersion("WPKG", *cache_file) != PKG_CACHE_VERSION) return false;
    const auto end = cache_file->Size();
    std::string stored;
    if (!ReadSizedString(*cache_file, end, stored) || stored != identity) return false;
    return ReadDirectory(*cache_file, end, package_size, true, version, files);
}

void SavePkgFilesToCache(std::string_view pkgpath, std::string_view identity,
                         std::string_view version, std::span<const CachePkgFile> files) {
    const auto cache_path = GetPkgCachePath(pkgpath);
    std::error_code ec;
    std::filesystem::create_directories(cache_path.parent_path(), ec);

    auto cache_file = CreateAtomicBinaryStreamW(cache_path.string());
    if (! cache_file) return;

    WriteVersion("WPKG", *cache_file, PKG_CACHE_VERSION);
    WriteSizedString(*cache_file, identity);
    WriteSizedString(*cache_file, version);
    cache_file->WriteInt32(static_cast<i32>(files.size()));
    for (const auto& file : files) {
        WriteSizedString(*cache_file, file.path);
        WritePod<int64_t>(*cache_file, file.offset);
        WritePod<int64_t>(*cache_file, file.length);
    }
}
} // namespace

std::unique_ptr<WPPkgFs> WPPkgFs::CreatePkgFs(std::string_view pkgpath) {
    auto pkgfs = std::unique_ptr<WPPkgFs>(new WPPkgFs());
    auto& package = pkgfs->m_package;
    package = CreateCBinaryStream(pkgpath);
    if (!package) return nullptr;

    // Bind both the index and later lazy reads to this open revision. A
    // workshop update can replace the path while the old scene is still live.
    const auto size = package->Size();
    const auto stamp = package->CacheIdentity();
    const auto identity = stamp + ':' + std::to_string(size);
    std::string version;
    std::vector<CachePkgFile> files;
    if (stamp.empty() || !LoadPkgFilesFromCache(pkgpath, identity, size, version, files)) {
        if (!ReadDirectory(*package, size, size, false, version, files)) {
            LOG_ERROR("Invalid package directory in %.*s", static_cast<int>(pkgpath.size()),
                      pkgpath.data());
            return nullptr;
        }
        if (!stamp.empty() && stamp == package->CacheIdentity())
            SavePkgFilesToCache(pkgpath, identity, version, files);
    }
    LOG_INFO("pkg version: %s", version.c_str());
    pkgfs->m_files.reserve(files.size());
    for (const auto& file : files) pkgfs->AddEntry(file.path, file.offset, file.length);
    return pkgfs;
}

void WPPkgFs::AddEntry(const std::string& path, idx offset, idx length) {
    // The authored entry name is kept for diagnostics; the map key is the folded lookup key so a
    // model or material that spells a directory with different casing than the packer still
    // resolves to the same package entry.
    m_files.insert({ PkgLookupKey(path), { path, offset, length } });
}

bool WPPkgFs::Contains(std::string_view path) const {
    return m_files.count(PkgLookupKey(path)) > 0;
}

std::shared_ptr<IBinaryStream> WPPkgFs::Open(std::string_view path) {
    const auto entry = m_files.find(PkgLookupKey(path));
    if (entry == m_files.end()) return nullptr;

    return std::make_shared<LimitedBinaryStream>(m_package, entry->second.offset, entry->second.length);
}

std::shared_ptr<IBinaryStreamW> WPPkgFs::OpenW(std::string_view) { return nullptr; }
