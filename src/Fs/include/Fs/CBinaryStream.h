#pragma once

#include <cstdio>
#include <string>
#include <string_view>
#include <limits>
#include <cassert>
#include <memory>
#include <filesystem>
#ifdef __linux__
#include <cerrno>
#include <cstdlib>
#include <exception>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <mutex>
#endif
#include "IBinaryStream.h"
#include "Utils/Logging.h"

namespace wallpaper
{
namespace fs
{
template<typename TBinaryStream>
class CBinaryStream : public TBinaryStream {
public:
    virtual ~CBinaryStream() { Close(); }

protected:
    CBinaryStream(std::string_view path, std::FILE* file): m_path(path), m_file(file) {}
    bool Close() noexcept {
        if (!m_file) return true;
        const bool ok = !std::ferror(m_file);
        const int result = std::fclose(m_file);
        m_file = nullptr;
        return ok && result == 0;
    }
    virtual usize Write_impl(const void* buffer, usize sizeInBytes) override {
        return std::fwrite(buffer, sizeInBytes, 1, m_file);
    }

public:
    virtual usize Read(void* buffer, usize sizeInBytes) override {
        return sizeInBytes * std::fread(buffer, sizeInBytes, 1, m_file);
    }
    // Once the package index has been read, all of its entry streams can
    // read from the same open file without moving each other's cursors.
    usize ReadAt(idx offset, void* buffer, usize size) {
#ifdef __linux__
        usize total = 0;
        while (total < size) {
            const auto count = ::pread(fileno(m_file), static_cast<char*>(buffer) + total,
                                       size - total, offset + static_cast<idx>(total));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) break;
            total += static_cast<usize>(count);
        }
        return total;
#else
        std::lock_guard lock(m_read_mutex);
        return SeekSet(offset) ? std::fread(buffer, 1, size, m_file) : 0;
#endif
    }
    virtual char* Gets(char* buffer, usize sizeStr) override {
        assert(sizeStr < std::numeric_limits<int>::max());
        return std::fgets(buffer, (int)sizeStr, m_file);
    }
    virtual idx   Tell() const override { return std::ftell(m_file); }
    std::string CacheIdentity() const override {
#ifdef __linux__
        // Query the open descriptor so that an atomic update between open
        // and stat cannot attribute old bytes to the replacement file.
        struct stat st {};
        if (fstat(fileno(m_file), &st) != 0 || !S_ISREG(st.st_mode)) return {};
        return m_path + '\n' + std::to_string(st.st_dev) + ':' + std::to_string(st.st_ino) +
               ':' + std::to_string(st.st_mtim.tv_sec) + ':' + std::to_string(st.st_mtim.tv_nsec) +
               ':' + std::to_string(st.st_ctim.tv_sec) + ':' + std::to_string(st.st_ctim.tv_nsec);
#else
        std::error_code error;
        const auto stamp = std::filesystem::last_write_time(m_path, error);
        if (error) return {};
        return m_path + '\n' + std::to_string(stamp.time_since_epoch().count());
#endif
    }
    virtual bool  SeekSet(idx offset) override { return std::fseek(m_file, offset, SEEK_SET) == 0; }
    virtual bool  SeekCur(idx offset) override { return std::fseek(m_file, offset, SEEK_CUR) == 0; }
    virtual bool  SeekEnd(idx offset) override { return std::fseek(m_file, offset, SEEK_END) == 0; }
    virtual isize Size() const override {
        idx cur = std::ftell(m_file);
        std::fseek(m_file, 0, SEEK_END);
        idx size = std::ftell(m_file);
        std::fseek(m_file, cur, SEEK_SET); // seek back
        return size;
    }

private:
    std::string m_path;
    std::FILE*  m_file;
#ifndef __linux__
    std::mutex m_read_mutex;
#endif
};

template<typename TBinaryStream>
inline std::shared_ptr<CBinaryStream<TBinaryStream>> t_CreateCBinaryStream(
    std::string_view path, const char* mode) {
    struct Shared : public CBinaryStream<TBinaryStream> {
        Shared(std::string_view path, std::FILE* file): CBinaryStream<TBinaryStream>(path, file) {};
    };
    if (std::filesystem::is_directory(path)) {
        LOG_ERROR("can't open: \'%s\', which is a directory", path.data());
        return nullptr;
    }
    auto* file = std::fopen(std::string(path).c_str(), mode);
    if (file == NULL) {
        LOG_ERROR("can't open: %s", path.data());
        return nullptr;
    }
    auto cb = std::make_shared<Shared>(path, file);
    return cb;
}

inline std::shared_ptr<CBinaryStream<IBinaryStream>> CreateCBinaryStream(std::string_view path) {
    return t_CreateCBinaryStream<IBinaryStream>(path, "rb");
}
inline std::shared_ptr<IBinaryStreamW> CreateCBinaryStreamW(std::string_view path) {
    return t_CreateCBinaryStream<IBinaryStreamW>(path, "wb+");
}

// Scene workers can populate the same cache key concurrently. Each writer
// owns a sibling file and only publishes on a clean close. Readers holding
// the previous descriptor continue to see the whole previous record.
inline std::shared_ptr<IBinaryStreamW> CreateAtomicBinaryStreamW(std::string_view path) {
#ifdef __linux__
    struct PendingFile final : CBinaryStream<IBinaryStreamW> {
        PendingFile(std::string_view path, std::string temporary, std::FILE* file)
            : CBinaryStream<IBinaryStreamW>(path, file), destination(path),
              pending(std::move(temporary)) {}

        ~PendingFile() override {
            if (!Close() || std::uncaught_exceptions() > depth ||
                std::rename(pending.c_str(), destination.c_str()) != 0)
                std::remove(pending.c_str());
        }
        std::string destination;
        std::string pending;
        int depth { std::uncaught_exceptions() };
    };

    std::string pending(path);
    pending += ".tmp.XXXXXX";
    const int fd = ::mkostemp(pending.data(), O_CLOEXEC);
    if (fd < 0) return {};
    std::FILE* file = ::fdopen(fd, "wb+");
    if (!file) {
        ::close(fd);
        std::remove(pending.c_str());
        return {};
    }
    return std::make_shared<PendingFile>(path, std::move(pending), file);
#else
    return CreateCBinaryStreamW(path);
#endif
}

} // namespace fs
} // namespace wallpaper
