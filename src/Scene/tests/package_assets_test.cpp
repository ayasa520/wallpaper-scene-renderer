#include "WPPkgFs.hpp"
#include "Audio/SoundManager.h"
#include "Fs/CBinaryStream.h"
#include "Fs/MemBinaryStream.h"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <utility>
#include <vector>

using namespace wallpaper;
namespace path = std::filesystem;

namespace
{
void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

void write_package(const path::path& path, bool swap) {
    auto file = fs::CreateCBinaryStreamW(path.string());
    check(file != nullptr, "cannot create test package");
    auto write = [&](std::string_view value) {
        file->WriteInt32(static_cast<i32>(value.size()));
        file->Write(value.data(), value.size());
    };
    write("PKGV0022");
    file->WriteInt32(2);
    for (int i = 0; i < 2; ++i) {
        write(i == 0 ? "Materials/Left.tex" : "Materials/Right.tex");
        file->WriteInt32((swap ? 1 - i : i) * 4097);
        file->WriteInt32(4097);
    }
    for (auto value : std::string_view(swap ? "CD" : "AB")) {
        std::string bytes(4097, value);
        file->Write(bytes.data(), bytes.size());
    }
}

void check_stream(std::shared_ptr<fs::IBinaryStream> stream, char expected) {
    check(stream && stream->Size() == 4097, "missing package entry");
    for (int i = 0; i < 64; ++i) {
        check(stream->SeekSet(0) && stream->ReadAllStr() == std::string(4097, expected),
              "package entry returned another stream's bytes");
        std::array<char, 5> tail {};
        check(stream->SeekEnd(-3) && stream->Read(tail.data(), tail.size()) == 3 &&
                  std::string_view(tail.data(), 3) == std::string(3, expected) &&
                  stream->Tell() == stream->Size() && stream->Read(tail.data(), 1) == 0,
              "package entry read past its end");
    }
}

void check_short_mp3(bool tagged) {
    // Four silent MPEG-1 Layer III frames at 128 kbps and 48 kHz. The decoder
    // sees the end of this clip before it can complete its normal sync probe.
    std::vector<uint8_t> bytes;
    for (int i = 0; i < 4; ++i) {
        bytes.insert(bytes.end(), { 0xff, 0xfb, 0x94, 0x00 });
        bytes.resize(bytes.size() + 380);
    }
    if (tagged) {
        bytes.insert(bytes.end(), { 'T', 'A', 'G' });
        bytes.resize(bytes.size() + 125);
    }
    auto stream = std::make_shared<fs::MemBinaryStream>(std::move(bytes));
    auto sound  = audio::CreateSoundStream(stream, { 2, 48000 });
    check(sound != nullptr, "cannot decode short MP3");
    std::array<float, 1024> samples {};
    for (int play = 0; play < 2; ++play) {
        for (int i = 0; i < 9; ++i)
            check(sound->NextPcmData(samples.data(), 512) == 512, "short MP3 lost samples");
        check(sound->NextPcmData(samples.data(), 512) == 0, "short MP3 overran its end");
        sound->Reset();
    }
}

void check_cache_publication(const path::path& target) {
    auto key = target.string();
    auto initial = fs::CreateAtomicBinaryStreamW(key);
    check(initial != nullptr, "cannot stage cache entry");
    initial->Write("first", 5);
    initial.reset();
    auto reader = fs::CreateCBinaryStream(key);
    auto left = fs::CreateAtomicBinaryStreamW(key);
    auto right = fs::CreateAtomicBinaryStreamW(key);
    check(reader && left && right, "cannot open concurrent cache entries");
    left->Write("sec", 3);
    right->Write("third", 5);
    check(fs::CreateCBinaryStream(key)->ReadAllStr() == "first", "unpublished entry leaked");
    left->Write("ond", 3);
    left.reset();
    check(fs::CreateCBinaryStream(key)->ReadAllStr() == "second", "entry published partially");
    right.reset();
    check(fs::CreateCBinaryStream(key)->ReadAllStr() == "third", "concurrent entry lost");
    check(reader->ReadAllStr() == "first", "open reader observed replacement cache data");
}
} // namespace

int main() {
    check_short_mp3(false);
    check_short_mp3(true);
    // Keep all generated data in the native test's build directory.
    const auto root = path::absolute("package-assets");
    path::create_directories(root);
#ifdef __linux__
    check_cache_publication(root / "publication.bin");
#endif
    check(setenv("XDG_CACHE_HOME", root.c_str(), 1) == 0, "cannot isolate the package cache");
    auto source = root / "scene.pkg";
    auto replacement = root / "replacement.pkg";
    write_package(source, false);
    auto first = fs::WPPkgFs::CreatePkgFs(source.string());
    constexpr auto left = "/materials/left.tex";
    constexpr auto right = "/Materials/RIGHT.tex";
    check(first && first->Contains(left) && first->Contains(right), "package lookup failed");
    auto retained = first->Open(right);
    write_package(replacement, true);
    path::last_write_time(replacement, path::last_write_time(source));
    path::rename(replacement, source);
    auto second = fs::WPPkgFs::CreatePkgFs(source.string());
    auto latest = second ? second->Open(left) : nullptr;
    check(latest && latest->ReadAllStr() == std::string(4097, 'D'),
          "a same-size replacement inherited stale offsets");
    auto delayed = first->Open(left);
    first.reset();
    check_stream(delayed, 'A');
    check_stream(retained, 'B');
    auto cached = fs::WPPkgFs::CreatePkgFs(source.string());
    check(cached != nullptr, "cannot reopen indexed package");
    auto task = std::async(std::launch::async, check_stream, cached->Open(left), 'D');
    check_stream(cached->Open(right), 'C');
    task.get();

    auto cache_dir = root / "hanabi-scene/pkg-index01";
    const auto index = path::directory_iterator(cache_dir)->path();
    const auto complete = path::file_size(index);
    path::resize_file(index, complete - 1);
    auto repaired = fs::WPPkgFs::CreatePkgFs(source.string());
    check(repaired && path::file_size(index) == complete, "incomplete package index was reused");
    check_stream(repaired->Open(right), 'C');
    path::resize_file(source, 32);
    check(!fs::WPPkgFs::CreatePkgFs(source.string()), "truncated package directory accepted");
}
