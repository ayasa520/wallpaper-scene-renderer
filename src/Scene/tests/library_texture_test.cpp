#include "WPTexImageParser.hpp"
#include "WPSyntheticImageParser.hpp"
#include "Fs/MemBinaryStream.h"
#include "Fs/PhysicalFs.h"
#include "Scene/Scene.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <iostream>

using namespace wallpaper;

namespace
{
void check(bool ok, const char* message) {
    if (ok) return;
    std::cerr << message << '\n';
    std::abort();
}

struct TestTextures : fs::Fs {
    mutable int probes {};
    int         opens {};
    bool        damaged { true };
    std::vector<uint8_t> movie;
    std::vector<uint8_t> png;
    std::vector<uint8_t> tail;

    bool Contains(std::string_view path) const override {
        ++probes;
        return path == "/materials/util/black.tex" || path == "/materials/movie.tex" || path == "/materials/util/white.tex" ||
               path == "/materials/util/other.tex" ||
               path == "/materials/short.tex" || path == "/materials/container.tex";
    }
    std::shared_ptr<fs::IBinaryStream> Open(std::string_view path) override {
        ++opens;
        // A distinct 1x1 uncompressed texture with nearest filtering and clamped UVs.
        std::vector<uint8_t> bytes;
        auto tag = [&](const char (&text)[9]) { bytes.insert(bytes.end(), text, text + 9); };
        auto u32 = [&](uint32_t value) {
            for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>(value >> (8 * i)));
        };
        tag("TEXV0005");
        tag("TEXI0001");
        for (auto value : { 0u, 3u, 1u, 1u, 1u, 1u, 0u }) u32(value);
        if (path == "/materials/movie.tex") {
            tag("TEXB0003");
            u32(1);
            u32(static_cast<uint32_t>(ImageType::UNKNOWN));
            for (auto value : { 1u, 1u, 1u, 0u, 0u }) u32(value);
            u32(static_cast<uint32_t>(movie.size()));
            bytes.insert(bytes.end(), movie.begin(), movie.end());
        } else if (path == "/materials/container.tex" && !png.empty()) {
            tag("TEXB0003");
            u32(1);
            u32(static_cast<uint32_t>(ImageType::PNG));
            u32(tail.empty() ? 1 : 2);
            u32(tail.empty() ? 2 : 8192);
            u32(tail.empty() ? 1 : 4096);
            u32(0);
            u32(0);
            u32(static_cast<uint32_t>(png.size()));
            bytes.insert(bytes.end(), png.begin(), png.end());
            if (!tail.empty()) {
                for (auto value : { 4096u, 2048u, 0u, 0u }) u32(value);
                u32(static_cast<uint32_t>(tail.size()));
                bytes.insert(bytes.end(), tail.begin(), tail.end());
            }
            return std::make_shared<fs::MemBinaryStream>(std::move(bytes));
        } else if (path == "/materials/container.tex" && damaged) {
            tag("TEXB0003");
            u32(1);
            u32(static_cast<uint32_t>(ImageType::PNG));
            for (auto value : { 1u, 1u, 1u, 0u, 4u, 4u }) u32(value);
        } else {
            tag("TEXB0001");
            for (auto value : { 1u, 1u, 1u, 1u }) u32(value);
            u32(path == "/materials/short.tex" ? 16 : 4);
        }
        bytes.insert(bytes.end(), { 17, 34, 51, 255 });
        return std::make_shared<fs::MemBinaryStream>(std::move(bytes));
    }
    std::shared_ptr<fs::IBinaryStreamW> OpenW(std::string_view) override { return {}; }
};

void check_video_containers() {
    fs::VFS vfs;
    auto files = std::make_unique<TestTextures>();
    auto& movie = files->movie;
    check(vfs.Mount("/assets", std::move(files)), "cannot mount movie inputs");
    WPTexImageParser parser(&vfs);
    for (bool webm : { false, true }) {
        if (webm) {
            movie = { 0x1a, 0x45, 0xdf, 0xa3, 0x87, 0x42, 0x82, 0x84, 'w', 'e', 'b', 'm' };
        } else {
            movie = { 0, 0, 0, 12, 'f', 't', 'y', 'p', 'i', 's', 'o', 'm' };
        }
        movie.resize(256, 99);
        const auto header = parser.ParseHeader("movie");
        const auto image = parser.Parse("movie");
        const auto payload = parser.OpenVideo("movie");
        check(header.isVideoTexture && !header.sample.anisotropic && image &&
                  image->header.isVideoTexture && payload.read && payload.matroska == webm &&
                  payload.size == movie.size(), "embedded video detection disagreed across readers");
        std::array<uint8_t, 4> bytes {};
        check(payload.read(movie.size() - bytes.size(), bytes) && bytes[0] == 99 &&
                  payload.read(0, bytes) && bytes[0] == movie.front() &&
                  !payload.read(movie.size() - 1, bytes) && !payload.read(UINT64_MAX, bytes),
              "embedded stream did not keep seeks within the mip payload");
    }
    movie[8] = 'z';
    check(!parser.ParseHeader("movie").isVideoTexture && !parser.OpenVideo("movie").read,
          "unrecognized EBML type claimed as video");
}

void check_prefetch() {
    fs::VFS vfs;
    auto files = std::make_unique<TestTextures>();
    auto& source = *files;
    check(vfs.Mount("/assets", std::move(files)), "cannot mount texture inputs");
    Scene scene;
    scene.imageParser = std::make_unique<WPTexImageParser>(&vfs);
    vfs.TrackRequiredReads("/assets");
    scene.PrefetchImage("missing");
    scene.DiscardPrefetch("missing");
    check(vfs.FirstReadError().empty(), "an unused sampler failed the load");

    // A 2x1 RGBA texture with linear gamma and color under transparent alpha.
    // Data textures must keep both colors exactly as stored.
    source.png = {
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
        0, 0, 0, 2, 0, 0, 0, 1, 8, 6, 0, 0, 0, 244, 34, 127,
        138, 0, 0, 0, 4, 103, 65, 77, 65, 0, 1, 134, 160, 49, 232, 150,
        95, 0, 0, 0, 17, 73, 68, 65, 84, 120, 156, 99, 16, 84, 50, 102,
        72, 174, 56, 211, 4, 0, 7, 191, 2, 144, 53, 44, 152, 19, 0, 0,
        0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    };
    const int before = source.opens;
    scene.PrefetchImage("container");
    scene.PrefetchImage("container");
    const auto image = scene.ParseImageBlockingCached("container");
    scene.DiscardPrefetch("container");
    const uint8_t expected[] { 17, 34, 51, 0, 99, 120, 204, 130 };
    check(image && image->slots[0].width == 2 && image->slots[0].height == 1 &&
              image->slots[0].mipmaps[0].size == sizeof(expected) &&
              !std::memcmp(image->slots[0].mipmaps[0].data.get(), expected, sizeof(expected)) &&
              scene.GetParsedImageIfReady("container") == image && source.opens == before + 1,
          "a prefetched texture changed pixels or was decoded twice");
    scene.DropParsedImageCache("container");

    // A complete pixel stream without the terminal chunk is still a
    // truncated container. Prefetch must leave failure reporting to the
    // required read and must not publish the decoded rows.
    const auto complete = source.png;
    source.png.resize(source.png.size() - 12);
    scene.PrefetchImage("container");
    check(!scene.ParseImageBlockingCached("container") &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/container.tex",
          "prefetch accepted a truncated PNG");
    scene.DropParsedImageCache("container");
    source.png = complete;
    vfs.TrackRequiredReads("/assets");

    // Large declared dimensions exercise the on-demand path without a
    // large fixture. The two embedded images still own their actual sizes.
    source.tail = source.png;
    const auto chain = scene.imageParser->Parse("container");
    check(chain && chain->slots[0].width == 2 && chain->slots[0].height == 1 &&
              chain->slots[0].mipmaps.size() == 2, "missing decoded mip chain");
    for (const auto& level : chain->slots[0].mipmaps) {
        check(level.width == 2 && level.height == 1 && level.size == sizeof(expected) &&
                  !std::memcmp(level.data.get(), expected, sizeof(expected)),
              "base and lower levels disagree on packed pixels");
    }
    source.tail = { 0 };
    check(!scene.imageParser->Parse("container") &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/container.tex",
          "an invalid lower level was published");
    vfs.TrackRequiredReads("/assets");
    std::swap(source.png, source.tail);
    check(!scene.imageParser->Parse("container") &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/container.tex",
          "a failed base decode was published");
    source.tail.clear();
    vfs.TrackRequiredReads("/assets");

    scene.PrefetchImage("util/white");
    check(scene.ParseImageBlockingCached("util/white") && vfs.FirstReadError().empty(),
          "a declined prefetch blocked the required read");
    source.png.clear();
    scene.PrefetchImage("container");
    check(!scene.ParseImageBlockingCached("container") &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/container.tex",
          "a speculative miss hid an invalid required texture");
}

void check_live_selection() {
    fs::VFS vfs;
    auto files = std::make_unique<TestTextures>();
    auto& source = *files;
    check(vfs.Mount("/assets", std::move(files)), "cannot mount live inputs");
    Scene scene;
    scene.imageParser = std::make_unique<WPTexImageParser>(&vfs);
    auto resolve = [](Scene&, std::string key) { return key; };
    const auto a = scene.RegisterUserTextureBinding("file", "util/other", "util/black", resolve);
    const auto b = scene.RegisterUserTextureBinding("file", "container", "util/black", resolve);
    scene.userProperties["file"].value = std::string("util/black");
    auto select = [&](const char* key) {
        UserPropertyMap request;
        request["file"].value = std::string(key);
        const auto result = scene.RefreshUserTextureBindings(request);
        scene.userProperties = std::move(request);
        return result.accepted;
    };
    vfs.TrackRequiredReads("/assets");
    check(!select("missing") && !select("") && *a == "util/black" && *b == *a && scene.textures.empty(),
          "reset with one damaged input changed another slot");
    check(!scene.renderGraphTopologyDirty && !scene.GetParsedImageIfReady("util/other"),
          "failed reset changed the graph or retained an unused decoded image");
    const int before = source.opens;
    check(!select("container") && source.opens == before + 2 &&
              *LookupUserPropertyString(&scene.userProperties, "file") == "util/black",
          "damaged selection was published or decoded more than once");
    check(vfs.FinishTrackingReads().empty(), "rejected live selection invalidated the first frame");
    source.damaged = false;
    check(select("container") && *a == "container" && *b == *a &&
              scene.renderGraphTopologyDirty && scene.textures.at("container").width == 1,
          "repaired selection was not accepted");
    check(scene.ParseImageBlockingCached("container") && source.opens == before + 4,
          "prepared image was decoded twice");
    check(select("util/black"), "cannot switch to alternate input");
    scene.DropParsedImageCache("container");
    scene.ClearRenderGraphDirty();
    source.damaged = true;
    check(!select("container") && *a == "util/black" && *b == *a &&
              !scene.renderGraphTopologyDirty, "retired texture reused stale metadata");
    source.damaged = false;
    check(select("") && !*a && !*b, "valid reset failed to restore authored slots");

    // A shader default can name the requested file while the authored slot is empty.
    // The transition still changes the set of active samplers in the material.
    for (bool enabled : { false, true }) {
        Scene optional;
        optional.imageParser = std::make_unique<WPTexImageParser>(&vfs);
        std::optional<std::string> initial;
        if (enabled) initial = "util/black";
        auto slot = optional.RegisterUserTextureBinding("file", "util/black", initial, resolve, false);
        optional.userProperties["file"].value = initial.value_or("");
        UserPropertyMap request;
        request["file"].value = std::string(enabled ? "" : "util/black");
        const auto update = optional.RefreshUserTextureBindings(request);
        check(update.accepted && update.rebuildMaterials && *slot == initial &&
                  !optional.renderGraphTopologyDirty,
              "optional sampler changed underneath the published shader variant");
    }
}
} // namespace

int main() {
    check_video_containers();
    check_prefetch();
    check_live_selection();
    fs::VFS vfs;
    WPTexImageParser parser(&vfs);
    check(!parser.Parse("util/white", ImageRead::Probe) &&
              !parser.ParseHeader("gradient/gradient_toon", ImageRead::Probe).count,
          "a missing texture unexpectedly resolved without any files");
    auto shared = std::make_unique<TestTextures>();
    auto& stock = *shared;
    check(vfs.Mount("/assets", std::move(shared), "assets"), "cannot mount library");
    check(parser.ParseHeader("util/other").width == 1 && stock.opens == 1,
          "unrelated shared texture was hidden");
    auto  project = std::make_unique<TestTextures>();
    auto& custom  = *project;
    check(vfs.Mount("/assets", std::move(project)), "cannot mount project");
    const auto h = parser.ParseHeader("util/white");
    check(h.width == 1 && h.sample.wrapS == TextureWrap::CLAMP_TO_EDGE &&
              h.sample.minFilter == TextureFilter::NEAREST, "project header was hidden");
    auto image = parser.Parse("util/white");
    check(image && image->header.width == 1 && image->slots.at(0).mipmaps.at(0).data.get()[0] == 17,
          "project pixels were hidden");
    check(!parser.OpenVideo("util/white").read && custom.opens == 3 && stock.opens == 1,
          "project video probe used the wrong source");

    WPSyntheticImageParser batch(std::make_unique<WPTexImageParser>(&vfs));
    batch.CacheHeadersDuringLoad(true);
    vfs.TrackRequiredReads("/assets");
    check(!batch.ParseHeader("missing", ImageRead::Probe).count && vfs.FirstReadError().empty(),
          "optional material input rejected");
    check(!batch.ParseHeader("missing").count &&
              vfs.FinishTrackingReads() == "missing file: /assets/materials/missing.tex",
          "probe hid a subsequent required read");
    for (int i = 0; i < 3; ++i)
        check(batch.ParseHeader("util/white").width == 1, "wrong batched header");
    check(custom.opens == 4, "repeated texture header reads during scene load");
    auto interim = std::make_shared<Image>();
    interim->header.width = 128;
    batch.RegisterImage("util/white", interim);
    check(batch.ParseHeader("util/white").width == 128, "cached header hid a generated texture");
    batch.UnregisterImage("util/white");
    batch.CacheHeadersDuringLoad(false);
    check(batch.ParseHeader("util/white").width == 1 && custom.opens == 5,
          "load-time header survived into live playback");
    vfs.TrackRequiredReads("/assets");
    check(!batch.ParseHeader("short", ImageRead::Probe).count && vfs.FirstReadError().empty(),
          "a truncated optional texture failed the scene before slot selection");
    check(!batch.ParseHeader("short").count &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/short.tex",
          "short texture payload was accepted");
    vfs.TrackRequiredReads("/assets");
    check(batch.ParseHeader("container").count == 1 && vfs.FirstReadError().empty(),
          "header lookup attempted image decoding");
    check(!batch.Parse("container", ImageRead::Probe) && vfs.FirstReadError().empty(),
          "invalid candidate payload failed the scene before selection");
    check(!batch.Parse("container") &&
              vfs.FinishTrackingReads() == "invalid file: /assets/materials/container.tex",
          "image decode error was hidden by the successful header lookup");
}
