#include "WPTexImageParser.hpp"

#include "Type.hpp"
#include "WPCommon.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <lz4.h>
#include <png.h>
#ifdef __linux__
#include <sys/mman.h>
#endif

#include "SpriteAnimation.hpp"
#include "Utils/Algorism.h"
#include "Utils/Platform.hpp"
#include "Utils/Sha.hpp"
#include "Fs/VFS.h"
#include "Utils/BitFlags.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <span>
using namespace wallpaper;

enum class WPTexFlagEnum : uint32_t
{
    // true for no bilinear
    noInterpolation = 0,
    // true for no repeat
    clampUVs = 1,
    sprite   = 2,
    volume   = 6,

    compo1 = 20,
    compo2 = 21,
    compo3 = 22,
    compo4 = 23
};
using WPTexFlags = BitFlags<WPTexFlagEnum>;

namespace
{
constexpr std::string_view TEX_HEADER_DIR { "tex-headers01" };
// Bump when cached sprite-frame UVs or other header fields would be interpreted
// differently. A version mismatch is a miss; do not rewrite stale records in place.
constexpr int kTextureHeaderCacheVersion = 11;

ImageDataPtr AllocatePayload(size_t bytes) {
#ifdef __linux__
    // Large, short-lived mip buffers can otherwise remain in separate
    // allocator arenas long after the upload and the decoding threads exit.
    if (bytes >= 512 * 1024) {
        void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr != MAP_FAILED) {
            return ImageDataPtr(static_cast<uint8_t*>(ptr),
                                [bytes](uint8_t* p) { munmap(p, bytes); });
        }
    }
#endif
    return ImageDataPtr(new uint8_t[bytes], std::default_delete<uint8_t[]> {});
}

// A prefetch owns at most one encoded payload alongside its completed mip
// chain. Decode rows straight into the final pixels so a large PNG never
// needs an additional full-size unfiltered image. Use raw channel values
// throughout, including textures whose channels are masks or shader data.
bool DecodePrefetchedPng(std::span<const uint8_t> bytes, size_t available,
                         int& width, int& height, ImageDataPtr& data) {
    if (bytes.size() < 8 || png_sig_cmp(bytes.data(), 0, 8)) return false;
    struct Reader {
        png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        png_infop info = png ? png_create_info_struct(png) : nullptr;
        ~Reader() { png_destroy_read_struct(&png, &info, nullptr); }
    } reader;
    auto* png = reader.png;
    auto* info = reader.info;
    if (!info) return false;
    if (setjmp(png_jmpbuf(png))) {
        data.reset();
        return false;
    }
    png_set_read_fn(png, &bytes, [](png_structp stream, png_bytep dst, size_t count) {
        auto& input = *static_cast<std::span<const uint8_t>*>(png_get_io_ptr(stream));
        if (count > input.size()) png_error(stream, "truncated PNG");
        std::memcpy(dst, input.data(), count);
        input = input.subspan(count);
    });
    png_read_info(png, info);
    const auto w = png_get_image_width(png, info);
    const auto h = png_get_image_height(png, info);
    const auto color = png_get_color_type(png, info);
    if (!w || !h || uint64_t(w) * h > available / 4 ||
        png_get_bit_depth(png, info) != 8 ||
        png_get_interlace_type(png, info) != PNG_INTERLACE_NONE ||
        (color != PNG_COLOR_TYPE_RGB && color != PNG_COLOR_TYPE_RGBA))
        return false;
    if (color == PNG_COLOR_TYPE_RGB) {
        if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
        else png_set_add_alpha(png, 255, PNG_FILLER_AFTER);
    }
    png_read_update_info(png, info);
    const auto stride = png_get_rowbytes(png, info);
    if (stride != size_t(w) * 4) return false;
    data = AllocatePayload(stride * h);
    for (size_t y = 0; y < h; ++y) png_read_row(png, data.get() + y * stride, nullptr);
    png_read_end(png, nullptr);
    width = static_cast<int>(w);
    height = static_cast<int>(h);
    return true;
}

bool DecodeImageContainerBytes(const uint8_t* src, int size, int& width, int& height,
                               ImageDataPtr& data) {
    int   channels = 0;
    auto* decoded = stbi_load_from_memory(src, size, &width, &height, &channels, 4);
    if (decoded == nullptr || width <= 0 || height <= 0) return false;

    data = ImageDataPtr(reinterpret_cast<uint8_t*>(decoded), [](uint8_t* ptr) {
        stbi_image_free(reinterpret_cast<unsigned char*>(ptr));
    });
    return true;
}

bool IsVideoImageContainer(const ImageHeader& header) {
    return header.isVideoTexture;
}

bool DetectVideoPayload(ImageHeader& header, const uint8_t* data, size_t size) {
    if (!data || size < 12 || header.type != ImageType::UNKNOWN) return false;
    const std::string_view bytes(reinterpret_cast<const char*>(data), size);
    if (bytes.substr(4, 4) == "ftyp") {
        header.extraHeader["texb_is_video_mp4"].val = 1;
    } else if (bytes.starts_with("\x1a\x45\xdf\xa3") &&
               (bytes.find("\x42\x82\x84webm") != std::string_view::npos ||
                bytes.find("\x42\x82\x88matroska") != std::string_view::npos)) {
        // Check the EBML document type as well as the magic. Raw texels
        // and embedded movies share the same untyped TEX storage.
        header.extraHeader["texb_is_video_matroska"].val = 1;
    } else {
        return false;
    }
    header.isVideoTexture = true;
    header.sample.anisotropic = false;
    return true;
}

bool HasEmbeddedImagePayload(const ImageHeader& header) {
    return header.extraHeader.at("texb").val >= 3 && header.type != ImageType::UNKNOWN &&
           ! IsVideoImageContainer(header);
}

TextureFormat ToTexFormate(int type) {
    /*
        type
        RGBA8888 = 0,
        DXT5 = 4,
        DXT3 = 6,
        DXT1 = 7,
        RG88 = 8,
        R8 = 9,
    */
    switch (type) {
    case 0: return TextureFormat::RGBA8;
    case 4: return TextureFormat::BC3;
    case 6: return TextureFormat::BC2;
    case 7: return TextureFormat::BC1;
    case 8: return TextureFormat::RG8;
    case 9: return TextureFormat::R8;
    default:
        LOG_ERROR("ERROR::ToTexFormate Unkown image type: %d", type);
        return TextureFormat::RGBA8;
    }
}
void SetTextureFlags(ImageHeader& header, WPTexFlags flags) {
    header.isSprite     = flags[WPTexFlagEnum::sprite];
    header.sample.wrapS = header.sample.wrapT =
        flags[WPTexFlagEnum::clampUVs] ? TextureWrap::CLAMP_TO_EDGE : TextureWrap::REPEAT;
    header.sample.minFilter = header.sample.magFilter =
        flags[WPTexFlagEnum::noInterpolation] ? TextureFilter::NEAREST : TextureFilter::LINEAR;
    header.sample.anisotropic       = !flags[WPTexFlagEnum::noInterpolation];
    header.extraHeader["compo1"].val = flags[WPTexFlagEnum::compo1];
    header.extraHeader["compo2"].val = flags[WPTexFlagEnum::compo2];
    header.extraHeader["compo3"].val = flags[WPTexFlagEnum::compo3];
    header.extraHeader["compo4"].val = flags[WPTexFlagEnum::compo4];
}

bool LoadHeader(fs::IBinaryStream& file, ImageHeader& header, isize end) {
    header.extraHeader["texv"].val = ReadTexVesion(file);
    header.extraHeader["texi"].val = ReadTexVesion(file);

    header.format = ToTexFormate(file.ReadInt32());
    const WPTexFlags flags(file.ReadUint32());
    SetTextureFlags(header, flags);

    /*
        picture:
        width, height --> pow of 2 (tex size)
        mapw, maph    --> pic size
        mips
        mipw,miph     --> pow of 2

        sprites:
        width, height --> piece of sprite sheet
        mapw, maph    --> same
        1 mip
        mipw,mimp     --> tex size
    */

    header.width  = file.ReadInt32();
    header.height = file.ReadInt32();
    // in sprite this mean one pic
    header.mapWidth  = file.ReadInt32();
    header.mapHeight = file.ReadInt32();

    if (flags[WPTexFlagEnum::volume]) {
        // Lookup volumes are stored as consecutive Z slices. Only the
        // container image is flattened. Keep the sampler's 3D extent.
        header.depth = file.ReadInt32();
        if (header.depth < 2 || header.depth > 2048 || header.isSprite ||
            header.format != TextureFormat::RGBA8)
            return false;
    }

    file.ReadInt32(); // unknown

    header.extraHeader["texb"].val = ReadTexVesion(file);

    header.count = file.ReadInt32();
    if (header.depth > 1 && header.count != 1) return false;

    if (header.extraHeader["texb"].val >= 3) {
        header.type = static_cast<ImageType>(file.ReadInt32());
    }
    if (header.extraHeader["texb"].val >= 4) {
        header.extraHeader["texb_reserved"].val = file.ReadInt32();
    }
    // Each image needs a level count and at least one width, height and byte
    // count. Check against the entry extent, which may be a slice of a package.
    return header.extraHeader["texv"].val > 0 && header.extraHeader["texi"].val > 0 &&
           header.extraHeader["texb"].val > 0 && header.count > 0 &&
           header.count <= (end - file.Tell()) / 16;
}

bool ReadSliceCount(fs::IBinaryStream& file, const ImageHeader& header, int level,
                    int width, int height, int& depth) {
    depth = 1;
    if (header.depth == 1) return true;
    depth = file.ReadInt32();
    return level >= 0 && level < 31 && width > 0 && height > 0 &&
           width == std::max(1, header.width >> level) &&
           height == std::max(1, header.height >> level) &&
           depth == std::max(1, header.depth >> level) &&
           int64_t(width) * height <= INT32_MAX / 4 / depth;
}

void SetHeaderPow2(ImageHeader& header, i32 mip_0_w, i32 mip_0_h) {
    header.mipmap_pow2   = algorism::IsPowOfTwo((u32)mip_0_w) || algorism::IsPowOfTwo((u32)mip_0_h);
    // Decoded image payloads fill the entire sampler. Only raw mip data
    // and atlas frames distinguish storage dimensions from visible content.
    header.mipmap_larger = (header.isSprite || !HasEmbeddedImagePayload(header)) &&
        int64_t(mip_0_w) * mip_0_h > int64_t(header.mapWidth) * header.mapHeight;
}

template<typename T>
bool ReadPod(fs::IBinaryStream& file, T& value) {
    return file.Read(&value, sizeof(value)) == sizeof(value);
}

template<typename T>
void WritePod(fs::IBinaryStreamW& file, const T& value) {
    file.Write(&value, sizeof(value));
}

void WriteString(fs::IBinaryStreamW& file, std::string_view value) {
    file.WriteUint32(static_cast<u32>(value.size()));
    if (! value.empty()) file.Write(value.data(), value.size());
}

bool ReadString(fs::IBinaryStream& file, std::string& value) {
    const auto size = file.ReadUint32();
    value.resize(size);
    if (size > 0) file.Read(value.data(), size);
    return true;
}

std::string GetTextureHeaderCachePath(std::string_view cache_namespace, std::string_view name,
                                      std::string_view source) {
    std::string key;
    key.reserve(cache_namespace.size() + name.size() + source.size() + 32);
    key.append("tex-header-v11-volume\n");
    key.append(cache_namespace);
    key.push_back('\n');
    key.append(name);
    key.push_back('\0');
    key.append(source);

    const auto sha = utils::genSha1(std::span<const char>(key.data(), key.size()));
    return std::string("/cache/") + std::string(cache_namespace) + "/" + std::string(TEX_HEADER_DIR) +
           "/" + sha + ".wpth";
}

bool LoadExtraHeaderMap(std::unordered_map<std::string, ImageExtra>& extra_header,
                        fs::IBinaryStream&                         file) {
    extra_header.clear();

    const auto count = file.ReadUint32();
    for (u32 i = 0; i < count; i++) {
        std::string key;
        if (! ReadString(file, key)) return false;

        ImageExtra extra;
        if (! ReadPod(file, extra.val)) return false;
        extra_header.emplace(std::move(key), extra);
    }
    return true;
}

void SaveExtraHeaderMap(const std::unordered_map<std::string, ImageExtra>& extra_header,
                        fs::IBinaryStreamW&                              file) {
    file.WriteUint32(static_cast<u32>(extra_header.size()));
    for (const auto& [key, extra] : extra_header) {
        WriteString(file, key);
        WritePod(file, extra.val);
    }
}

bool LoadSpriteAnimation(SpriteAnimation& animation, fs::IBinaryStream& file) {
    animation = {};

    const auto count = file.ReadUint32();
    for (u32 i = 0; i < count; i++) {
        SpriteFrame frame;
        if (! ReadPod(file, frame.imageId)) return false;
        if (! ReadPod(file, frame.frametime)) return false;
        if (! ReadPod(file, frame.x)) return false;
        if (! ReadPod(file, frame.y)) return false;
        if (! ReadPod(file, frame.width)) return false;
        if (! ReadPod(file, frame.height)) return false;
        if (! ReadPod(file, frame.rate)) return false;
        if (! ReadPod(file, frame.xAxis[0])) return false;
        if (! ReadPod(file, frame.xAxis[1])) return false;
        if (! ReadPod(file, frame.yAxis[0])) return false;
        if (! ReadPod(file, frame.yAxis[1])) return false;
        animation.AppendFrame(frame);
    }
    return true;
}

void SaveSpriteAnimation(const SpriteAnimation& animation, fs::IBinaryStreamW& file) {
    file.WriteUint32(static_cast<u32>(animation.Frames().size()));
    for (const auto& frame : animation.Frames()) {
        WritePod(file, frame.imageId);
        WritePod(file, frame.frametime);
        WritePod(file, frame.x);
        WritePod(file, frame.y);
        WritePod(file, frame.width);
        WritePod(file, frame.height);
        WritePod(file, frame.rate);
        WritePod(file, frame.xAxis[0]);
        WritePod(file, frame.xAxis[1]);
        WritePod(file, frame.yAxis[0]);
        WritePod(file, frame.yAxis[1]);
    }
}

bool LoadCachedImageHeader(ImageHeader& header, uint64_t& file_size, fs::IBinaryStream& file) {
    if (ReadVersion("WTHD", file) != kTextureHeaderCacheVersion) return false;
    if (! ReadPod(file, file_size)) return false;

    if (! ReadPod(file, header.width)) return false;
    if (! ReadPod(file, header.height)) return false;
    if (!ReadPod(file, header.depth) || header.depth < 1 || header.depth > 2048) return false;
    if (! ReadPod(file, header.mapWidth)) return false;
    if (! ReadPod(file, header.mapHeight)) return false;
    if (! ReadPod(file, header.mipmap_larger)) return false;
    if (! ReadPod(file, header.mipmap_pow2)) return false;
    if (! ReadPod(file, header.isVideoTexture)) return false;

    int32_t type = 0;
    int32_t format = 0;
    int32_t wrap_s = 0;
    int32_t wrap_t = 0;
    int32_t mag_filter = 0;
    int32_t min_filter = 0;

    if (! ReadPod(file, type)) return false;
    if (! ReadPod(file, format)) return false;
    if (! ReadPod(file, header.count)) return false;
    if (! ReadPod(file, header.mipmapCount)) return false;
    if (! ReadPod(file, header.isSprite)) return false;
    if (! ReadPod(file, wrap_s)) return false;
    if (! ReadPod(file, wrap_t)) return false;
    if (! ReadPod(file, mag_filter)) return false;
    if (! ReadPod(file, min_filter)) return false;
    if (! ReadPod(file, header.sample.anisotropic)) return false;

    header.type             = static_cast<ImageType>(type);
    header.format           = static_cast<TextureFormat>(format);
    header.sample.wrapS     = static_cast<TextureWrap>(wrap_s);
    header.sample.wrapT     = static_cast<TextureWrap>(wrap_t);
    header.sample.magFilter = static_cast<TextureFilter>(mag_filter);
    header.sample.minFilter = static_cast<TextureFilter>(min_filter);

    if (! LoadExtraHeaderMap(header.extraHeader, file)) return false;
    if (! LoadSpriteAnimation(header.spriteAnim, file)) return false;
    return true;
}

void SaveCachedImageHeader(const ImageHeader& header, uint64_t file_size, fs::IBinaryStreamW& file) {
    WriteVersion("WTHD", file, kTextureHeaderCacheVersion);
    WritePod(file, file_size);

    WritePod(file, header.width);
    WritePod(file, header.height);
    WritePod(file, header.depth);
    WritePod(file, header.mapWidth);
    WritePod(file, header.mapHeight);
    WritePod(file, header.mipmap_larger);
    WritePod(file, header.mipmap_pow2);
    WritePod(file, header.isVideoTexture);

    const auto type       = static_cast<int32_t>(header.type);
    const auto format     = static_cast<int32_t>(header.format);
    const auto wrap_s     = static_cast<int32_t>(header.sample.wrapS);
    const auto wrap_t     = static_cast<int32_t>(header.sample.wrapT);
    const auto mag_filter = static_cast<int32_t>(header.sample.magFilter);
    const auto min_filter = static_cast<int32_t>(header.sample.minFilter);

    WritePod(file, type);
    WritePod(file, format);
    WritePod(file, header.count);
    WritePod(file, header.mipmapCount);
    WritePod(file, header.isSprite);
    WritePod(file, wrap_s);
    WritePod(file, wrap_t);
    WritePod(file, mag_filter);
    WritePod(file, min_filter);
    WritePod(file, header.sample.anisotropic);

    SaveExtraHeaderMap(header.extraHeader, file);
    SaveSpriteAnimation(header.spriteAnim, file);
}

ImageHeader ParseHeaderUncached(const std::shared_ptr<fs::IBinaryStream>& stream,
                                VideoPayload* video = nullptr) {
    auto& file = *stream;
    ImageHeader header;
    const auto end = file.Size();
    if (!LoadHeader(file, header, end)) return {};

    usize image_count = (usize)header.count;

    if (header.isSprite) {
        std::vector<std::vector<float>> imageDatas(image_count);
        for (usize i_image = 0; i_image < image_count; i_image++) {
            int mipmap_count = file.ReadInt32();
            if (mipmap_count <= 0 || mipmap_count > (end - file.Tell()) / 12) return {};
            if (i_image == 0) header.mipmapCount = mipmap_count;
            for (int32_t i_mipmap = 0; i_mipmap < mipmap_count; i_mipmap++) {
                int32_t width  = file.ReadInt32();
                int32_t height = file.ReadInt32();
                if (width <= 0 || height <= 0) return {};
                if (i_mipmap == 0) {
                    imageDatas.at(i_image) = { (float)width, (float)height };
                    if (i_image == 0) {
                        // Sprite TEX headers store the logical atlas extent in mapWidth/mapHeight,
                        // while the first image's mip0 records the physical GPU allocation. Derive
                        // both power-of-two and padding metadata from that same authoritative mip so
                        // runtime g_TextureNResolution updates preserve padded sprite-sheet UVs.
                        SetHeaderPow2(header, width, height);
                    }
                }
                if (header.extraHeader["texb"].val > 1) {
                    int32_t LZ4_compressed    = file.ReadInt32();
                    int32_t decompressed_size = file.ReadInt32();
                    (void)LZ4_compressed;
                    (void)decompressed_size;
                }
                long src_size = file.ReadInt32();
                if (src_size <= 0 || src_size > end - file.Tell() || !file.SeekCur(src_size))
                    return {};
            }
        }

        int32_t texs       = ReadTexVesion(file);
        int32_t framecount = file.ReadInt32();
        if (texs <= 0 || texs > 3) return {};
        if (texs == 3) {
            i32 width  = file.ReadInt32();
            i32 height = file.ReadInt32();
            (void)width;
            (void)height;
        }

        if (framecount <= 0 || framecount > (end - file.Tell()) / 32) return {};
        for (int32_t i = 0; i < framecount; i++) {
            SpriteFrame sf;
            sf.imageId = file.ReadInt32();
            if (sf.imageId < 0 || static_cast<usize>(sf.imageId) >= image_count) return {};
            float spriteWidth  = imageDatas.at((usize)sf.imageId)[0];
            float spriteHeight = imageDatas.at((usize)sf.imageId)[1];

            sf.frametime = file.ReadFloat();
            if (texs == 1) {
                sf.x        = (float)file.ReadInt32() / spriteWidth;
                sf.y        = (float)file.ReadInt32() / spriteHeight;
                sf.xAxis[0] = (float)file.ReadInt32();
                sf.xAxis[1] = (float)file.ReadInt32();
                sf.yAxis[0] = (float)file.ReadInt32();
                sf.yAxis[1] = (float)file.ReadInt32();
            } else {
                sf.x        = file.ReadFloat() / spriteWidth;
                sf.y        = file.ReadFloat() / spriteHeight;
                sf.xAxis[0] = file.ReadFloat();
                sf.xAxis[1] = file.ReadFloat();
                sf.yAxis[0] = file.ReadFloat();
                sf.yAxis[1] = file.ReadFloat();
            }
            // Keep pixel-space axis lengths for autosize and particle cell padding before
            // converting the same vectors into UV. Each axis is a 2D pixel vector: x
            // components / mip0 width, y components / mip0 height.
            sf.width  = (float)std::sqrt(std::pow(sf.xAxis[0], 2) + std::pow(sf.xAxis[1], 2));
            sf.height = (float)std::sqrt(std::pow(sf.yAxis[0], 2) + std::pow(sf.yAxis[1], 2));
            sf.xAxis[0] /= spriteWidth;
            sf.xAxis[1] /= spriteHeight;
            sf.yAxis[0] /= spriteWidth;
            sf.yAxis[1] /= spriteHeight;
            sf.rate = sf.height / sf.width;
            header.spriteAnim.AppendFrame(sf);
        }
    } else {
        i32 mipmap_count = file.ReadInt32();
        if (mipmap_count <= 0 || mipmap_count > (end - file.Tell()) / 12) return {};
        header.mipmapCount = mipmap_count;
        for (i32 i_mipmap = 0; i_mipmap < mipmap_count; i_mipmap++) {
            i32 width  = file.ReadInt32();
            i32 height = file.ReadInt32();
            int depth;
            if (width <= 0 || height <= 0 ||
                !ReadSliceCount(file, header, i_mipmap, width, height, depth))
                return {};
            if (i_mipmap == 0) SetHeaderPow2(header, width, height);

            bool    LZ4_compressed    = false;
            int32_t decompressed_size = 0;
            if (header.extraHeader["texb"].val > 1) {
                LZ4_compressed    = file.ReadInt32() == 1;
                decompressed_size = file.ReadInt32();
            }
            (void)decompressed_size;

            const i32 src_size = file.ReadInt32();
            if (src_size <= 0 || src_size > end - file.Tell()) return {};

            if (i_mipmap != 0 || LZ4_compressed || header.type != ImageType::UNKNOWN) {
                if (!file.SeekCur(src_size)) return {};
                continue;
            }
            constexpr usize probe_size = 128;
            const auto      to_read = static_cast<usize>(std::min<i32>(src_size, probe_size));
            uint8_t         probe[probe_size] {};
            const auto      read = file.Read(probe, to_read);
            if (read != to_read) return {};
            if (DetectVideoPayload(header, probe, read) && video) {
                const auto start = file.Tell() - static_cast<idx>(read);
                video->size = static_cast<uint64_t>(src_size);
                video->width = width;
                video->height = height;
                video->matroska = header.extraHeader.contains("texb_is_video_matroska");
                // The probe and decoder can hold separate readers for one
                // package entry. Keep the cursor and each read together.
                video->read = [stream, start, size = video->size, lock = std::make_shared<std::mutex>()](
                                  uint64_t offset, std::span<uint8_t> bytes) {
                    if (offset > size || bytes.size() > size - offset) return false;
                    if (bytes.empty()) return true;
                    const std::scoped_lock guard(*lock);
                    const auto pos = start + static_cast<idx>(offset);
                    return (stream->Tell() == pos || stream->SeekSet(pos)) &&
                           stream->Read(bytes.data(), bytes.size()) == bytes.size();
                };
                return header;
            }
            if (src_size > static_cast<i32>(read) &&
                !file.SeekCur(src_size - static_cast<i32>(read))) return {};
        }
    }
    return header;
}

} // namespace

VideoPayload WPTexImageParser::OpenVideo(const std::string& name) {
    // Read the offset from the same open file that will supply the stream.
    // Cached texture headers describe the image, not the package layout.
    VideoPayload video;
    const std::string path = "/assets/materials/" + name + ".tex";
    if (auto file = m_vfs->Open(path); file && !ParseHeaderUncached(file, &video).count)
        m_vfs->ReportInvalidFile(path);
    return video;
}

std::shared_ptr<Image> WPTexImageParser::Parse(const std::string& name, ImageRead mode) {
    std::string            path    = "/assets/materials/" + name + ".tex";
    std::shared_ptr<Image> img_ptr = std::make_shared<Image>();
    auto&                  img     = *img_ptr;
    img.key                        = name;
    auto pfile = IsRequiredRead(mode) ? m_vfs->Open(path) : m_vfs->TryOpen(path);
    if (! pfile) return nullptr;
    auto& file = *pfile;
    const auto invalid = [&]() -> std::shared_ptr<Image> {
        if (IsRequiredRead(mode)) m_vfs->ReportInvalidFile(path);
        return {};
    };
    const auto end = file.Size();
    if (!LoadHeader(file, img.header, end)) return invalid();
    const bool prefetch = mode == ImageRead::Prefetch;
    size_t remaining = kImagePrefetchBytes;
    if (prefetch && (img.header.type != ImageType::PNG || img.header.count != 1 ||
                     img.header.depth != 1 || img.header.isSprite))
        return {};

    // image
    const usize image_count = static_cast<usize>(img.header.count);

    img.slots.resize(image_count);
    for (usize i_image = 0; i_image < image_count; i_image++) {
        auto& img_slot = img.slots[i_image];
        auto& mipmaps  = img_slot.mipmaps;

        const i32 levels = file.ReadInt32();
        if (levels <= 0 || levels > (end - file.Tell()) / 12) return invalid();
        if (prefetch && levels > 32) return {};
        const auto mipmap_count = static_cast<usize>(levels);
        if (i_image == 0) img.header.mipmapCount = (i32)mipmap_count;
        mipmaps.resize(mipmap_count);
        std::future<ImageData> base_level;
        const auto finish_base = [&] {
            if (!base_level.valid()) return true;
            auto& base = mipmaps.front();
            base = base_level.get();
            if (!base.data) return false;
            img_slot.width = base.width;
            img_slot.height = base.height;
            SetHeaderPow2(img.header, base.width, base.height);
            return true;
        };
        // load image
        for (usize i_mipmap = 0; i_mipmap < mipmap_count; i_mipmap++) {
            auto& mipmap  = mipmaps.at(i_mipmap);
            mipmap.width  = file.ReadInt32();
            mipmap.height = file.ReadInt32();
            if (!ReadSliceCount(file, img.header, static_cast<int>(i_mipmap), mipmap.width,
                                mipmap.height, mipmap.depth))
                return invalid();
            if (i_mipmap == 0) {
                img_slot.width  = mipmap.width;
                img_slot.height = mipmap.height;
                SetHeaderPow2(img.header, mipmap.width, mipmap.height);
            }

            bool    LZ4_compressed    = false;
            int32_t decompressed_size = 0;
            // check compress
            if (img.header.extraHeader["texb"].val > 1) {
                LZ4_compressed    = file.ReadInt32() == 1;
                decompressed_size = file.ReadInt32();
            }

            i32 src_size = file.ReadInt32();
            if (src_size <= 0 || src_size > end - file.Tell() ||
                mipmap.width <= 0 || mipmap.height <= 0 || decompressed_size < 0 ||
                (LZ4_compressed && !decompressed_size)) return invalid();

            // Raw mip levels and embedded video keep the buffer we read or
            // decompress. Only image containers need a separate pixel buffer.
            const auto stored_size = static_cast<size_t>(src_size);
            if (stored_size > remaining ||
                (LZ4_compressed && static_cast<size_t>(decompressed_size) > remaining - stored_size)) {
                if (prefetch) return {};
                if (!finish_base()) return invalid();
            }
            auto payload = AllocatePayload(stored_size);
            if (file.Read(payload.get(), stored_size) != stored_size) return invalid();
            if (LZ4_compressed) {
                auto decoded = AllocatePayload(static_cast<size_t>(decompressed_size));
                const int written = LZ4_decompress_safe(
                    reinterpret_cast<const char*>(payload.get()),
                    reinterpret_cast<char*>(decoded.get()), src_size, decompressed_size);
                if (written != decompressed_size) {
                    LOG_ERROR("lz4 decompress failed");
                    return invalid();
                }
                payload = std::move(decoded);
                src_size = decompressed_size;
            }
            if (i_image == 0 && i_mipmap == 0) {
                DetectVideoPayload(img.header, payload.get(), std::min<size_t>(src_size, 128));
            }
            if (!HasEmbeddedImagePayload(img.header)) {
                if (img.header.depth > 1 &&
                    src_size != mipmap.width * mipmap.height * mipmap.depth * 4)
                    return invalid();
                mipmap.data = std::move(payload);
                mipmap.size = src_size;
                continue;
            }

            // A base level larger than the read-ahead budget has to be
            // decoded on demand. Give only that payload to a worker while
            // the caller reads the smaller levels from the same stream.
            if (mode == ImageRead::Required && !i_mipmap && levels > 1 &&
                img.header.type == ImageType::PNG && img.header.count == 1 &&
                img.header.depth == 1 && !img.header.isSprite &&
                uint64_t(mipmap.width) * mipmap.height > kImagePrefetchBytes / 4 &&
                platform::AvailableCpuCount() > 1) {
                base_level = std::async(std::launch::async | std::launch::deferred,
                    [bytes = std::move(payload), src_size] {
                        ImageData base;
                        if (DecodeImageContainerBytes(bytes.get(), src_size, base.width,
                                                      base.height, base.data))
                            base.size = static_cast<isize>(base.width) * base.height * 4;
                        return base;
                    });
                continue;
            }

            int decoded_width, decoded_height;
            bool decoded = false;
            if (prefetch || base_level.valid()) {
                const auto size = static_cast<size_t>(src_size);
                decoded = DecodePrefetchedPng({ payload.get(), size }, remaining - size,
                                              decoded_width, decoded_height, mipmap.data);
                if (decoded) {
                    remaining -= static_cast<size_t>(decoded_width) * decoded_height * 4;
                } else {
                    // An unsupported PNG or an oversized tail must not add
                    // an unbounded second decode to the base level's peak.
                    if (prefetch) return {};
                    if (!finish_base()) return invalid();
                }
            }
            if (!decoded && !DecodeImageContainerBytes(payload.get(), src_size, decoded_width,
                                                        decoded_height, mipmap.data))
                return invalid();
            if (img.header.depth > 1) {
                if (decoded_width != mipmap.width || decoded_height != mipmap.height * mipmap.depth)
                    return invalid();
            } else {
                mipmap.width  = decoded_width;
                mipmap.height = decoded_height;
            }
            mipmap.size = static_cast<isize>(decoded_width) * decoded_height * 4;
            img.header.format = TextureFormat::RGBA8;
            if (i_mipmap == 0) {
                img_slot.width = mipmap.width;
                img_slot.height = mipmap.height;
                SetHeaderPow2(img.header, mipmap.width, mipmap.height);
            }
        }
        if (!finish_base()) return invalid();
    }
    return img_ptr;
}

ImageHeader WPTexImageParser::ParseHeader(const std::string& name, ImageRead mode) {
    std::string path  = "/assets/materials/" + name + ".tex";
    auto pfile = IsRequiredRead(mode) ? m_vfs->Open(path) : m_vfs->TryOpen(path);
    if (! pfile) return {};
    auto& file = *pfile;

    const auto read = [&] {
        auto header = ParseHeaderUncached(pfile);
        if (!header.count && IsRequiredRead(mode)) m_vfs->ReportInvalidFile(path);
        return header;
    };
    const auto file_size = static_cast<uint64_t>(file.Usize());
    if (m_vfs->IsMounted("cache") && ! m_cache_namespace.empty()) {
        const auto source = file.CacheIdentity();
        if (source.empty()) return read();
        const auto cache_path = GetTextureHeaderCachePath(m_cache_namespace, name, source);
        if (m_vfs->Contains(cache_path)) {
            ImageHeader cached_header;
            uint64_t    cached_size { 0 };
            auto        cache_file = m_vfs->Open(cache_path);
            if (cache_file && LoadCachedImageHeader(cached_header, cached_size, *cache_file) &&
                cached_size == file_size) {
                return cached_header;
            }
        }

        auto header = read();
        if (!header.count) return header;
        if (auto cache_file = m_vfs->OpenW(cache_path); cache_file) {
            SaveCachedImageHeader(header, file_size, *cache_file);
        }
        return header;
    }

    return read();
}
