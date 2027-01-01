#pragma once

#include "Parameters.hpp"
#include "Type.hpp"
#include "Core/NoCopyMove.hpp"
#include "Core/MapSet.hpp"
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace wallpaper
{

class Image;
struct SceneTexture;

namespace vulkan
{

class Device;

VkFormat             ToVkType(TextureFormat);
VkSamplerAddressMode ToVkType(TextureWrap);
VkFilter             ToVkType(TextureFilter);

enum class TexUsage
{
    COLOR,
    DEPTH
};

using TexHash = std::size_t;

struct TextureCachePendingImageUpload {
    std::string                      key;
    ImageParameters                  image;
    VkImageLayout                    old_layout { VK_IMAGE_LAYOUT_UNDEFINED };
    VmaBufferParameters             staging;
    std::vector<VkBufferImageCopy>  regions;
};

struct TextureCachePendingRenderTargetClear {
    std::string key;
    std::weak_ptr<const VmaImageParameters> image;
};

struct TextureKey {
    i32           width { 0 };
    i32           height { 0 };
    TexUsage      usage { TexUsage::COLOR };
    TextureFormat format { TextureFormat::RGBA8 };
    TextureSample sample {};
    uint          mipmap_level { 1 };
    uint          sample_count { 1 };
    // Logical reconstruction is part of allocation identity even if the physical descriptor
    // stays equal. Reusing that old image would preserve contents past the requested reset.
    uint64_t      allocation_revision { 0 };
    bool          upscale_color { false };

    static TexHash HashValue(const TextureKey&);

    bool operator==(const TextureKey&) const = default;
};

class TextureCache : NoCopy, NoMove {
public:
    TextureCache(const Device&);
    ~TextureCache();

    void Clear();
    bool ReleaseTexture(std::string_view key);
    bool ReleaseRenderTarget(std::string_view key);
    void RetireUnusedRenderTargets();

    ImageSlotsRef                    CreateTex(const Image&);
    std::optional<ImageSlotsRef>     FindTex(std::string_view key) const;
    std::optional<ImageParameters>   TransparentPixel();

    std::optional<ImageParameters> Query(const std::string& key, const TextureKey& target,
                                         bool persist = false);

    // True only if the binding now samples a magnified image.
    bool BindUpscale(const std::string& key, ImageParameters&, int mode, const SceneTexture&,
                     VkExtent2D content, double draw_width, double draw_height);
    void ForgetUpscale(VkImageView);
    void VideoUploaded(VkImageView);
    FrameUpscaleStatus RecordUpscales(vvk::CommandBuffer&, int video_mode, int image_mode);
    void RecordUploads(vvk::CommandBuffer&);
    void RetireCompletedUploads();
    void MarkShareReady(std::string_view key);
    std::size_t GetTrackedBytes() const;
    std::size_t GetTrackedImageCount() const;

    void RecGenerateMipmaps(vvk::CommandBuffer& cmd, const ImageParameters& image) const;

private:
    std::optional<VmaImageParameters> CreateTex(TextureKey);
    void                              purgePendingUploads(std::string_view key);

    struct ImageCacheRevision {
        uint64_t content { 0 };
        uint64_t texture_resolution_epoch { 0 };

        bool operator==(const ImageCacheRevision&) const = default;
    };

    struct CachedTexture {
        ImageSlots         images;
        ImageCacheRevision revision;
        TextureFormat      format;
        TextureSample      sample;
    };

    std::vector<std::shared_ptr<TextureEnhancement>> m_enhancements;
    std::vector<std::shared_ptr<video::Upscale>> m_static_uploads;
    std::size_t EnhancementBytes() const;

    const Device&                   m_device;
    Map<std::string, CachedTexture> m_tex_map;
    std::shared_ptr<const VmaImageParameters> m_transparent_pixel;

    // A transient target gives up its lookup name at its final reader. A
    // prepared pass can still retain its image after the name changes hands.
    enum class TargetUse { Available, Transient, Persistent };
    struct QueryTex {
        TargetUse          use { TargetUse::Available };
        TextureKey         content_key;
        uint64_t           generation { 0 };
        std::shared_ptr<const VmaImageParameters> image;
    };
    std::vector<std::unique_ptr<QueryTex>> m_query_texs;
    Map<std::string, QueryTex*>            m_query_map;
    uint64_t                              m_render_target_generation { 0 };
    std::vector<TextureCachePendingImageUpload>       m_pending_image_uploads;
    std::vector<TextureCachePendingImageUpload>       m_inflight_image_uploads;
    std::vector<TextureCachePendingRenderTargetClear> m_pending_render_target_clears;
};

} // namespace vulkan
} // namespace wallpaper
