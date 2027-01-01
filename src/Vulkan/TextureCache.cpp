
#include "Shader.hpp"
#include "Swapchain.hpp"
#include "TextureCache.hpp"
#include "Scene/SceneTexture.h"
#include "Video/Upscale.hpp"
#include "TexturePixels.hpp"
#include "Device.hpp"
#include "Util.hpp"

#include "Image.hpp"
#include "Core/MapSet.hpp"
#include "Utils/Hash.h"
#include "Utils/Diagnostics.h"
#include "include/Vulkan/Parameters.hpp"
#include "vvk/vulkan_wrapper.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <optional>

using namespace wallpaper;
using namespace wallpaper::vulkan;

namespace wallpaper
{
namespace vulkan
{
struct TextureEnhancement {
    VkImageView source {};
    VkExtent2D content {};
    VkExtent2D target {};
    uint32_t requested_levels { 1 };
    uint32_t levels { 1 };
    vvk::Sampler sampler;
    int mode {};
    bool video {};
    bool enlarge {};
    bool pending { true };
    VkResult status { VK_SUCCESS };
    std::shared_ptr<video::Upscale> result;
};

VkFormat ToVkType(TextureFormat tf) {
    switch (tf) {
    case TextureFormat::BC1: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case TextureFormat::BC2: return VK_FORMAT_BC2_UNORM_BLOCK;
    case TextureFormat::BC3: return VK_FORMAT_BC3_UNORM_BLOCK;
    case TextureFormat::R8: return VK_FORMAT_R8_UNORM;
    case TextureFormat::RG8: return VK_FORMAT_R8G8_UNORM;
    case TextureFormat::RGB8: return VK_FORMAT_R8G8B8_UNORM;
    case TextureFormat::RGBA8: return VK_FORMAT_R8G8B8A8_UNORM;
    case TextureFormat::R32F: return VK_FORMAT_R32_SFLOAT;
    case TextureFormat::RGBA16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
    default: assert(false); return VK_FORMAT_R8G8B8A8_UNORM;
    }
}

VkSamplerAddressMode ToVkType(wallpaper::TextureWrap sam) {
    using namespace wallpaper;
    switch (sam) {
    case TextureWrap::CLAMP_TO_EDGE: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case TextureWrap::REPEAT:
    default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}
VkFilter ToVkType(wallpaper::TextureFilter sam) {
    using namespace wallpaper;
    switch (sam) {
    case TextureFilter::LINEAR: return VK_FILTER_LINEAR;
    case TextureFilter::NEAREST:
    default: return VK_FILTER_NEAREST;
    }
}
} // namespace vulkan
} // namespace wallpaper

namespace
{
void TraceTextureUpload(const char* action, std::string_view key, const ImageParameters& image,
                        VkImageLayout old_layout) {
    if (!wallpaper::diagnostics::Options().trace_texture_uploads) return;
    // Pair the logical key with the physical allocation at queue/record boundaries.
    // In particular, a replaced pending upload must not be mistaken for a completed
    // layout transition simply because a descriptor already references the image.
    LOG_INFO("TextureUploadTrace: action=%s key='%.*s' image=%p extent=%ux%u "
             "mip-levels=%u old-layout=%d",
             action, static_cast<int>(key.size()), key.data(),
             reinterpret_cast<void*>(image.handle), image.extent.width, image.extent.height,
             image.mipmap_level, static_cast<int>(old_layout));
}

void TraceRenderTargetAllocation(const char* action, std::string_view key,
                                 const ImageParameters& image, uint64_t generation,
                                 bool persistent) {
    if (!wallpaper::diagnostics::Options().trace_texture_uploads) return;
    // A numeric image handle may recur after retirement. Record the allocation's
    // generation when a key is created, replaced or assigned shared storage so
    // retained history can be joined to the actual submitted image lifetime.
    LOG_INFO("TextureRenderTargetAllocation: action=%s key='%.*s' generation=%llu "
             "image=%p extent=%ux%u persistent=%s",
             action, static_cast<int>(key.size()), key.data(),
             static_cast<unsigned long long>(generation), reinterpret_cast<void*>(image.handle),
             image.extent.width, image.extent.height, persistent ? "true" : "false");
}

VkSamplerCreateInfo GenSamplerInfo(const Device& device, const TextureSample& sam,
                                   uint32_t mipmap_levels, bool compare) {
    const float anisotropy = sam.anisotropic && device.features().samplerAnisotropy
        ? std::min(8.0f, device.limits().maxSamplerAnisotropy)
        : 1.0f;
    const float max_lod = mipmap_levels > 0
        ? static_cast<float>(mipmap_levels - 1)
        : 0.0f;

    VkSamplerCreateInfo sampler_info { .sType            = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                                       .pNext            = nullptr,
                                       .magFilter        = ToVkType(sam.magFilter),
                                       .minFilter        = (ToVkType(sam.minFilter)),
                                       .mipmapMode       = sam.minFilter == TextureFilter::NEAREST
                                           ? VK_SAMPLER_MIPMAP_MODE_NEAREST
                                           : VK_SAMPLER_MIPMAP_MODE_LINEAR,
                                       .addressModeU     = (ToVkType(sam.wrapS)),
                                       .addressModeV     = (ToVkType(sam.wrapT)),
                                       .addressModeW     = (ToVkType(sam.wrapT)),
                                       .anisotropyEnable = anisotropy > 1.0f,
                                       .maxAnisotropy    = anisotropy,
                                       // Shadow atlases hold reversed depth (near = 1): a receiver
                                       // is lit when its light-space depth is GREATER than the
                                       // stored caster depth.
                                       .compareEnable    = compare,
                                       .compareOp        = compare ? VK_COMPARE_OP_GREATER
                                                                   : VK_COMPARE_OP_NEVER,
                                       .minLod           = (0.0f),
                                       .maxLod           = max_lod,
                                       .borderColor      = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
                                       .unnormalizedCoordinates = (false) };
    return sampler_info;
}

void RecordClearNewRenderTargetToTransparentBlack(vvk::CommandBuffer& cmd,
                                                  const ImageParameters& image) {
    VkImageSubresourceRange subresourceRange {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0,
        .levelCount     = VK_REMAINING_MIP_LEVELS,
        .baseArrayLayer = 0,
        .layerCount     = VK_REMAINING_ARRAY_LAYERS,
    };
    {
        VkImageMemoryBarrier to_transfer {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = 0,
            .dstAccessMask    = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout        = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image            = image.handle,
            .subresourceRange = subresourceRange,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            to_transfer);
    }

    const VkClearColorValue transparent_black { .float32 = { 0.0f, 0.0f, 0.0f, 0.0f } };
    cmd.ClearColorImage(image.handle,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        &transparent_black,
                        subresourceRange);

    {
        const bool msaa = image.samples > 1;
        VkImageMemoryBarrier after_clear {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask    = msaa ? (VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT)
                                  : VK_ACCESS_SHADER_READ_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout        = msaa ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image            = image.handle,
            .subresourceRange = subresourceRange,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                            msaa ? VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
                                 : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            after_clear);
    }
}

std::size_t ImageAllocationBytes(const VmaImageParameters& image) {
    return image.handle ? static_cast<std::size_t>(image.handle.AllocationSize()) : 0u;
}

std::size_t ImageSlotsAllocationBytes(const ImageSlots& slots) {
    std::size_t total = 0;
    for (const auto& image : slots.slots) {
        total += ImageAllocationBytes(image);
    }
    return total;
}

bool TextureSlotsResident(const ImageSlots& slots) {
    if (slots.slots.empty()) return false;
    for (const auto& slot : slots.slots) {
        if (!slot.handle || !slot.view || !slot.sampler) return false;
    }
    return true;
}

inline std::optional<VmaImageParameters>
CreateImage(const Device& device, VkExtent3D extent, u32 miplevel, VkFormat format,
            VkSamplerCreateInfo sampler_info, VkImageUsageFlags usage,
            VmaMemoryUsage mem_usage = VMA_MEMORY_USAGE_GPU_ONLY,
            VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
            VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT) {
    VmaImageParameters image;
    do {
        const u32 mip_levels = samples > VK_SAMPLE_COUNT_1_BIT ? 1u : miplevel;
        VkImageCreateInfo info {
            .sType                 = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext                 = nullptr,
            .imageType             = extent.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
            .format                = format,
            .extent                = extent,
            .mipLevels             = mip_levels,
            .arrayLayers           = 1,
            .samples               = samples,
            .tiling                = VK_IMAGE_TILING_OPTIMAL,
            .usage                 = usage,
            .sharingMode           = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .initialLayout         = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        image.extent = info.extent;
        image.samples = static_cast<uint>(samples);
        VmaAllocationCreateInfo vma_info {};
        vma_info.usage = mem_usage;
        VVK_CHECK_ACT(break,
                      vvk::CreateImage(device.vma_allocator(), info, vma_info, image.handle));

        image.mipmap_level = mip_levels;
        {
            VkImageViewCreateInfo createinfo {
                .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .pNext    = nullptr,
                .image    = *image.handle,
                .viewType = extent.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D,
                .format   = format,
                .subresourceRange =
                    VkImageSubresourceRange {
                        .aspectMask     = aspect,
                        .baseMipLevel   = 0,
                        .levelCount     = mip_levels,
                        .baseArrayLayer = 0,
                        .layerCount     = 1,
                    },
            };
            VVK_CHECK_ACT(break, device.handle().CreateImageView(createinfo, image.view));
        }
        VVK_CHECK_ACT(break, device.handle().CreateSampler(sampler_info, image.sampler));
        return image;
    } while (false);
    /*
    if (result != vk::Result::eSuccess) {
        device.DestroyImageParameters(image);
    }
    */
    return std::nullopt;
}

void RecordCopyImageData(vvk::CommandBuffer& cmd, const TextureCachePendingImageUpload& upload) {
    const auto& image = upload.image;
    VkImageSubresourceRange subresourceRange {
        .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel   = 0,
        .levelCount     = static_cast<uint32_t>(upload.regions.size()),
        .baseArrayLayer = 0,
        .layerCount     = 1,
    };
    {
        VkImageMemoryBarrier in_bar {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask    = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout        = upload.old_layout,
            .newLayout        = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .image            = image.handle,
            .subresourceRange = subresourceRange,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            in_bar);
    }
    cmd.CopyBufferToImage(*upload.staging.handle, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          upload.regions);
    {
        VkImageMemoryBarrier out_bar {
            .sType            = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext            = nullptr,
            .srcAccessMask    = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask    = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout        = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout        = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            .image            = image.handle,
            .subresourceRange = subresourceRange,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            out_bar);
    }
}

bool CanReuseTextureSlots(const ImageSlots& existing, const Image& image) {
    if (existing.slots.size() != image.slots.size()) return false;

    for (usize i = 0; i < image.slots.size(); i++) {
        const auto& cached_slot = existing.slots[i];
        const auto& next_slot = image.slots[i];
        if (cached_slot.extent.width != static_cast<uint32_t>(next_slot.width) ||
            cached_slot.extent.height != static_cast<uint32_t>(next_slot.height) ||
            next_slot.mipmaps.empty() ||
            cached_slot.extent.depth != static_cast<uint32_t>(next_slot.mipmaps.front().depth) ||
            cached_slot.mipmap_level != next_slot.mipmaps.size()) {
            return false;
        }
    }

    return true;
}

std::optional<TextureCachePendingImageUpload>
BuildImageUploadJob(const Device& device, std::string_view key, const Image& image,
                    const ImageSlots& slots, usize slot_index, VkImageLayout old_layout) {
    if (slot_index >= image.slots.size() || slot_index >= slots.slots.size()) return std::nullopt;

    const auto& image_slot = image.slots[slot_index];
    const auto& gpu_slot   = slots.slots[slot_index];
    TextureCachePendingImageUpload upload;
    upload.key        = std::string(key);
    upload.image      = ImageParameters(gpu_slot);
    upload.old_layout = old_layout;
    // All mip levels share one staging allocation and one copy command. Keep
    // offsets aligned to both four bytes and a whole texel block, including
    // three-byte RGB pixels and the 8/16-byte BC blocks.
    const bool expand = slots.format != ToVkType(image.header.format);
    const size_t alignment = slots.format == VK_FORMAT_R8G8B8_UNORM ? 12 : 16;
    size_t bytes = 0;
    upload.regions.reserve(image_slot.mipmaps.size());
    for (const auto& mip : image_slot.mipmaps) {
        bytes = (bytes + alignment - 1) / alignment * alignment;
        upload.regions.push_back(VkBufferImageCopy {
            .bufferOffset = bytes,
            .imageSubresource = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = static_cast<uint32_t>(upload.regions.size()),
                .layerCount = 1,
            },
            .imageExtent = { static_cast<uint32_t>(mip.width), static_cast<uint32_t>(mip.height),
                             static_cast<uint32_t>(mip.depth) },
        });
        bytes += expand ? size_t(mip.width) * size_t(mip.height) * size_t(mip.depth) * 4
                        : static_cast<size_t>(mip.size);
    }

    if (!CreateStagingBuffer(device.vma_allocator(), bytes, upload.staging)) return std::nullopt;
    auto* dst = upload.staging.mappedData();
    for (size_t level = 0; level < image_slot.mipmaps.size(); ++level) {
        const auto& mip = image_slot.mipmaps[level];
        auto* pixels = dst + upload.regions[level].bufferOffset;
        const auto size = static_cast<size_t>(mip.size);
        if (!expand) {
            std::memcpy(pixels, mip.data.get(), size);
            continue;
        }
        const auto& extent = upload.regions[level].imageExtent;
        if (!ExpandTextureRgba8(image.header.format, extent.width, extent.height * extent.depth,
                                { mip.data.get(), size },
                                { pixels, size_t(extent.width) * extent.height * extent.depth * 4 })) {
            LOG_ERROR("Invalid texture payload for '%s' at level %zu", image.key.c_str(), level);
            return std::nullopt;
        }
    }

    return upload;
}

bool QueueImageDataUploads(const Device& device, std::string_view key, const Image& image,
                           const ImageSlots& slots, VkImageLayout old_layout,
                           std::vector<TextureCachePendingImageUpload>& pending_uploads) {
    const auto first = pending_uploads.size();
    for (usize i = 0; i < image.slots.size(); i++) {
        auto upload = BuildImageUploadJob(device, key, image, slots, i, old_layout);
        if (!upload) {
            pending_uploads.resize(first);
            return false;
        }
        TraceTextureUpload("queue-image", upload->key, upload->image, upload->old_layout);
        pending_uploads.emplace_back(std::move(*upload));
    }
    return true;
}

VkFormat SampledTextureFormat(const Device& device, const ImageHeader& header) {
    const auto native = ToVkType(header.format);
    switch (header.format) {
    case TextureFormat::BC1:
    case TextureFormat::BC2:
    case TextureFormat::BC3:
        // Full BC support guarantees sampling and linear filtering. Devices
        // without the full family may still expose individual usable formats.
        if (device.features().textureCompressionBC) return native;
        break;
    case TextureFormat::RGB8: break;
    default: return native;
    }

    VkFormatFeatureFlags required = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                    VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (header.sample.magFilter == TextureFilter::LINEAR ||
        header.sample.minFilter == TextureFilter::LINEAR) {
        required |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    }
    const auto features = device.gpu().GetFormatProperties(native).optimalTilingFeatures;
    return (features & required) == required ? native : VK_FORMAT_R8G8B8A8_UNORM;
}

bool CreateImageSlotsForTexture(const Device& device, const Image& image, ImageSlots& slots) {
    const auto& sam = image.header.sample;
    slots.format = SampledTextureFormat(device, image.header);
    slots.slots.reserve(image.slots.size());
    for (const auto& slot : image.slots) {
        if (slot.width <= 0 || slot.height <= 0 || slot.mipmaps.empty()) return false;
        const auto levels = static_cast<uint32_t>(slot.mipmaps.size());
        const auto sampler = GenSamplerInfo(device, sam, levels, false);
        const VkExtent3D extent { static_cast<uint32_t>(slot.width),
                                  static_cast<uint32_t>(slot.height),
                                  static_cast<uint32_t>(slot.mipmaps.front().depth) };
        auto gpu = CreateImage(device, extent, levels, slots.format, sampler,
                               VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        if (!gpu) return false;

        LOG_INFO("TextureSampler: key='%s' slot=%zu min=%s mag=%s wrap=%s/%s "
                 "anisotropy=%.0f mip-levels=%u",
                 image.key.c_str(), slots.slots.size(),
                 TextureFilterName(sam.minFilter).data(), TextureFilterName(sam.magFilter).data(),
                 TextureWrapName(sam.wrapS).data(), TextureWrapName(sam.wrapT).data(),
                 sampler.maxAnisotropy, levels);
        slots.slots.emplace_back(std::move(*gpu));
    }
    return true;
}
} // namespace

std::size_t TextureKey::HashValue(const TextureKey& k) {
    std::size_t seed { 0 };
    utils::hash_combine(seed, k.width);
    utils::hash_combine(seed, k.height);
    utils::hash_combine(seed, (int)k.usage);
    utils::hash_combine(seed, (int)k.format);
    utils::hash_combine(seed, (int)k.mipmap_level);

    utils::hash_combine(seed, (int)k.sample.wrapS);
    utils::hash_combine(seed, (int)k.sample.wrapT);
    utils::hash_combine(seed, (int)k.sample.magFilter);
    utils::hash_combine(seed, (int)k.sample.minFilter);
    utils::hash_combine(seed, k.sample.anisotropic);
    utils::hash_combine(seed, (int)k.sample_count);
    utils::hash_combine(seed, k.allocation_revision);
    utils::hash_combine(seed, k.upscale_color);
    return seed;
}

ImageSlotsRef TextureCache::CreateTex(const Image& image) {
    const ImageCacheRevision revision { image.revision, image.textureResolutionEpoch };
    const auto it = m_tex_map.find(image.key);
    const bool first_residency = it == m_tex_map.end();
    if (!first_residency) {
        auto& cached = it->second;
        // Glyph pages and imported textures can change their pixel format or
        // sampler without changing size. Both are fixed at image creation.
        const bool compatible = cached.format == image.header.format &&
                                cached.sample == image.header.sample;
        if (compatible && cached.revision == revision) return cached.images;

        // Several CPU revisions can replace a texture while graph activation is
        // still preparing, before RecordUploads records its first GPU transition.
        // Reusing that allocation must keep the pending job's incoming layout;
        // allocation/residency does not imply SHADER_READ_ONLY_OPTIMAL. All slots
        // of a key are queued and recorded together, so their incoming layout is
        // shared. Once no job is pending, the prior upload established shader-read.
        const auto pending_upload = std::find_if(
            m_pending_image_uploads.begin(), m_pending_image_uploads.end(),
            [&image](const auto& upload) { return upload.key == image.key; });
        const VkImageLayout incoming_layout = pending_upload != m_pending_image_uploads.end()
            ? pending_upload->old_layout : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        // A compatible re-upload can retain its view while replacing every
        // pixel. Do not associate the new revision with the previous result.
        for (auto& slot : cached.images.slots) ForgetUpscale(*slot.view);
        purgePendingUploads(image.key);
        if (compatible && CanReuseTextureSlots(cached.images, image) &&
            QueueImageDataUploads(m_device,
                                  image.key,
                                  image,
                                  cached.images,
                                  incoming_layout,
                                  m_pending_image_uploads)) {
            cached.revision = revision;
            return cached.images;
        }

        m_tex_map.erase(it);
    }

    ImageSlots img_slots;
    if (!CreateImageSlotsForTexture(m_device, image, img_slots)) return {};

    if (!QueueImageDataUploads(
            m_device, image.key, image, img_slots, VK_IMAGE_LAYOUT_UNDEFINED, m_pending_image_uploads)) {
        return {};
    }
    const auto entry = m_tex_map.emplace(
        image.key, CachedTexture { std::move(img_slots), revision, image.header.format,
                                   image.header.sample }).first;
    if (first_residency) {
        LOG_INFO("TextureCacheUploadQueued: key='%s' slots=%zu revision=%zu",
                 image.key.c_str(),
                 image.slots.size(),
                 static_cast<size_t>(image.revision));
    }
    return entry->second.images;
}

std::optional<ImageSlotsRef> TextureCache::FindTex(std::string_view key) const {
    const auto texture_it = m_tex_map.find(key);
    if (texture_it == m_tex_map.end()) return std::nullopt;
    if (!TextureSlotsResident(texture_it->second.images)) return std::nullopt;
    return ImageSlotsRef(texture_it->second.images);
}

std::optional<ImageParameters> TextureCache::TransparentPixel() {
    // Keep this allocation outside the render-target pool. Even a matching 1x1
    // target can contain the result of an earlier pass when the pool reuses it.
    if (!m_transparent_pixel) {
        auto image = CreateTex(TextureKey { .width = 1, .height = 1 });
        if (!image) return std::nullopt;
        m_transparent_pixel = std::make_shared<VmaImageParameters>(std::move(*image));
        m_pending_render_target_clears.push_back({ "transparent-pixel", m_transparent_pixel });
    }
    return ImageParameters(m_transparent_pixel);
}

std::optional<VmaImageParameters> TextureCache::CreateTex(TextureKey tex_key) {
    VmaImageParameters image_paras;
    do {
        VkSamplerCreateInfo sam_info = GenSamplerInfo(m_device, tex_key.sample, tex_key.mipmap_level,
                                                     tex_key.usage == TexUsage::DEPTH);
        VkExtent3D          ext { (u32)tex_key.width, (u32)tex_key.height, 1 };
        const auto samples = static_cast<VkSampleCountFlagBits>(
            tex_key.sample_count > 0 ? tex_key.sample_count : 1u);

        if (tex_key.usage == TexUsage::DEPTH) {
            if (auto opt = CreateImage(m_device,
                                       ext,
                                       1,
                                       VK_FORMAT_D32_SFLOAT,
                                       sam_info,
                                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                           VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                       VMA_MEMORY_USAGE_GPU_ONLY,
                                       VK_IMAGE_ASPECT_DEPTH_BIT,
                                       samples);
                opt.has_value()) {
                image_paras = std::move(opt.value());
                // The blocker search reads the same depth attachment as the
                // comparison sampler. Retain both samplers with the allocation
                // so replacing a pooled target cannot invalidate either view.
                sam_info.compareEnable = VK_FALSE;
                sam_info.magFilter = sam_info.minFilter = VK_FILTER_NEAREST;
                sam_info.anisotropyEnable = VK_FALSE;
                VVK_CHECK_ACT(break, m_device.handle().CreateSampler(
                    sam_info, image_paras.raw_depth_sampler));
            } else
                break;
            return image_paras;
        }

        VkFormat format = ToVkType(tex_key.format);
        if (auto opt =
                CreateImage(m_device,
                            ext,
                            tex_key.mipmap_level,
                            format,
                            sam_info,
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                            VMA_MEMORY_USAGE_GPU_ONLY,
                            VK_IMAGE_ASPECT_COLOR_BIT,
                            samples);
            opt.has_value()) {
            image_paras = std::move(opt.value());
        } else
            break;

        return image_paras;
    } while (false);
    return std::nullopt;
}

TextureCache::TextureCache(const Device& device): m_device(device) {}

TextureCache::~TextureCache() {};

void TextureCache::Clear() {
    m_static_uploads.clear();
    m_enhancements.clear();
    m_transparent_pixel.reset();
    m_tex_map.clear();
    m_query_texs.clear();
    m_query_map.clear();
    m_pending_image_uploads.clear();
    m_inflight_image_uploads.clear();
    m_pending_render_target_clears.clear();
}

bool TextureCache::ReleaseTexture(std::string_view key) {
    const std::string key_string(key);
    const auto        before_bytes = GetTrackedBytes();
    const auto        before_count = GetTrackedImageCount();

    purgePendingUploads(key_string);
    if (auto it = m_tex_map.find(key_string); it != m_tex_map.end()) {
        for (const auto& slot : it->second.images.slots) ForgetUpscale(*slot.view);
    }
    const auto erased = m_tex_map.erase(key_string);
    if (erased == 0) return false;

    LOG_INFO("TextureCacheRelease: static key='%s' bytes-before=%zu bytes-after=%zu "
             "images-before=%zu images-after=%zu",
             key_string.c_str(),
             before_bytes,
             GetTrackedBytes(),
             before_count,
             GetTrackedImageCount());
    return true;
}

bool TextureCache::ReleaseRenderTarget(std::string_view key) {
    const auto it = m_query_map.find(key);
    if (it == m_query_map.end()) return false;

    const auto before_bytes = GetTrackedBytes();
    const auto before_count = GetTrackedImageCount();
    const auto* target = it->second;
    std::erase_if(m_query_texs, [target](const auto& query) { return query.get() == target; });
    m_query_map.erase(it);

    LOG_INFO("TextureCacheRelease: render-target key='%.*s' bytes-before=%zu bytes-after=%zu "
             "images-before=%zu images-after=%zu",
             static_cast<int>(key.size()), key.data(), before_bytes, GetTrackedBytes(),
             before_count, GetTrackedImageCount());
    return true;
}

void TextureCache::RetireUnusedRenderTargets() {
    // Final-reader handoff removes transient query names while prepared passes retain their
    // image references. An empty lookup alone therefore cannot identify unused storage. The
    // renderer calls this only after prior GPU work completes and stale passes/bindings retire;
    // a pool entry with no logical key and no external image owner has reached its final use.
    const auto before_bytes = GetTrackedBytes();
    const auto before_count = GetTrackedImageCount();
    const auto retired = std::erase_if(m_query_texs, [](const auto& query) {
        return query->use == TargetUse::Available && query->image.use_count() == 1;
    });
    if (retired != 0) {
        LOG_INFO("TextureCacheRetireUnusedTargets: released=%zu bytes-before=%zu bytes-after=%zu "
                 "images-before=%zu images-after=%zu",
                 retired, before_bytes, GetTrackedBytes(), before_count, GetTrackedImageCount());
    }
}

std::optional<ImageParameters> TextureCache::Query(const std::string& key,
                                                   const TextureKey& target, bool persist) {
    const auto bind = [persist](QueryTex& query) {
        query.use = persist ? TargetUse::Persistent : TargetUse::Transient;
        ImageParameters image(query.image);
        image.allocation_revision   = query.content_key.allocation_revision;
        image.allocation_generation = query.generation;
        return image;
    };

    QueryTex* replace = nullptr;
    if (const auto it = m_query_map.find(key); it != m_query_map.end()) {
        auto* query = it->second;
        if (query->content_key == target) return bind(*query);

        LOG_INFO("TextureCache: resize cached render target key='%s' previousHash=%zu nextHash=%zu "
                 "previousSize=[%u, %u] nextSize=[%d, %d] previousRevision=%llu nextRevision=%llu",
                 key.c_str(), TextureKey::HashValue(query->content_key), TextureKey::HashValue(target),
                 query->image->extent.width, query->image->extent.height, target.width, target.height,
                 static_cast<unsigned long long>(query->content_key.allocation_revision),
                 static_cast<unsigned long long>(target.allocation_revision));

        replace = query;
    } else {
        for (auto& query : m_query_texs) {
            if (query->use != TargetUse::Available || !(query->content_key == target)) continue;
            m_query_map.emplace(key, query.get());
            TraceRenderTargetAllocation("share", key, *query->image, query->generation, persist);
            return bind(*query);
        }
    }

    // A color chain keeps its logical texel dimensions and independent FBOs.
    // Allocate the higher raster density only for its two composition slots.
    // If the expanded image cannot be created, the original allocation is
    // still a valid 1x sampling target for the layer and its readers.
    std::optional<VmaImageParameters> image;
    if (target.upscale_color) {
        const auto& limits = m_device.limits();
        const auto max_width = std::min(limits.maxImageDimension2D, limits.maxFramebufferWidth);
        const auto max_height = std::min(limits.maxImageDimension2D, limits.maxFramebufferHeight);
        if (static_cast<uint32_t>(target.width) <= max_width / 2 &&
            static_cast<uint32_t>(target.height) <= max_height / 2) {
            auto enlarged = target;
            enlarged.width *= 2;
            enlarged.height *= 2;
            image = CreateTex(enlarged);
        }
        if (!image) LOG_WARN("Texture upscale target='%s' keeping native raster %dx%d",
                             key.c_str(), target.width, target.height);
    }
    if (!image) image = CreateTex(target);
    if (!image) return std::nullopt;
    auto* query = replace;
    if (!query) {
        query = m_query_texs.emplace_back(std::make_unique<QueryTex>()).get();
        m_query_map.emplace(key, query);
    }
    query->content_key = target;
    query->image       = std::make_shared<VmaImageParameters>(std::move(*image));
    query->generation  = ++m_render_target_generation;

    // Feedback passes can sample an allocation before its first writer. Queue the
    // transparent initial clear in the next frame, alongside other pending uploads.
    if (target.usage != TexUsage::DEPTH) {
        m_pending_render_target_clears.push_back({ key, query->image });
        TraceTextureUpload("queue-clear", key, *query->image, VK_IMAGE_LAYOUT_UNDEFINED);
        LOG_INFO("TextureCacheInitialClearQueued: key='%s' render-target=%ux%u mip-levels=%u "
                 "transparent-black=true",
                 key.c_str(), query->image->extent.width, query->image->extent.height,
                 target.mipmap_level);
    }
    TraceRenderTargetAllocation(replace ? "replace" : "create", key, *query->image,
                                query->generation, persist);
    return bind(*query);
}

void TextureCache::MarkShareReady(std::string_view key) {
    const auto query_it = m_query_map.find(key);
    if (query_it == m_query_map.end()) return;

    auto* query = query_it->second;
    if (query->use == TargetUse::Persistent) return;
    m_query_map.erase(query_it);
    query->use = TargetUse::Available;
}

void TextureCache::purgePendingUploads(std::string_view key) {
    const auto same_key = [key](const auto& work) {
        return work.key == key;
    };
    if (wallpaper::diagnostics::Options().trace_texture_uploads) {
        for (const auto& upload : m_pending_image_uploads) {
            if (same_key(upload)) {
                TraceTextureUpload("purge-pending-image", key, upload.image, upload.old_layout);
            }
        }
    }
    std::erase_if(m_pending_image_uploads, same_key);
}

std::size_t TextureCache::EnhancementBytes() const {
    std::size_t total = 0;
    for (const auto& item : m_enhancements)
        if (item->result) total += item->result->Bytes();
    return total;
}

bool TextureCache::BindUpscale(const std::string& key, ImageParameters& image, int mode,
                               const SceneTexture& texture, VkExtent2D content, double draw_width,
                               double draw_height) {
    const VkExtent2D size { image.extent.width, image.extent.height };
    if (!mode || !image.view || draw_width <= 0 || draw_height <= 0) return false;
    const auto target = video::Upscale::Target(mode, content, draw_width, draw_height);
    const bool enlarge = video::Upscale::Enlarges(content, target);
    const bool is_video = texture.isVideo;
    const auto& sample = texture.sample;
    // Padded textures need individual taps clamped to the visible rectangle
    // instead of blitting the padding into the smaller levels.
    const bool linear = sample.minFilter == TextureFilter::LINEAR;
    const bool padded = content.width != size.width || content.height != size.height;
    uint32_t levels = !is_video && !enlarge ? image.mipmap_level : 1u;
    if (enlarge && linear && !padded && texture.upscaleMips) {
        levels = std::bit_width(std::max(size.width, size.height));
    }
    // Layers can share a source at different magnifications. Retain the
    // decision even for a skipped binding so the frame can report it.
    // A failed allocation can be retried on the next graph refresh.
    auto& binding = image.upscale;
    for (const auto& item : m_enhancements) {
        if (item->source == image.view && item->video == is_video && item->mode == mode &&
            item->content.width == content.width && item->content.height == content.height &&
            item->target.width == target.width && item->target.height == target.height &&
            item->requested_levels == levels &&
            item->status == VK_SUCCESS) {
            binding = item;
            break;
        }
    }
    if (!binding) {
        binding = std::make_shared<TextureEnhancement>();
        binding->source = image.view;
        binding->content = content;
        binding->target = target;
        binding->requested_levels = levels;
        binding->mode = mode;
        binding->video = is_video;
        binding->enlarge = enlarge;
        m_enhancements.push_back(binding);
        if (enlarge || video::Upscale::RunsAtNativeSize(mode)) {
            // The source sampler may have maxLod == 0. Keep the replacement
            // with the result, beyond the first static upload's scratch fence.
            const auto create = [&](uint32_t count) {
                binding->levels = count;
                if (count > image.mipmap_level) {
                    auto info = GenSamplerInfo(m_device, sample, count, false);
                    binding->status = m_device.handle().CreateSampler(info, binding->sampler);
                    if (binding->status != VK_SUCCESS) return;
                }
                binding->result = video::Upscale::Create(*m_device.gpu(), *m_device.handle(),
                    m_device.graphics_queue().family_index, mode, enlarge, size,
                    VK_FORMAT_R8G8B8A8_UNORM, binding->status,
                    { image.view, content, count, target });
            };
            create(levels);
            if (enlarge && levels > 1 && !binding->result &&
                binding->status != VK_ERROR_DEVICE_LOST) {
                LOG_WARN("Texture upscale key='%s' mip allocation failed (%d), retrying base level",
                         key.c_str(), binding->status);
                binding->sampler = {};
                create(1);
            }
            if (!binding->result) {
                LOG_WARN("Texture upscale key='%s' video=%d source=%ux%u requested=%d active=0 "
                         "VkResult=%d, keeping original", key.c_str(), is_video, size.width,
                         size.height, mode, binding->status);
                return false;
            }
        }
        LOG_INFO("Texture upscale key='%s' video=%d source=%ux%u storage=%ux%u draw=%.0fx%.0f "
                 "requested=%d active=%d target=%ux%u bytes=%zu", key.c_str(), is_video,
                 content.width, content.height, size.width, size.height, draw_width, draw_height,
                 mode, binding->result ? mode : 0, target.width, target.height,
                 binding->result ? static_cast<size_t>(binding->result->Bytes()) : 0);
    }
    if (!binding->result) return false;
    image.handle = binding->result->Output();
    image.view = binding->result->View();
    image.mipmap_level = binding->levels;
    if (binding->sampler) image.sampler = *binding->sampler;
    if (enlarge && linear) image.upscaled_content = target;
    return enlarge;
}

void TextureCache::ForgetUpscale(VkImageView view) {
    std::erase_if(m_enhancements, [view](const auto& item) { return item->source == view; });
}

void TextureCache::VideoUploaded(VkImageView view) {
    for (auto& item : m_enhancements) {
        if (item->video && item->source == view) item->pending = true;
    }
}

FrameUpscaleStatus TextureCache::RecordUpscales(vvk::CommandBuffer& cmd, int video_mode,
                                                int image_mode) {
    // The previous fence has retired and all current bindings now exist.
    // Entries held only by this cache have no remaining readers.
    std::erase_if(m_enhancements, [](const auto& item) { return item.use_count() == 1; });
    FrameUpscaleStatus frame { .video = { .mode = video_mode }, .image = { .mode = image_mode } };
    for (const auto& item : m_enhancements) {
        auto& state = item->video ? frame.video : frame.image;
        if (item->mode == state.mode) {
            if (item->status != VK_SUCCESS) state.error = item->status;
            else if (!item->result) ++state.skipped;
            else if (item->enlarge) ++state.upscaled;
            else ++state.restored;
        }
        if (!item->result || !item->pending) continue;
        item->result->Record(*cmd);
        if (!item->video) m_static_uploads.push_back(item->result);
        item->pending = false;
    }
    return frame;
}

void TextureCache::RecordUploads(vvk::CommandBuffer& cmd) {
    if (m_pending_render_target_clears.empty() && m_pending_image_uploads.empty()) return;

    // A name can be rebound or resized before the first submission. Clear
    // each allocation still owned by the pool or a pass, regardless of its
    // current name, without keeping discarded allocations alive for the GPU.
    for (const auto& clear : m_pending_render_target_clears) {
        if (auto image = clear.image.lock()) {
            TraceTextureUpload("record-clear", clear.key, *image, VK_IMAGE_LAYOUT_UNDEFINED);
            RecordClearNewRenderTargetToTransparentBlack(cmd, *image);
        }
    }
    m_pending_render_target_clears.clear();

    for (const auto& upload : m_pending_image_uploads) {
        TraceTextureUpload("record-image", upload.key, upload.image, upload.old_layout);
        RecordCopyImageData(cmd, upload);
    }

    // The frame fence retires the previous batch before recording starts.
    // Retain all staging allocations until this frame's fence signals.
    m_inflight_image_uploads.swap(m_pending_image_uploads);
}

void TextureCache::RetireCompletedUploads() {
    // Static colors never need the intermediate feature maps after this
    // fence. The retained result is sampled directly on subsequent frames.
    for (auto& result : m_static_uploads) {
        const bool trace = wallpaper::diagnostics::Options().trace_texture_uploads;
        const auto bytes = trace ? result->Bytes() : 0;
        result->ReleaseScratch();
        if (trace) {
            const auto retained = result->Bytes();
            LOG_INFO("TextureUploadTrace: action=retire-image-upscale output=%ux%u "
                     "released=%zu retained=%zu",
                     result->Extent().width, result->Extent().height,
                     static_cast<size_t>(bytes - retained),
                     static_cast<size_t>(retained));
        }
    }
    m_static_uploads.clear();
    m_inflight_image_uploads.clear();
}

std::size_t TextureCache::GetTrackedBytes() const {
    std::size_t total = m_transparent_pixel ? ImageAllocationBytes(*m_transparent_pixel) : 0;
    total += EnhancementBytes();
    for (const auto& [_, texture] : m_tex_map) {
        total += ImageSlotsAllocationBytes(texture.images);
    }
    for (const auto& query : m_query_texs) {
        if (! query) continue;
        total += ImageAllocationBytes(*query->image);
    }
    return total;
}

std::size_t TextureCache::GetTrackedImageCount() const {
    std::size_t total = m_transparent_pixel ? 1u : 0u;
    for (const auto& item : m_enhancements)
        if (item->result) ++total;
    for (const auto& [_, texture] : m_tex_map) {
        total += texture.images.slots.size();
    }
    for (const auto& query : m_query_texs) {
        if (query && query->image->handle) total++;
    }
    return total;
}

void TextureCache::RecGenerateMipmaps(vvk::CommandBuffer& cmd, const ImageParameters& image) const {
    VkImageMemoryBarrier barrier {
        .sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext               = nullptr,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image               = image.handle,
        .subresourceRange =
            VkImageSubresourceRange {
                .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel   = 0,
                .levelCount     = 1,
                .baseArrayLayer = 0,
                .layerCount     = 1,
            },
    };
    i32 mipWidth  = (i32)image.extent.width;
    i32 mipHeight = (i32)image.extent.height;

    // CopyPass has just written level zero; every subsequent source level is the
    // destination of the preceding blit. Publish those transfer writes when a level
    // becomes a source. The next destination has a separate write dependency: using
    // the source's TRANSFER_READ mask for its layout transition leaves the following
    // blit write unsynchronized, even though both operations execute in TRANSFER.
    for (uint i = 1; i < image.mipmap_level; i++) {
        barrier.subresourceRange.baseMipLevel = i - 1;
        barrier.oldLayout                     = i == 1 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                       : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

        barrier.newLayout     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            barrier);

        barrier.subresourceRange.baseMipLevel = i;
        barrier.oldLayout                     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.newLayout                     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcAccessMask                 = VK_ACCESS_SHADER_READ_BIT |
                                                VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask                 = VK_ACCESS_TRANSFER_WRITE_BIT;

        cmd.PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            barrier);

        VkImageBlit blit {
            .srcSubresource =
                VkImageSubresourceLayers {
                    .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel       = i - 1,
                    .baseArrayLayer = 0,
                    .layerCount     = 1,
                },
            .srcOffsets = { VkOffset3D { 0, 0, 0 }, VkOffset3D { mipWidth, mipHeight, 1 } },
            .dstOffsets = { VkOffset3D { 0, 0, 0 },
                            VkOffset3D { mipWidth > 1 ? mipWidth / 2 : 1,
                                         mipHeight > 1 ? mipHeight / 2 : 1,
                                         1 } },
        };
        blit.dstSubresource =
            VkImageSubresourceLayers {
                .aspectMask     = blit.srcSubresource.aspectMask,
                .mipLevel       = blit.srcSubresource.mipLevel + 1,
                .baseArrayLayer = 0,
                .layerCount     = 1,
            },

        cmd.BlitImage(image.handle,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      image.handle,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      blit,
                      VK_FILTER_LINEAR);

        barrier.subresourceRange.baseMipLevel = i - 1;
        barrier.oldLayout                     = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.newLayout                     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask                 = VK_ACCESS_TRANSFER_READ_BIT |
                                                VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask                 = VK_ACCESS_SHADER_READ_BIT;

        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_DEPENDENCY_BY_REGION_BIT,
                            barrier);

        if (mipWidth > 1) mipWidth /= 2;
        if (mipHeight > 1) mipHeight /= 2;
    }

    barrier.subresourceRange.baseMipLevel = image.mipmap_level - 1;
    barrier.oldLayout                     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout                     = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask                 = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask                 = VK_ACCESS_SHADER_READ_BIT;

    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        VK_DEPENDENCY_BY_REGION_BIT,
                        barrier);
}
