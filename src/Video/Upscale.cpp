#include "Video/Upscale.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "shaders/NIS_Config.h"

namespace wallpaper::video
{
namespace
{
using Kernel = std::span<const uint32_t>;
constexpr auto result_format  = VK_FORMAT_R8G8B8A8_UNORM;
constexpr auto feature_format = VK_FORMAT_R16G16B16A16_SFLOAT;
// The largest VL convolution reads fourteen maps plus MAIN. The generator
// assigns a new image only while all earlier slots are live.
constexpr size_t input_count = 15;
struct Layer {
    Kernel                            kernel;
    uint32_t                          output;
    std::array<uint32_t, input_count> inputs;
    const char*                       file {};
};
struct Network {
    std::span<const Layer> layers;
    uint32_t               maps, scale, pack_x, pack_y;
    Kernel                 direct;
    bool                   quad {};
    VkFormat               features { feature_format };
};
#include "UpscaleShaders.inc"
#include "CuNNy2.inc"
static_assert(std::size(cunny) == Upscale::CunnyDS8x32 - Upscale::CunnyVeryFast + 1);

bool read_shader(const char* file, std::vector<uint32_t>& words) {
    // A relocatable bundle supplies its mount point when it starts. Never
    // rely on the build host's staging prefix after the bundle has moved.
    const auto*          root = std::getenv("WP_CUNNY_DIR");
    const auto           path = std::string(root && *root ? root : WP_CUNNY_DIR) + '/' + file;
    std::ifstream        input(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    if (size < 20 || size % 4 || size > 16 * 1024 * 1024) return false;
    words.resize(size / 4);
    input.seekg(0);
    return input.read(reinterpret_cast<char*>(words.data()), size) && words[0] == 0x07230203;
}

bool       same(VkExtent2D a, VkExtent2D b) { return a.width == b.width && a.height == b.height; }
VkExtent2D twice(VkExtent2D s) { return { s.width * 2, s.height * 2 }; }
constexpr uint32_t nis_bytes = offsetof(NISConfig, reserved0);
static_assert(nis_bytes == 104);

// Fixed networks always reconstruct the complete frame. Project the exact
// integer decoder crop into this raster before choosing a presentation pass.
// Larger reductions keep the existing per-axis halving chain in the player.
VkRect2D resolve_region(const UpscaleSource& source, VkExtent2D size) {
    const auto [offset, extent] = source.crop;
    const auto draw             = source.draw;
    if (source.view || source.mip_levels != 1 || ! extent.width || ! extent.height ||
        offset.x < 0 || offset.y < 0 || uint64_t(offset.x) + extent.width > size.width ||
        uint64_t(offset.y) + extent.height > size.height)
        return {};
    const auto visible = twice(extent);
    if (same(visible, draw) || draw.width < extent.width || draw.height < extent.height ||
        draw.width > visible.width || draw.height > visible.height)
        return {};
    return { { offset.x * 2, offset.y * 2 }, visible };
}

constexpr VkImageSubresourceRange color { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
constexpr auto                    compute        = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto                    transfer       = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto                    read_layout    = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

void transition(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                VkImageLayout next_layout, VkPipelineStageFlags src, VkAccessFlags before,
                VkPipelineStageFlags dst, VkAccessFlags after, uint32_t level = 0,
                uint32_t levels = 1) {
    VkImageMemoryBarrier b { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    b.srcAccessMask       = before;
    b.dstAccessMask       = after;
    b.oldLayout           = old_layout;
    b.newLayout           = next_layout;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image                                       = image;
    b.subresourceRange                            = color;
    b.subresourceRange.baseMipLevel               = level;
    b.subresourceRange.levelCount                 = levels;
    vkCmdPipelineBarrier(cmd, src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
}

struct Image {
    VkImage        handle {};
    VkImageView    view {};
    VkImageView    mip_view {};
    VkDeviceMemory memory {};
    VkDeviceSize   bytes {};
    VkExtent2D     extent {};
    VkFormat       format {};

    void destroy(VkDevice device) {
        if (mip_view) vkDestroyImageView(device, mip_view, nullptr);
        vkDestroyImageView(device, view, nullptr);
        vkDestroyImage(device, handle, nullptr);
        vkFreeMemory(device, memory, nullptr);
        *this = {};
    }
};

// A band writes [first,end) in the frame. Overlapping feature rows start
// at origin and are discarded after their contribution to those pixels.
struct Band {
    int32_t origin, first, end;
    int32_t width, height, rows;
    float   stops;
};

struct Pass {
    VkDescriptorSet set {};
    VkPipeline      pipeline {};
    Image*          dst {};
};

struct Stage {
    std::vector<Pass>          passes;
    const Network*             network {};
    Kernel                     kernel {};
    Image*                     dst {};
    VkExtent2D                 content {};
    std::array<VkImageView, 3> inputs {};
};
} // namespace

struct Upscale::Impl {
    VkDevice                         device;
    VkPhysicalDeviceMemoryProperties memory {};
    VkResult                         error { VK_SUCCESS };
    uint32_t                         band_height {};
    float                            stops {};
    NISConfig                        config {};
    VkExtent2D                       target {}, output_size {};
    VkExtent2D                       size {}, content {};
    VkRect2D                         resolve {};
    uint32_t                         mip_levels { 1 };
    VkSampler                        sampler {};
    VkDescriptorPool                 pool {};
    VkDescriptorSetLayout            bindings {};
    VkPipelineLayout                 layout {};
    Image                            input, cropped, statistics, output;
    std::deque<Image>                intermediate;
    std::array<Image, 17>            scratch {};
    std::vector<Stage>               stages;

    bool succeeded(VkResult result) {
        error = result;
        return result == VK_SUCCESS;
    }

    bool allocate(Image& image, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
                  uint32_t levels = 1) {
        VkImageCreateInfo info { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType   = VK_IMAGE_TYPE_2D;
        info.extent      = { extent.width, extent.height, 1 };
        info.format      = format;
        info.mipLevels   = levels;
        info.arrayLayers = 1;
        info.samples     = VK_SAMPLE_COUNT_1_BIT;
        info.usage       = VK_IMAGE_USAGE_SAMPLED_BIT | usage;
        if (! succeeded(vkCreateImage(device, &info, nullptr, &image.handle))) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device, image.handle, &req);
        VkMemoryAllocateInfo alloc { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        alloc.allocationSize = req.size;
        error                = VK_ERROR_FEATURE_NOT_PRESENT;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                alloc.memoryTypeIndex = i;
                if (succeeded(vkAllocateMemory(device, &alloc, nullptr, &image.memory))) break;
                if (error != VK_ERROR_OUT_OF_DEVICE_MEMORY) return false;
            }
        }
        if (error != VK_SUCCESS ||
            ! succeeded(vkBindImageMemory(device, image.handle, image.memory, 0)))
            return false;
        image.bytes  = req.size;
        image.extent = extent;
        image.format = format;
        VkImageViewCreateInfo view { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image            = image.handle;
        view.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        view.format           = format;
        view.subresourceRange = color;
        // Storage descriptors address level zero only. The layer sampler
        // needs a separate view spanning the whole filtered chain.
        if (! succeeded(vkCreateImageView(device, &view, nullptr, &image.view))) return false;
        if (levels == 1) return true;
        view.subresourceRange.levelCount = levels;
        return succeeded(vkCreateImageView(device, &view, nullptr, &image.mip_view));
    }

    bool allocate_features() {
        // Plan the union of live feature slots across stages. In particular,
        // the second network may be wider but use far fewer slots than VL.
        // Reuse the same images and shrink only the working band on OOM.
        std::array<uint32_t, 17> widths {};
        uint32_t                 height = 0, pack_y = 1;
        VkFormat                 format = feature_format;
        for (const auto& stage : stages) {
            if (! stage.network) continue;
            const auto& net = *stage.network;
            format = net.features;
            height = std::max(height, stage.content.height);
            pack_y = std::max(pack_y, net.pack_y);
            for (uint32_t i = 0; i < net.maps; ++i)
                widths[i] = std::max(widths[i], stage.content.width * net.pack_x);
        }
        if (! height) return true;
        VkDeviceSize stride      = 0;
        const auto   pixel_bytes = format == result_format ? 4u : 8u;
        for (auto width : widths) stride += VkDeviceSize(width) * pixel_bytes * pack_y;
        constexpr VkDeviceSize budget = 64u * 1024 * 1024;
        const uint32_t         limit  = std::clamp<uint32_t>(uint32_t(budget / stride), 32, 512);
        for (band_height = std::min(limit, height);; band_height /= 2) {
            size_t i = 0;
            for (; i < widths.size() && widths[i]; ++i) {
                if (! allocate(scratch[i],
                               { widths[i], band_height * pack_y },
                               format,
                               VK_IMAGE_USAGE_STORAGE_BIT))
                    break;
            }
            if (i == widths.size() || ! widths[i]) return true;
            if (error != VK_ERROR_OUT_OF_DEVICE_MEMORY || band_height / 2 <= 20) return false;
            for (auto& image : scratch) image.destroy(device);
        }
    }

    bool setup(uint32_t count) {
        VkSamplerCreateInfo s { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        s.magFilter = s.minFilter = VK_FILTER_LINEAR;
        s.addressModeU = s.addressModeV = s.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (! succeeded(vkCreateSampler(device, &s, nullptr, &sampler))) return false;
        constexpr auto               sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        constexpr auto               storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        VkDescriptorSetLayoutBinding b[]     = {
            { 0, sampled, input_count, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 1, storage, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        };
        VkDescriptorSetLayoutCreateInfo set { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        set.bindingCount = 2;
        set.pBindings    = b;
        if (! succeeded(vkCreateDescriptorSetLayout(device, &set, nullptr, &bindings)))
            return false;
        VkPipelineLayoutCreateInfo pl { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pl.setLayoutCount = 1;
        pl.pSetLayouts    = &bindings;
        const VkPushConstantRange range { VK_SHADER_STAGE_COMPUTE_BIT, 0, nis_bytes };
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges    = &range;
        if (! succeeded(vkCreatePipelineLayout(device, &pl, nullptr, &layout))) return false;
        VkDescriptorPoolSize       sizes[] = { { sampled, count * uint32_t(input_count) },
                                               { storage, count } };
        VkDescriptorPoolCreateInfo dp { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dp.maxSets       = count;
        dp.poolSizeCount = 2;
        dp.pPoolSizes    = sizes;
        return succeeded(vkCreateDescriptorPool(device, &dp, nullptr, &pool));
    }

    bool build(Stage& stage, Kernel kernel, Image& dst,
               const std::array<VkImageView, input_count>& views) {
        auto& pass = stage.passes.emplace_back();
        pass.dst   = &dst;
        VkDescriptorSetAllocateInfo alloc { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        alloc.descriptorPool     = pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts        = &bindings;
        if (! succeeded(vkAllocateDescriptorSets(device, &alloc, &pass.set))) return false;
        VkDescriptorImageInfo read[input_count];
        for (size_t i = 0; i < views.size(); ++i) read[i] = { sampler, views[i], read_layout };
        VkDescriptorImageInfo write { VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet  writes[] = {
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              nullptr,
              pass.set,
              0,
              0,
              input_count,
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              read,
              nullptr,
              nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              nullptr,
              pass.set,
              1,
              0,
              1,
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              &write,
              nullptr,
              nullptr },
        };
        vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
        VkShaderModuleCreateInfo code { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        code.codeSize = kernel.size_bytes();
        code.pCode    = kernel.data();
        VkShaderModule module {};
        if (! succeeded(vkCreateShaderModule(device, &code, nullptr, &module))) return false;
        VkComputePipelineCreateInfo p { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        p.layout       = layout;
        p.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        p.stage.module = module;
        p.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        p.stage.pName  = "main";
        const auto result =
            vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &p, nullptr, &pass.pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        return succeeded(result);
    }

    void single(Kernel kernel, Image& dst, VkImageView source, VkImageView original = {},
                VkImageView stats = {}) {
        auto& stage   = stages.emplace_back();
        stage.kernel  = kernel;
        stage.dst     = &dst;
        stage.inputs  = { source, original, stats };
        stage.content = target;
    }

    // Intermediate stages form a linear chain. Only the previous output
    // must stay sampled during the next dispatch. The original image and
    // the highlight map live separately until the final composite.
    Image* temporary(VkExtent2D extent, VkFormat format, VkImageView previous) {
        for (auto& image : intermediate)
            if (image.view != previous && same(image.extent, extent) && image.format == format)
                return &image;
        auto& image = intermediate.emplace_back();
        return allocate(image, extent, format, VK_IMAGE_USAGE_STORAGE_BIT) ? &image : nullptr;
    }

    void network(const Network& model, VkExtent2D extent, VkImageView source, Image& dst,
                 VkImageView original = {}) {
        auto& stage   = stages.emplace_back();
        stage.network = &model;
        stage.content = extent;
        stage.inputs  = { source, original };
        stage.dst     = &dst;
    }

    bool build_stages() {
        uint32_t count = 0;
        for (const auto& stage : stages)
            count += stage.network ? uint32_t(stage.network->layers.size()) : 1;
        if (! allocate_features() || ! setup(count)) return false;
        std::array<VkImageView, input_count> reads;
        std::vector<uint32_t>                words;
        for (auto& stage : stages) {
            if (! stage.network) {
                reads.fill(stage.inputs[0]);
                for (size_t i = 1; i < stage.inputs.size(); i++)
                    if (stage.inputs[i]) reads[i] = stage.inputs[i];
                if (! build(stage, stage.kernel, *stage.dst, reads)) return false;
                continue;
            }
            for (const auto& layer : stage.network->layers) {
                for (size_t i = 0; i < reads.size(); i++) {
                    const auto slot = layer.inputs[i];
                    reads[i]        = slot ? scratch[slot - 1].view : stage.inputs[0];
                }
                Image& dst    = layer.output ? scratch[layer.output - 1] : *stage.dst;
                auto   kernel = layer.kernel;
                if (layer.file) {
                    if (! read_shader(layer.file, words))
                        return succeeded(VK_ERROR_INITIALIZATION_FAILED);
                    kernel = words;
                }
                if (! layer.output && stage.inputs[1]) {
                    // Direct Anime4K outputs need the original alpha and the
                    // highlight limit in addition to MAIN and up to three maps.
                    reads[4] = stage.inputs[1];
                    reads[5] = statistics.view;
                    kernel   = stage.network->direct;
                }
                if (! build(stage, kernel, dst, reads)) return false;
            }
        }
        return true;
    }

    bool anime(int mode, VkImageView source, VkImageView original) {
        // These are the Linux Fast and HQ shader chains. The optional second
        // restoration in A+A precedes AutoDownscalePre. B+B and C+A restore
        // after that resize. A second upscale runs only if still magnified.
        const bool hq      = (mode - AFast) % 2 != 0;
        const bool a       = mode == AFast || mode == AHQ || mode == AAFast || mode == AAHQ;
        const bool b       = mode == BFast || mode == BHQ || mode == BBFast || mode == BBHQ;
        const bool repeat  = mode >= AAFast;
        const bool enlarge = ! same(content, target);
        if (! allocate(statistics, content, feature_format, VK_IMAGE_USAGE_STORAGE_BIT))
            return false;
        single(highlights, statistics, source);
        auto extent = content;
        auto apply  = [&](const Network& model, bool final = false) {
            const auto next = model.scale == 2 ? twice(extent) : extent;
            // At exact multiples, apply the highlight limit in the final
            // depth-to-space pass. A 4K RGBA16F temporary costs 63 MiB.
            const bool direct = final && same(next, target) && same(size, content);
            auto*      dst    = direct ? &output : temporary(next, feature_format, source);
            if (! dst) return false;
            network(model, extent, source, *dst, direct ? original : VK_NULL_HANDLE);
            source = dst->view;
            extent = next;
            return true;
        };
        if (a && ! apply(hq ? restoreVL : restoreM)) return false;
        if (b && ! apply(hq ? softVL : softM)) return false;
        if (enlarge) {
            const auto& first = (a || b) ? (hq ? upVL : upM) : (hq ? denoiseVL : denoiseM);
            if (! apply(first, ! repeat)) return false;
        }
        if (repeat && a && ! apply(hq ? restoreM : restoreS)) return false;
        const bool       second = target.width > extent.width && target.height > extent.height;
        const VkExtent2D pre = second ? VkExtent2D { target.width / 2, target.height / 2 } : target;
        // With no further CNN the final clamp samples directly at the
        // requested size, avoiding an extra half-float allocation.
        if ((second || (repeat && ! a)) && ! same(extent, pre)) {
            auto* dst = temporary(pre, feature_format, source);
            if (! dst) return false;
            single(resize, *dst, source);
            source = dst->view;
            extent = pre;
        }
        if (repeat && ! a && ! apply(b ? (hq ? softM : softS) : (hq ? restoreM : restoreS)))
            return false;
        if (second && ! apply(hq ? upM : upS, true)) return false;
        if (source != output.view)
            single(clampHighlights, output, source, original, statistics.view);
        return true;
    }

    void generate_mips(VkCommandBuffer cmd) const {
        // Level zero is already a transfer source. Build each smaller level
        // from the previous one, then publish the complete chain in one
        // barrier. The upload path leaves the result available for readback.
        constexpr auto src   = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        constexpr auto dst   = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        const auto     image = output.handle;
        transition(cmd,
                   image,
                   VK_IMAGE_LAYOUT_UNDEFINED,
                   dst,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                   0,
                   transfer,
                   VK_ACCESS_TRANSFER_WRITE_BIT,
                   1,
                   mip_levels - 1);
        VkOffset3D extent { int32_t(output_size.width), int32_t(output_size.height), 1 };
        for (uint32_t level = 1; level < mip_levels; ++level) {
            VkImageBlit blit {};
            blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1 };
            blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1 };
            blit.srcOffsets[1]  = extent;
            extent.x            = std::max(1, extent.x / 2);
            extent.y            = std::max(1, extent.y / 2);
            blit.dstOffsets[1]  = extent;
            vkCmdBlitImage(cmd, image, src, image, dst, 1, &blit, VK_FILTER_LINEAR);
            transition(cmd,
                       image,
                       dst,
                       src,
                       transfer,
                       VK_ACCESS_TRANSFER_WRITE_BIT,
                       transfer,
                       VK_ACCESS_TRANSFER_READ_BIT,
                       level);
        }
        if (! input.handle)
            transition(cmd,
                       image,
                       src,
                       read_layout,
                       transfer,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                       VK_ACCESS_SHADER_READ_BIT,
                       0,
                       mip_levels);
    }

    bool initialize(int mode, VkFormat format, VkImageView source) {
        if (! source) {
            if (! allocate(input, size, format, VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return false;
            source = input.view;
        }
        VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT;
        if (input.handle || mip_levels > 1) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (mip_levels > 1) usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (! allocate(output, output_size, result_format, usage, mip_levels)) return false;

        // Keep atlas padding away from all neighborhoods, including gathers
        // and shared-memory tiles. Republish it unchanged from the original
        // texture so existing UV bounds and linearly sampled alpha survive.
        const auto original = source;
        const bool padded   = ! same(size, content);
        if (padded) {
            if (! allocate(cropped, content, result_format, VK_IMAGE_USAGE_STORAGE_BIT))
                return false;
            single(crop, cropped, source);
            source = cropped.view;
        }
        if (mode <= CAHQ) return anime(mode, source, original) && build_stages();

        auto* dst = padded || resolve.extent.width ? temporary(target, result_format, source)
                                                   : &output;
        if (! dst) return false;
        if (mode >= CunnyVeryFast) {
            network(cunny[mode - CunnyVeryFast], content, source, *dst);
        } else if (mode <= C4F32) {
            const auto& model = mode == C4F16 ? artC4F16 : mode == C4F16DS ? artC4F16_DS : artC4F32;
            network(model, content, source, *dst);
        } else if (mode <= Rcas02) {
            if (mode == Easu)
                single(easu, *dst, source);
            else {
                auto* intermediate_rgb = temporary(target, result_format, dst->view);
                if (! intermediate_rgb) return false;
                stops = mode == Rcas10 ? 1.f : mode == Rcas05 ? .5f : .2f;
                single(easu, *intermediate_rgb, source);
                single(rcas, *dst, intermediate_rgb->view);
            }
        } else {
            constexpr float sharpness[] = { 0.f, .2f, .5f, .8f };
            if (! NVScalerUpdateConfig(config,
                                       sharpness[mode - Nis0],
                                       0,
                                       0,
                                       content.width,
                                       content.height,
                                       content.width,
                                       content.height,
                                       0,
                                       0,
                                       target.width,
                                       target.height,
                                       target.width,
                                       target.height))
                return succeeded(VK_ERROR_FEATURE_NOT_PRESENT);
            single(nis, *dst, source);
        }
        if (padded) single(publish, output, dst->view, original);
        if (resolve.extent.width) {
            // The six-tap kernel covers a radius of three texels. Its tile
            // also needs all eight output rows to fit in sixteen input rows.
            const bool small = resolve.extent.width * 2 <= output_size.width * 3 &&
                               resolve.extent.height * 3 <= output_size.height * 4;
            single(small ? Kernel(resolve6) : Kernel(resolve8), output, dst->view);
        }
        return build_stages();
    }
};

Upscale::Upscale(VkDevice device): impl_(std::make_unique<Impl>()) { impl_->device = device; }
Upscale::~Upscale() {
    ReleaseScratch();
    impl_->output.destroy(impl_->device);
}

void Upscale::ReleaseScratch() {
    auto& r = *impl_;
    for (auto& stage : r.stages)
        for (auto& pass : stage.passes) vkDestroyPipeline(r.device, pass.pipeline, nullptr);
    r.stages.clear();
    vkDestroyDescriptorPool(r.device, r.pool, nullptr);
    vkDestroyPipelineLayout(r.device, r.layout, nullptr);
    vkDestroyDescriptorSetLayout(r.device, r.bindings, nullptr);
    vkDestroySampler(r.device, r.sampler, nullptr);
    r.pool     = {};
    r.layout   = {};
    r.bindings = {};
    r.sampler  = {};
    for (auto& image : r.scratch) image.destroy(r.device);
    for (auto& image : r.intermediate) image.destroy(r.device);
    r.intermediate.clear();
    r.statistics.destroy(r.device);
    r.cropped.destroy(r.device);
    r.input.destroy(r.device);
}

VkExtent2D Upscale::Target(int mode, VkExtent2D content, double dw, double dh) {
    const auto [w, h] = content;
    if (mode <= Off || mode > LastMode || ! w || ! h || ! std::isfinite(dw) ||
        ! std::isfinite(dh) || dw <= 0 || dh <= 0)
        return content;
    const auto x2 = twice(content);
    if (Fixed2x(mode)) return x2;
    auto fit = [](uint32_t n, double draw) {
        return uint32_t(std::round(std::clamp(draw, double(n), 2.0 * n)));
    };
    // Spatial filters accept 1x on either axis. Leave any final reduction
    // to the compositor so the selected filter still runs at native size.
    if (mode >= Easu) return { fit(w, dw), fit(h, dh) };
    // Only the upstream Anime4K upscale passes have this WHEN condition.
    auto anime_upscale = [=](VkExtent2D s) {
        return dw > 1.2 * s.width && dh > 1.2 * s.height;
    };
    if (! anime_upscale(content)) return content;
    // AutoDownscalePre_x2 and _x4 use the original size for both tests.
    // Round the half-size raster before the final depth-to-space pass.
    if (dw < 2.0 * w && dh < 2.0 * h) return { fit(w, dw), fit(h, dh) };
    if (! anime_upscale(x2)) return x2;
    if (dw < 4.0 * w && dh < 4.0 * h) return twice({ fit(w, dw / 2), fit(h, dh / 2) });
    return twice(x2);
}

std::shared_ptr<Upscale> Upscale::Create(VkPhysicalDevice gpu, VkDevice device, uint32_t family,
                                         int mode, bool enlarge, VkExtent2D size, VkFormat format,
                                         VkResult& status, UpscaleSource source) {
    status            = VK_ERROR_FEATURE_NOT_PRESENT;
    const auto [w, h] = size;
    if (! w || ! h || mode <= Off || mode > LastMode || (! enlarge && ! RunsAtNativeSize(mode)))
        return {};
    auto content = source.content;
    if (! content.width && ! content.height) content = size;
    if (! content.width || ! content.height || content.width > w || content.height > h) return {};
    if (! source.mip_levels || source.mip_levels > std::bit_width(std::max(w, h))) return {};
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> queues(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, queues.data());
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    const auto limit = props.limits.maxImageDimension2D;
    if (family >= count || ! (queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT) ||
        std::max(w, h) > limit)
        return {};

    VkExtent2D target = content;
    if (enlarge) {
        const auto x2 = twice(content);
        target        = source.target;
        if (! target.width && ! target.height) target = x2;
        if (target.width < content.width || target.height < content.height || same(target, content))
            return {};
        if (mode <= CAHQ) {
            if (target.width == content.width || target.height == content.height) return {};
            // A second CNN always doubles an integral intermediate size.
            if (target.width > x2.width || target.height > x2.height) {
                if (target.width <= x2.width || target.height <= x2.height || target.width % 2 ||
                    target.height % 2 || target.width > 2 * x2.width ||
                    target.height > 2 * x2.height)
                    return {};
            }
        } else if (Fixed2x(mode)) {
            if (! same(target, x2)) return {};
        } else if (target.width > x2.width || target.height > x2.height)
            return {};
        if (mode <= C4F32 && std::max(x2.width, x2.height) > limit) return {};
    }
    // Preserve the authored UV rectangle when the asset has storage padding.
    auto padded = [](uint32_t size, uint32_t content, uint32_t target) {
        return uint32_t((uint64_t(size) * target + content / 2) / content);
    };
    const VkExtent2D output_size { padded(w, content.width, target.width),
                                   padded(h, content.height, target.height) };
    if (std::max(output_size.width, output_size.height) > limit) return {};

    auto supports = [&](VkFormat fmt, VkFormatFeatureFlags required) {
        VkFormatProperties f;
        vkGetPhysicalDeviceFormatProperties(gpu, fmt, &f);
        return (f.optimalTilingFeatures & required) == required;
    };
    constexpr auto linear =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    constexpr auto       rw              = linear | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    VkFormatFeatureFlags output_features = rw;
    if (! source.view || source.mip_levels > 1) output_features |= VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    if (source.mip_levels > 1) output_features |= VK_FORMAT_FEATURE_BLIT_DST_BIT;
    const bool float_features = mode <= C4F32 || mode >= CunnyDSFaster;
    if (! supports(format, linear | (source.view ? 0 : VK_FORMAT_FEATURE_TRANSFER_DST_BIT)) ||
        (float_features && ! supports(feature_format, rw)) ||
        ! supports(result_format, output_features))
        return {};

    auto create = [&](VkRect2D region) -> std::shared_ptr<Upscale> {
        auto  result = std::shared_ptr<Upscale>(new Upscale(device));
        auto& r      = *result->impl_;
        vkGetPhysicalDeviceMemoryProperties(gpu, &r.memory);
        r.size        = size;
        r.content     = content;
        r.target      = target;
        r.output_size = region.extent.width ? source.draw : output_size;
        r.resolve     = region;
        r.mip_levels  = source.mip_levels;
        if (! r.initialize(mode, format, source.view)) {
            status = r.error;
            return {};
        }
        status = VK_SUCCESS;
        return result;
    };
    if (Fixed2x(mode) && same(size, content)) {
        const auto region = resolve_region(source, size);
        if (region.extent.width) {
            auto result = create(region);
            if (result || status == VK_ERROR_DEVICE_LOST) return result;
            // Discard the failed allocation or pipeline before retrying the
            // same model with its original output and the player's blit.
        }
    }
    return create({});
}

VkImage Upscale::BeginUpload(VkCommandBuffer cmd) {
    transition(cmd,
               impl_->input.handle,
               VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               compute,
               0,
               transfer,
               VK_ACCESS_TRANSFER_WRITE_BIT);
    return impl_->input.handle;
}

void Upscale::Record(VkCommandBuffer cmd) {
    auto& r = *impl_;
    if (r.input.handle) {
        transition(cmd,
                   r.input.handle,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   read_layout,
                   transfer,
                   VK_ACCESS_TRANSFER_WRITE_BIT,
                   compute,
                   VK_ACCESS_SHADER_READ_BIT);
    } else {
        // The scene upload already transitioned the source for drawing.
        // Extend visibility to this compute reader without a second layout change.
        VkMemoryBarrier ready { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd, transfer, compute, 0, 1, &ready, 0, nullptr, 0, nullptr);
    }
    for (const auto& stage : r.stages) {
        const auto* dst  = stage.dst;
        const bool  last = dst == &r.output;
        const bool  blit = last && (r.input.handle || r.mip_levels > 1);
        // Transition the full-frame destination once. Discarding it between
        // bands would also discard rows already written by this stage.
        transition(cmd,
                   dst->handle,
                   VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_GENERAL,
                   last ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : compute,
                   0,
                   compute,
                   VK_ACCESS_SHADER_WRITE_BIT);
        // Each 3x3 convolution expands the receptive field by one row.
        // Both CuNNy families fuse the last convolution with the 2x2 subpixel output.
        // Keep edge bands against the frame for identical clamped neighbors.
        const bool quad   = stage.network && stage.network->quad;
        const auto halo   = quad ? uint32_t(stage.network->layers.size()) : 8u;
        const auto [w, h] = stage.content;
        const auto core   = stage.network && h > r.band_height ? r.band_height - 2 * halo : h;
        const auto bands  = (h + core - 1) / core;
        const auto rows   = (h + bands - 1) / bands;
        const auto height = bands == 1 ? h : rows + 2 * halo;
        const bool scaler = stage.kernel.data() == nis;
        for (uint32_t first = 0; first < h; first += rows) {
            const auto origin = std::min(first > halo ? first - halo : 0, h - height);
            const auto end    = std::min(first + rows, h);
            const Band band { int32_t(origin), int32_t(first),  int32_t(end), int32_t(w),
                              int32_t(h),      int32_t(height), r.stops };
            if (last && r.resolve.extent.width)
                vkCmdPushConstants(
                    cmd, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(r.resolve), &r.resolve);
            else if (scaler)
                vkCmdPushConstants(
                    cmd, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, nis_bytes, &r.config);
            else
                vkCmdPushConstants(
                    cmd, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(band), &band);
            for (const auto& pass : stage.passes) {
                const bool finish = pass.dst == dst;
                if (! finish)
                    transition(cmd,
                               pass.dst->handle,
                               VK_IMAGE_LAYOUT_UNDEFINED,
                               VK_IMAGE_LAYOUT_GENERAL,
                               compute,
                               0,
                               compute,
                               VK_ACCESS_SHADER_WRITE_BIT);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
                vkCmdBindDescriptorSets(
                    cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout, 0, 1, &pass.set, 0, nullptr);
                const auto x = finish && ! quad ? dst->extent.width : w;
                const auto y = ! finish        ? height
                               : quad          ? end - first
                               : stage.network ? (end - first) * stage.network->scale
                                               : dst->extent.height;
                if (scaler)
                    vkCmdDispatch(cmd, (x + 31) / 32, (y + 11) / 12, 1);
                else
                    vkCmdDispatch(cmd, (x + 7) / 8, (y + 7) / 8, 1);
                if (! finish)
                    transition(cmd,
                               pass.dst->handle,
                               VK_IMAGE_LAYOUT_GENERAL,
                               read_layout,
                               compute,
                               VK_ACCESS_SHADER_WRITE_BIT,
                               compute,
                               VK_ACCESS_SHADER_READ_BIT);
            }
        }
        transition(cmd,
                   dst->handle,
                   VK_IMAGE_LAYOUT_GENERAL,
                   blit ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : read_layout,
                   compute,
                   VK_ACCESS_SHADER_WRITE_BIT,
                   blit ? transfer : (last ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT : compute),
                   blit ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT);
    }

    if (r.mip_levels > 1) r.generate_mips(cmd);
}

VkDeviceSize Upscale::Bytes() const {
    auto bytes =
        impl_->input.bytes + impl_->cropped.bytes + impl_->statistics.bytes + impl_->output.bytes;
    for (auto& image : impl_->intermediate) bytes += image.bytes;
    for (auto& image : impl_->scratch) bytes += image.bytes;
    return bytes;
}
VkImage     Upscale::Output() const { return impl_->output.handle; }
VkImageView Upscale::View() const {
    return impl_->output.mip_view ? impl_->output.mip_view : impl_->output.view;
}
VkExtent2D Upscale::Extent() const { return impl_->output_size; }
bool       Upscale::Enlarged() const { return ! same(impl_->target, impl_->content); }
bool       Upscale::Resolved() const { return impl_->resolve.extent.width != 0; }
} // namespace wallpaper::video
