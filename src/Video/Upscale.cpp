#include "Video/Upscale.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <span>
#include <vector>

namespace wallpaper::video
{
namespace
{
using Kernel = std::span<const uint32_t>;
#include "UpscaleShaders.inc"

constexpr VkImageSubresourceRange color { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
constexpr auto                    result_format  = VK_FORMAT_R8G8B8A8_UNORM;
constexpr auto                    feature_format = VK_FORMAT_R16G16B16A16_SFLOAT;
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
    int32_t width, height;
};

struct Pass {
    VkDescriptorSet set {};
    VkPipeline      pipeline {};
    Image*          dst {};
};

struct Stage {
    std::vector<Pass> passes;
    uint32_t          scale;
};
} // namespace

struct Upscale::Impl {
    VkDevice                         device;
    VkPhysicalDeviceMemoryProperties memory {};
    VkResult                         error { VK_SUCCESS };
    uint32_t                         scale {}, rows {}, halo {}, band_height {};
    VkExtent2D                       size {}, content {};
    uint32_t                         mip_levels { 1 };
    VkSampler                        sampler {};
    VkDescriptorPool                 pool {};
    VkDescriptorSetLayout            bindings {};
    VkPipelineLayout                 layout {};
    Image                            input, restored, output;
    std::array<Image, 8>             scratch {};
    std::vector<Stage>               stages;

    bool succeeded(VkResult result) {
        error = result;
        return result == VK_SUCCESS;
    }

    bool allocate(Image& image, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage,
                  uint32_t levels = 1) {
        VkImageCreateInfo info { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent    = { extent.width, extent.height, 1 };
        info.format    = format;
        info.mipLevels                    = levels;
        info.arrayLayers                  = 1;
        info.samples                      = VK_SAMPLE_COUNT_1_BIT;
        info.usage                        = VK_IMAGE_USAGE_SAMPLED_BIT | usage;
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
        image.bytes = req.size;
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

    bool allocate_features(size_t count) {
        // Bound the working set by reusing feature maps across horizontal
        // bands and both networks. A failed device allocation can be retried
        // with fewer rows without changing the model or output dimensions.
        for (uint32_t height = std::min(content.height, 512u);; height /= 2) {
            const auto core  = height == content.height ? height : height - 2 * halo;
            const auto bands = (content.height + core - 1) / core;
            rows             = (content.height + bands - 1) / bands;
            band_height      = bands == 1 ? rows : rows + 2 * halo;
            size_t i         = 0;
            for (; i < count; ++i) {
                if (! allocate(scratch[i],
                               { content.width, band_height },
                               feature_format,
                               VK_IMAGE_USAGE_STORAGE_BIT))
                    break;
            }
            if (i == count) return true;
            if (error != VK_ERROR_OUT_OF_DEVICE_MEMORY || height / 2 <= 2 * halo) return false;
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
            { 0, sampled, 8, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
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
        const VkPushConstantRange range { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Band) };
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges    = &range;
        if (! succeeded(vkCreatePipelineLayout(device, &pl, nullptr, &layout))) return false;
        VkDescriptorPoolSize       sizes[] = { { sampled, count * 8 }, { storage, count } };
        VkDescriptorPoolCreateInfo dp { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dp.maxSets       = count;
        dp.poolSizeCount = 2;
        dp.pPoolSizes    = sizes;
        return succeeded(vkCreateDescriptorPool(device, &dp, nullptr, &pool));
    }

    bool build(Stage& stage, Kernel kernel, Image& dst, const std::array<VkImageView, 8>& views) {
        auto& pass = stage.passes.emplace_back();
        pass.dst   = &dst;
        VkDescriptorSetAllocateInfo alloc { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        alloc.descriptorPool     = pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts        = &bindings;
        if (! succeeded(vkAllocateDescriptorSets(device, &alloc, &pass.set))) return false;
        VkDescriptorImageInfo read[8];
        for (size_t i = 0; i < views.size(); ++i) read[i] = { sampler, views[i], read_layout };
        VkDescriptorImageInfo write { VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet  writes[] = {
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              nullptr,
              pass.set,
              0,
              0,
              8,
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

    bool add_stage(std::span<const Kernel> convolutions, Kernel finish, VkImageView source,
                   Image& dst, uint32_t factor, VkImageView original = VK_NULL_HANDLE) {
        auto& stage = stages.emplace_back();
        stage.scale = factor;
        // S only samples its predecessor and can ping-pong between two
        // images. Both M networks feed seven maps into a 1x1 convolution.
        const size_t maps = convolutions.size() == std::size(modelS) ? 2 : scratch.size();
        std::array<VkImageView, 8> reads;
        for (size_t i = 0; i < convolutions.size(); ++i) {
            reads.fill(source);
            if (i == 7) {
                for (size_t j = 0; j < 7; ++j) reads[j] = scratch[j].view;
            } else if (i) {
                reads[0] = scratch[(i - 1) % maps].view;
            }
            if (! build(stage, convolutions[i], scratch[i % maps], reads)) return false;
        }
        reads.fill(source);
        if (factor == 2) {
            reads[1] = scratch[(convolutions.size() - 1) % maps].view;
            // Interpolating alpha from the half-float restoration target
            // can round differently from filtering the original UNORM.
            if (original) reads[2] = original;
        } else {
            // Restore adds the RGB correction to MAIN in its final 1x1 pass.
            for (size_t j = 0; j < 7; ++j) reads[j + 1] = scratch[j].view;
        }
        return build(stage, finish, dst, reads);
    }

    void generate_mips(VkCommandBuffer cmd) const {
        // Level zero is already a transfer source. Build each smaller level
        // from the previous one, then publish the complete chain in one
        // barrier. The upload path leaves the result available for readback.
        constexpr auto src = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        constexpr auto dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        const auto image   = output.handle;
        transition(cmd, image, VK_IMAGE_LAYOUT_UNDEFINED, dst, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                   0, transfer, VK_ACCESS_TRANSFER_WRITE_BIT, 1, mip_levels - 1);
        VkOffset3D extent { int32_t(size.width * scale), int32_t(size.height * scale), 1 };
        for (uint32_t level = 1; level < mip_levels; ++level) {
            VkImageBlit blit {};
            blit.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1 };
            blit.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1 };
            blit.srcOffsets[1]  = extent;
            extent.x            = std::max(1, extent.x / 2);
            extent.y            = std::max(1, extent.y / 2);
            blit.dstOffsets[1]  = extent;
            vkCmdBlitImage(cmd, image, src, image, dst, 1, &blit, VK_FILTER_LINEAR);
            transition(cmd, image, dst, src, transfer, VK_ACCESS_TRANSFER_WRITE_BIT,
                       transfer, VK_ACCESS_TRANSFER_READ_BIT, level);
        }
        if (! input.handle)
            transition(cmd, image, src, read_layout, transfer,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT, VK_ACCESS_SHADER_READ_BIT, 0, mip_levels);
    }

    bool initialize(int mode, VkFormat format, VkImageView source) {
        const bool restore = mode >= SoftRestore;
        const bool soft    = mode == SoftRestore;
        const bool enlarge = scale == 2;
        const bool small   = mode == 1;
        halo               = small ? 4 : 7;
        if (! source) {
            if (! allocate(input, size, format, VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return false;
            source = input.view;
        }
        VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT;
        if (input.handle || mip_levels > 1) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (mip_levels > 1) usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (! allocate(output, { size.width * scale, size.height * scale }, result_format,
                       usage, mip_levels))
            return false;
        if (restore && enlarge &&
            ! allocate(restored, size, feature_format, VK_IMAGE_USAGE_STORAGE_BIT))
            return false;
        if (! allocate_features(small ? 2 : (enlarge ? 8 : 7))) return false;
        const std::span<const Kernel> up =
            small ? std::span<const Kernel>(modelS) : std::span<const Kernel>(modelM);
        if (! setup((restore ? std::size(modelSoft) + 1 : 0) + (enlarge ? up.size() + 1 : 0)))
            return false;
        if (restore) {
            const Kernel finish =
                enlarge ? (soft ? Kernel(finishSoft_rgba16f) : Kernel(finishRestore_rgba16f))
                        : (soft ? Kernel(finishSoft_rgba8) : Kernel(finishRestore_rgba8));
            if (! add_stage(soft ? modelSoft : modelRestore,
                            finish,
                            source,
                            enlarge ? restored : output,
                            1))
                return false;
            return ! enlarge || add_stage(up, shuffleRestored, restored.view, output, 2, source);
        }
        return add_stage(up, shuffle, source, output, 2);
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
    r.restored.destroy(r.device);
    r.input.destroy(r.device);
}

bool Upscale::Needed(uint32_t w, uint32_t h, double dw, double dh) {
    return w && h && dw > 1.2 * w && dh > 1.2 * h;
}

std::shared_ptr<Upscale> Upscale::Create(VkPhysicalDevice gpu, VkDevice device, uint32_t family,
                                         int mode, bool enlarge, VkExtent2D size, VkFormat format,
                                         VkResult& status, UpscaleSource source) {
    status            = VK_ERROR_FEATURE_NOT_PRESENT;
    const auto [w, h] = size;
    if (! w || ! h || mode < 1 || mode > Restore || (! enlarge && mode < SoftRestore)) return {};
    auto content = source.content;
    if (! content.width && ! content.height) content = size;
    if (! content.width || ! content.height || content.width > w || content.height > h) return {};
    const auto scale = enlarge ? 2u : 1u;
    if (! source.mip_levels || source.mip_levels > std::bit_width(std::max(w, h))) return {};
    uint32_t   count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> queues(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, queues.data());
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    if (family >= count || ! (queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT) ||
        std::max(w, h) > props.limits.maxImageDimension2D / scale)
        return {};
    auto supports = [&](VkFormat fmt, VkFormatFeatureFlags required) {
        VkFormatProperties f;
        vkGetPhysicalDeviceFormatProperties(gpu, fmt, &f);
        return (f.optimalTilingFeatures & required) == required;
    };
    constexpr auto linear =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    constexpr auto rw = linear | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    VkFormatFeatureFlags output_features = rw;
    if (! source.view || source.mip_levels > 1) output_features |= VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    if (source.mip_levels > 1) output_features |= VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if (! supports(format, linear | (source.view ? 0 : VK_FORMAT_FEATURE_TRANSFER_DST_BIT)) ||
        ! supports(feature_format, rw) || ! supports(result_format, output_features))
        return {};

    auto  result = std::shared_ptr<Upscale>(new Upscale(device));
    auto& r      = *result->impl_;
    vkGetPhysicalDeviceMemoryProperties(gpu, &r.memory);
    r.size       = size;
    r.content    = content;
    r.scale      = scale;
    r.mip_levels = source.mip_levels;
    if (! r.initialize(mode, format, source.view)) {
        status = r.error;
        return {};
    }
    status = VK_SUCCESS;
    return result;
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
        auto*      dst  = stage.passes.back().dst;
        const bool last = dst == &r.output;
        const bool blit = last && (r.input.handle || r.mip_levels > 1);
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
        for (uint32_t first = 0; first < r.content.height; first += r.rows) {
            // Each 3x3 pass expands the receptive field by one pixel. Move
            // the first/last bands against the content edge so every pass
            // clamps to the same texel as a full-frame dispatch would.
            const auto origin =
                std::min(first > r.halo ? first - r.halo : 0, r.content.height - r.band_height);
            // Only the final pass covers padding. The last band also copies
            // the rows below the card, without allocating features for them.
            const auto end = first + r.rows >= r.content.height ? r.size.height : first + r.rows;
            const Band band { int32_t(origin), int32_t(first), int32_t(end),
                              int32_t(r.content.width), int32_t(r.content.height) };
            vkCmdPushConstants(cmd, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(band), &band);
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
                const auto width  = finish ? r.size.width * stage.scale : r.content.width;
                const auto height = finish ? (end - first) * stage.scale : r.band_height;
                vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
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
    auto bytes = impl_->input.bytes + impl_->restored.bytes + impl_->output.bytes;
    for (auto& image : impl_->scratch) bytes += image.bytes;
    return bytes;
}
VkImage     Upscale::Output() const { return impl_->output.handle; }
VkImageView Upscale::View() const {
    return impl_->output.mip_view ? impl_->output.mip_view : impl_->output.view;
}
uint32_t    Upscale::Scale() const { return impl_->scale; }
} // namespace wallpaper::video
