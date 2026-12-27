#include "Video/Upscale.hpp"

#include <algorithm>
#include <array>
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
                VkPipelineStageFlags dst, VkAccessFlags after) {
    VkImageMemoryBarrier b { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
    b.srcAccessMask       = before;
    b.dstAccessMask       = after;
    b.oldLayout           = old_layout;
    b.newLayout           = next_layout;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image                                       = image;
    b.subresourceRange                            = color;
    vkCmdPipelineBarrier(cmd, src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
}

struct Image {
    VkImage        handle {};
    VkImageView    view {};
    VkDeviceMemory memory {};
    VkDeviceSize   bytes {};

    void destroy(VkDevice device) {
        vkDestroyImageView(device, view, nullptr);
        vkDestroyImage(device, handle, nullptr);
        vkFreeMemory(device, memory, nullptr);
        *this = {};
    }
};

struct Pass {
    VkDescriptorSet set {};
    VkPipeline      pipeline {};
    Image*          dst {};
};
} // namespace

struct Upscale::Impl {
    VkDevice                         device;
    VkPhysicalDeviceMemoryProperties memory {};
    VkDeviceSize                     remaining {};
    int                              mode {};
    VkExtent2D                       size {};
    VkSampler                        sampler {};
    VkDescriptorPool                 pool {};
    VkDescriptorSetLayout            bindings {};
    VkPipelineLayout                 layout {};
    Image                            input, output;
    std::array<Image, 8>             scratch {};
    std::vector<Pass>                passes;

    bool allocate(Image& image, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage) {
        VkImageCreateInfo info { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent    = { extent.width, extent.height, 1 };
        info.format    = format;
        info.mipLevels = info.arrayLayers = 1;
        info.samples                      = VK_SAMPLE_COUNT_1_BIT;
        info.usage                        = VK_IMAGE_USAGE_SAMPLED_BIT | usage;
        if (vkCreateImage(device, &info, nullptr, &image.handle) != VK_SUCCESS) return false;
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(device, image.handle, &req);
        if (req.size > remaining) return false;
        VkMemoryAllocateInfo alloc { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        alloc.allocationSize = req.size;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                alloc.memoryTypeIndex = i;
                if (vkAllocateMemory(device, &alloc, nullptr, &image.memory) == VK_SUCCESS) break;
            }
        }
        if (! image.memory ||
            vkBindImageMemory(device, image.handle, image.memory, 0) != VK_SUCCESS)
            return false;
        remaining -= req.size;
        image.bytes = req.size;
        VkImageViewCreateInfo view { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
        view.image            = image.handle;
        view.viewType         = VK_IMAGE_VIEW_TYPE_2D;
        view.format           = format;
        view.subresourceRange = color;
        return vkCreateImageView(device, &view, nullptr, &image.view) == VK_SUCCESS;
    }

    bool setup(uint32_t count) {
        VkSamplerCreateInfo s { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
        s.magFilter = s.minFilter = VK_FILTER_LINEAR;
        s.addressModeU = s.addressModeV = s.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(device, &s, nullptr, &sampler) != VK_SUCCESS) return false;
        constexpr auto               sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        constexpr auto               storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        VkDescriptorSetLayoutBinding b[]     = {
            { 0, sampled, 7, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
            { 1, storage, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        };
        VkDescriptorSetLayoutCreateInfo set { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        set.bindingCount = 2;
        set.pBindings    = b;
        if (vkCreateDescriptorSetLayout(device, &set, nullptr, &bindings) != VK_SUCCESS)
            return false;
        VkPipelineLayoutCreateInfo pl { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pl.setLayoutCount = 1;
        pl.pSetLayouts    = &bindings;
        if (vkCreatePipelineLayout(device, &pl, nullptr, &layout) != VK_SUCCESS) return false;
        VkDescriptorPoolSize       sizes[] = { { sampled, count * 7 }, { storage, count } };
        VkDescriptorPoolCreateInfo dp { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dp.maxSets       = count;
        dp.poolSizeCount = 2;
        dp.pPoolSizes    = sizes;
        return vkCreateDescriptorPool(device, &dp, nullptr, &pool) == VK_SUCCESS;
    }

    bool build(Kernel kernel, Image& dst, const std::array<VkImageView, 7>& views) {
        auto& pass = passes.emplace_back();
        pass.dst   = &dst;
        VkDescriptorSetAllocateInfo alloc { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        alloc.descriptorPool     = pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts        = &bindings;
        if (vkAllocateDescriptorSets(device, &alloc, &pass.set) != VK_SUCCESS) return false;
        VkDescriptorImageInfo read[7];
        for (size_t i = 0; i < views.size(); ++i) read[i] = { sampler, views[i], read_layout };
        VkDescriptorImageInfo write { VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet  writes[] = {
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
              nullptr,
              pass.set,
              0,
              0,
              7,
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
        if (vkCreateShaderModule(device, &code, nullptr, &module) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo p { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        p.layout       = layout;
        p.stage.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        p.stage.module = module;
        p.stage.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
        p.stage.pName  = "main";
        const auto result =
            vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &p, nullptr, &pass.pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        return result == VK_SUCCESS;
    }
};

Upscale::Upscale(VkDevice device): impl_(std::make_unique<Impl>()) { impl_->device = device; }
Upscale::~Upscale() {
    ReleaseScratch();
    impl_->output.destroy(impl_->device);
}

void Upscale::ReleaseScratch() {
    auto& r = *impl_;
    for (auto& pass : r.passes) vkDestroyPipeline(r.device, pass.pipeline, nullptr);
    r.passes.clear();
    vkDestroyDescriptorPool(r.device, r.pool, nullptr);
    vkDestroyPipelineLayout(r.device, r.layout, nullptr);
    vkDestroyDescriptorSetLayout(r.device, r.bindings, nullptr);
    vkDestroySampler(r.device, r.sampler, nullptr);
    r.pool     = {};
    r.layout   = {};
    r.bindings = {};
    r.sampler  = {};
    for (auto& image : r.scratch) image.destroy(r.device);
    r.input.destroy(r.device);
}

bool Upscale::Needed(uint32_t w, uint32_t h, double dw, double dh) {
    return w && h && dw > 1.2 * w && dh > 1.2 * h;
}

std::shared_ptr<Upscale> Upscale::Create(VkPhysicalDevice gpu, VkDevice device, uint32_t family,
                                         int mode, VkExtent2D size, VkFormat format,
                                         VkImageView source, VkDeviceSize budget) {
    const auto [w, h] = size;
    if (! w || ! h || mode < 1 || mode > 2 || uint64_t(w) * h > budget / 32) return {};
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> queues(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, queues.data());
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    if (family >= count || ! (queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT) ||
        std::max(w, h) > props.limits.maxImageDimension2D / 2)
        return {};
    auto supports = [&](VkFormat fmt, VkFormatFeatureFlags required) {
        VkFormatProperties f;
        vkGetPhysicalDeviceFormatProperties(gpu, fmt, &f);
        return (f.optimalTilingFeatures & required) == required;
    };
    constexpr auto linear =
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    constexpr auto rw = linear | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if (! supports(format, linear | (source ? 0 : VK_FORMAT_FEATURE_TRANSFER_DST_BIT)) ||
        ! supports(feature_format, rw) ||
        ! supports(result_format, rw | (source ? 0 : VK_FORMAT_FEATURE_BLIT_SRC_BIT)))
        return {};

    auto  result = std::shared_ptr<Upscale>(new Upscale(device));
    auto& r      = *result->impl_;
    vkGetPhysicalDeviceMemoryProperties(gpu, &r.memory);
    r.remaining = budget;
    r.mode      = mode;
    r.size      = size;
    if (! source) {
        if (! r.allocate(r.input, size, format, VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return {};
        source = r.input.view;
    }
    if (! r.allocate(r.output,
                     { w * 2, h * 2 },
                     result_format,
                     VK_IMAGE_USAGE_STORAGE_BIT |
                         (r.input.handle ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0)))
        return {};
    // S only reads its predecessor. M keeps all seven feature maps live
    // for the final 1x1 convolution, so those images cannot alias.
    const size_t maps = mode == 1 ? 2 : 8;
    for (size_t i = 0; i < maps; ++i)
        if (! r.allocate(r.scratch[i], size, feature_format, VK_IMAGE_USAGE_STORAGE_BIT)) return {};
    std::span<const Kernel> kernels =
        mode == 1 ? std::span<const Kernel>(modelS) : std::span<const Kernel>(modelM);
    if (! r.setup(kernels.size())) return {};
    std::array<VkImageView, 7> reads;
    for (size_t i = 0; i < kernels.size(); ++i) {
        const bool last = i + 1 == kernels.size();
        reads.fill(source);
        if (last)
            reads[1] = r.scratch[(i - 1) % maps].view;
        else if (i == 7) {
            for (size_t j = 0; j < reads.size(); ++j) reads[j] = r.scratch[j].view;
        } else if (i)
            reads[0] = r.scratch[(i - 1) % maps].view;
        if (! r.build(kernels[i], last ? r.output : r.scratch[i % maps], reads)) return {};
    }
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
    for (const auto& pass : r.passes) {
        const bool last  = pass.dst == &r.output;
        const bool blit  = last && r.input.handle;
        const auto scale = last ? 2u : 1u;
        // Submissions share these images. Discard pixels only once earlier
        // readers (including a previous frame's blit or draw) have finished.
        transition(cmd,
                   pass.dst->handle,
                   VK_IMAGE_LAYOUT_UNDEFINED,
                   VK_IMAGE_LAYOUT_GENERAL,
                   last ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : compute,
                   0,
                   compute,
                   VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
        vkCmdBindDescriptorSets(
            cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout, 0, 1, &pass.set, 0, nullptr);
        vkCmdDispatch(cmd, (scale * r.size.width + 7) / 8, (scale * r.size.height + 7) / 8, 1);
        transition(cmd,
                   pass.dst->handle,
                   VK_IMAGE_LAYOUT_GENERAL,
                   blit ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : read_layout,
                   compute,
                   VK_ACCESS_SHADER_WRITE_BIT,
                   blit ? transfer : (last ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT : compute),
                   blit ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT);
    }
}

VkDeviceSize Upscale::Bytes() const {
    auto bytes = impl_->input.bytes + impl_->output.bytes;
    for (auto& image : impl_->scratch) bytes += image.bytes;
    return bytes;
}
VkImage     Upscale::Output() const { return impl_->output.handle; }
VkImageView Upscale::View() const { return impl_->output.view; }
int         Upscale::Mode() const { return impl_->mode; }
} // namespace wallpaper::video
