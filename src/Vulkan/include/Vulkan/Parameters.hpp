#pragma once

#include "Instance.hpp"
#include "Swapchain/ExSwapchain.hpp"
#include "Core/NoCopyMove.hpp"
#include "vk_mem_alloc.h"
#include "vvk/vma_wrapper.hpp"

#include <memory>
#include <utility>

namespace wallpaper
{
namespace video { class Upscale; }
namespace vulkan
{

struct TextureEnhancement;

struct QueueParameters {
    vvk::Queue handle;
    uint32_t   family_index;
};

struct VmaBufferParameters {
    vvk::VmaBuffer handle;
    std::size_t    req_size {};

    uint8_t* mappedData() const {
        return static_cast<uint8_t*>(handle.AllocationInfo().pMappedData);
    }
};

struct BufferParameters {
    VkBuffer    handle;
    std::size_t req_size;
    BufferParameters()  = default;
    ~BufferParameters() = default;
    BufferParameters(const VmaBufferParameters& o) noexcept
        : handle(*o.handle), req_size(o.req_size) {}
};

struct VmaImageParameters : NoCopy {
    vvk::VmaImage  handle;
    vvk::ImageView view;
    vvk::Sampler   sampler;
    vvk::Sampler   raw_depth_sampler;
    VkExtent3D     extent;
    uint           mipmap_level { 1 };
    uint           samples { 1 };

    VmaImageParameters();
    ~VmaImageParameters();
    VmaImageParameters(VmaImageParameters&& o) noexcept;
    VmaImageParameters& operator=(VmaImageParameters&& o) noexcept;
};

struct ExImageParameters : NoCopy {
    vvk::DeviceMemory    mem {};
    VkMemoryRequirements mem_reqs {};

    vvk::Image handle;
    VkExtent3D extent;
    VkFormat   format { VK_FORMAT_R8G8B8A8_UNORM };
    VkImageUsageFlags usage {};
    int        fd { -1 };
    ExternalFrameHandleType          handle_type { ExternalFrameHandleType::NONE };
    uint32_t                         drm_fourcc { 0 };
    uint64_t                         drm_modifier { ExHandle::INVALID_DRM_MODIFIER };
    uint32_t                         n_planes { 0 };
    bool                             premultiplied { false };
    std::array<ExPlane, ExHandle::MAX_PLANES> planes {};

    ExImageParameters();
    ~ExImageParameters();
    ExImageParameters(ExImageParameters&& o) noexcept;
    ExImageParameters& operator=(ExImageParameters&& o) noexcept;
};

struct ImageParameters {
    VkImage     handle {};
    VkImageView view {};
    VkSampler   sampler {};
    VkExtent3D  extent {};
    uint        mipmap_level { 1 };
    uint        samples { 1 };

    // These describe the actual retained target allocation returned by the cache. They travel
    // with copied pass bindings, so structural traces can distinguish a reconstructed target
    // from a stale consumer of its prior allocation without exposing process-specific handles.
    uint64_t allocation_revision { 0 };
    uint64_t allocation_generation { 0 };

    // Prepared passes retain a target allocation independently of its transient lookup name.
    // The final-reader handoff permits reuse within the graph; it does not end the lifetime of
    // copied descriptors/framebuffers that will execute that graph again. Imported and external
    // images continue to have their own owners and leave this target-specific reference empty.
    std::shared_ptr<const VmaImageParameters> allocation_owner;

    // Retain the decision as long as a prepared pass binds the color input.
    // The original logical extent remains available to material uniforms.
    std::shared_ptr<TextureEnhancement> upscale;
    // Physical content bounds for the primary color sampler. A zero extent
    // keeps ordinary sampling, including after a failed upscale allocation.
    VkExtent2D upscaled_content {};

    ImageParameters()  = default;
    ImageParameters(const VmaImageParameters& o) noexcept
        : handle(*o.handle),
          view(*o.view),
          sampler(*o.sampler),
          extent(o.extent),
          mipmap_level(o.mipmap_level),
          samples(o.samples) {}
    ImageParameters(const ExImageParameters& o) noexcept
        : handle(*o.handle), view {}, sampler {}, extent(o.extent) {}
    explicit ImageParameters(std::shared_ptr<const VmaImageParameters> image) noexcept
        : ImageParameters(*image) {
        allocation_owner = std::move(image);
    }
};

struct ImageSlots {
    VkFormat                        format { VK_FORMAT_UNDEFINED };
    std::vector<VmaImageParameters> slots;

    ImageSlots() = default;
    ImageSlots(ImageSlots&&) noexcept = default;
    ImageSlots& operator=(ImageSlots&&) noexcept = default;
};

struct ImageSlotsRef {
    std::vector<ImageParameters> slots;

    idx active { 0 };

    auto& getActive() const {
        if (active > 0 && active >= std::ssize(slots)) return slots[0];
        return slots[(usize)active];
    }
    ImageSlotsRef() = default;
    ImageSlotsRef(const ImageSlots&);
};

} // namespace vulkan
} // namespace wallpaper
