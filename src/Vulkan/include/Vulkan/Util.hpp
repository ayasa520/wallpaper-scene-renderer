#pragma once
#include "Instance.hpp"
#include "Parameters.hpp"

#include "vvk/vma_wrapper.hpp"

#include "vk_mem_alloc.h"

namespace wallpaper
{
namespace vulkan
{

inline bool CreateStagingBuffer(VmaAllocator allocator, std::size_t size,
                                VmaBufferParameters& buffer) {
    VkBufferCreateInfo ci {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .size  = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    };
    buffer.req_size = ci.size;

    // Keep the original host-visible, coherent memory contract. VMA owns
    // the persistent mapping, so writes before submission need no explicit
    // flush and releasing the allocation also releases its mapping.
    const VmaAllocationCreateInfo vma_info {
        .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT,
        .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    };
    VVK_CHECK_BOOL_RE(vvk::CreateBuffer(allocator, ci, vma_info, buffer.handle));
    return true;
}
} // namespace vulkan
} // namespace wallpaper
