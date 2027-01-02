#pragma once
#include "Instance.hpp"
#include "Parameters.hpp"

#include "vvk/vma_wrapper.hpp"

#include "vk_mem_alloc.h"

namespace wallpaper
{
namespace vulkan
{

inline VkBufferCreateInfo StagingBufferInfo(std::size_t size) {
    return VkBufferCreateInfo {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size  = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    };
}

// VMA owns the persistent mapping. Coherent writes need no explicit flush.
inline constexpr VmaAllocationCreateInfo kStagingAllocation {
    .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT,
    .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
};

inline bool CreateStagingBuffer(VmaAllocator allocator, std::size_t size,
                                VmaBufferParameters& buffer, VmaAllocationCreateFlags flags = 0,
                                VmaPool pool = nullptr) {
    const auto ci = StagingBufferInfo(size);
    buffer.req_size = ci.size;
    auto info = kStagingAllocation;
    info.flags |= flags;
    info.pool = pool;
    auto result = vvk::CreateBuffer(allocator, ci, info, buffer.handle);
    // The default allocator may still have room in an existing block if
    // making a separate allocation would exceed a device or memory limit.
    if ((pool || flags) && (result == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                            result == VK_ERROR_OUT_OF_HOST_MEMORY ||
                            result == VK_ERROR_TOO_MANY_OBJECTS)) {
        result = vvk::CreateBuffer(allocator, ci, kStagingAllocation, buffer.handle);
    }
    VVK_CHECK_BOOL_RE(result);
    return true;
}
} // namespace vulkan
} // namespace wallpaper
