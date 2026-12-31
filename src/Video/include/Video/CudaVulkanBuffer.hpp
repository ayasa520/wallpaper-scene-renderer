#pragma once

#include "Video/CudaFrame.hpp"

#include <vulkan/vulkan.h>

#include <memory>

namespace wallpaper::video {

// The scene renderer loads Vulkan dynamically. The video worker links
// the core entry points and resolves extensions on its device.
struct CudaBufferApi {
    PFN_vkCreateBuffer create_buffer;
    PFN_vkDestroyBuffer destroy_buffer;
    PFN_vkGetBufferMemoryRequirements2 get_requirements;
    PFN_vkAllocateMemory allocate_memory;
    PFN_vkFreeMemory free_memory;
    PFN_vkBindBufferMemory bind_memory;
    PFN_vkGetMemoryFdKHR get_memory_fd;
};

// The mapped CUDA address and the Vulkan source buffer describe the same
// allocation. The caller drains outstanding copies before replacing it.
class CudaVulkanBuffer {
public:
    static std::unique_ptr<CudaVulkanBuffer> Create(
        const CudaFrame& frame, VkDeviceSize size, VkDevice device,
        const VkPhysicalDeviceMemoryProperties& properties, const CudaBufferApi& api,
        VkResult* status = nullptr);

    CudaVulkanBuffer() = default;
    ~CudaVulkanBuffer();
    CudaVulkanBuffer(const CudaVulkanBuffer&) = delete;
    CudaVulkanBuffer& operator=(const CudaVulkanBuffer&) = delete;

    VkBuffer buffer {};
    VkDeviceSize size {};
    GstCudaContext* context {};
    CUdeviceptr address {};

private:
    VkDevice device_ {};
    VkDeviceMemory memory_ {};
    CUexternalMemory mapping_ {};
    PFN_vkDestroyBuffer destroy_buffer_ {};
    PFN_vkFreeMemory free_memory_ {};
};

} // namespace wallpaper::video
