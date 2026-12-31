#include "Video/CudaVulkanBuffer.hpp"

#include <bit>
#include <unistd.h>

extern "C" {
CUresult CUDAAPI CuImportExternalMemory(CUexternalMemory* memory,
                                        const CUDA_EXTERNAL_MEMORY_HANDLE_DESC* desc);
CUresult CUDAAPI CuMemFree(CUdeviceptr pointer);
CUresult CUDAAPI CuDestroyExternalMemory(CUexternalMemory memory);
CUresult CUDAAPI CuExternalMemoryGetMappedBuffer(CUdeviceptr* pointer, CUexternalMemory memory,
                                                 const CUDA_EXTERNAL_MEMORY_BUFFER_DESC* desc);
}

namespace wallpaper::video {

CudaVulkanBuffer::~CudaVulkanBuffer() {
    if (context && gst_cuda_context_push(context)) {
        if (address) CuMemFree(address);
        CuDestroyExternalMemory(mapping_);
        CUcontext popped {};
        gst_cuda_context_pop(&popped);
    }
    if (buffer) destroy_buffer_(device_, buffer, nullptr);
    if (memory_) free_memory_(device_, memory_, nullptr);
    gst_clear_object(&context);
}

std::unique_ptr<CudaVulkanBuffer> CudaVulkanBuffer::Create(
    const CudaFrame& frame, VkDeviceSize size, VkDevice device,
    const VkPhysicalDeviceMemoryProperties& properties, const CudaBufferApi& api,
    VkResult* out_status) {
    // A renderer can release optional effect images and retry a failed
    // transfer allocation. Preserve the allocator's result for its caller.
    auto fail = [out_status](VkResult status) -> std::unique_ptr<CudaVulkanBuffer> {
        if (out_status) *out_status = status;
        return {};
    };
    auto result = std::make_unique<CudaVulkanBuffer>();
    result->size = size;
    result->device_ = device;
    result->destroy_buffer_ = api.destroy_buffer;
    result->free_memory_ = api.free_memory;

    constexpr auto handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    const VkExternalMemoryBufferCreateInfo external {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = handle,
    };
    const VkBufferCreateInfo info {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &external,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkResult status = api.create_buffer(device, &info, nullptr, &result->buffer);
    if (status != VK_SUCCESS) {
        g_warning("Cannot create CUDA transfer buffer (VkResult %d)", status);
        return fail(status);
    }

    const VkBufferMemoryRequirementsInfo2 query {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
        .buffer = result->buffer,
    };
    VkMemoryRequirements2 requirements { .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 };
    api.get_requirements(device, &query, &requirements);
    const auto& req = requirements.memoryRequirements;
    if (!req.memoryTypeBits) return fail(VK_ERROR_FEATURE_NOT_PRESENT);
    // Prefer device-local storage for both the kernel and the copy.
    // Unified memory devices may expose only one compatible type.
    uint32_t type = static_cast<uint32_t>(std::countr_zero(req.memoryTypeBits));
    for (uint32_t i = type; i < properties.memoryTypeCount; ++i) {
        if ((req.memoryTypeBits & (1u << i)) &&
            (properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            type = i;
            break;
        }
    }
    const VkExportMemoryAllocateInfo export_info {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = handle,
    };
    const VkMemoryAllocateInfo allocation {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &export_info,
        .allocationSize = req.size,
        .memoryTypeIndex = type,
    };
    status = api.allocate_memory(device, &allocation, nullptr, &result->memory_);
    if (status == VK_SUCCESS)
        status = api.bind_memory(device, result->buffer, result->memory_, 0);
    if (status != VK_SUCCESS) {
        g_warning("Cannot back CUDA transfer buffer (VkResult %d)", status);
        return fail(status);
    }

    const VkMemoryGetFdInfoKHR fd_info {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = result->memory_,
        .handleType = handle,
    };
    int fd = -1;
    status = api.get_memory_fd(device, &fd_info, &fd);
    if (status != VK_SUCCESS) {
        g_warning("Cannot export CUDA transfer buffer (VkResult %d)", status);
        return fail(status);
    }

    // CudaFrame already made its decoder context current. CUDA takes
    // ownership of the opaque fd only when the import succeeds.
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC descriptor {};
    descriptor.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    descriptor.handle.fd = fd;
    descriptor.size = req.size;
    CUresult cu = CuImportExternalMemory(&result->mapping_, &descriptor);
    if (cu != CUDA_SUCCESS) {
        close(fd);
        g_warning("Cannot import Vulkan transfer memory into CUDA: %s", CudaErrorName(cu));
        return fail(VK_ERROR_INITIALIZATION_FAILED);
    }
    result->context = static_cast<GstCudaContext*>(gst_object_ref(frame.context));
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC view {};
    view.size = size;
    cu = CuExternalMemoryGetMappedBuffer(&result->address, result->mapping_, &view);
    if (cu != CUDA_SUCCESS) {
        g_warning("Cannot map Vulkan transfer memory into CUDA: %s", CudaErrorName(cu));
        return fail(VK_ERROR_INITIALIZATION_FAILED);
    }
    if (out_status) *out_status = VK_SUCCESS;
    return result;
}

} // namespace wallpaper::video
