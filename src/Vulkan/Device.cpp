#include "Device.hpp"

#include "Utils/Logging.h"
#include "GraphicsPipeline.hpp"
#include "Util.hpp"
#include "VideoTextureCache.hpp"

#include <algorithm>
#include <array>

using namespace wallpaper::vulkan;

namespace
{

struct QueueFamilies {
    uint32_t graphics;
    uint32_t present;
};

std::optional<QueueFamilies> FindQueues(const vvk::PhysicalDevice& gpu, VkSurfaceKHR surface) {
    const auto families = gpu.GetQueueFamilyProperties();
    std::optional<uint32_t> graphics, present;
    for (uint32_t i = 0; i < families.size(); ++i) {
        const bool can_draw = families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT;
        if (can_draw && !graphics) graphics = i;

        bool can_present = false;
        if (surface && gpu.GetSurfaceSupportKHR(i, surface, can_present) != VK_SUCCESS)
            return std::nullopt;
        if (can_draw && (!surface || can_present)) return QueueFamilies { i, i };
        if (can_present && !present) present = i;
    }
    if (graphics && present) return QueueFamilies { *graphics, *present };
    return std::nullopt;
}

bool SelectExtensions(const vvk::PhysicalDevice& gpu, std::span<const Extension> requested,
                      wallpaper::Set<std::string>& enabled) {
    std::vector<VkExtensionProperties> available;
    VVK_CHECK_BOOL_RE(gpu.EnumerateDeviceExtensionProperties(available));
    for (const auto& ext : requested) {
        if (std::ranges::any_of(available, [&](const auto& p) { return ext.name == p.extensionName; }))
            enabled.emplace(ext.name);
    }

    // Vulkan 1.1 needs the dependencies enabled on the logical device.
    if (!enabled.contains(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME))
        enabled.erase(VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    if (!enabled.contains(VK_KHR_IMAGE_FORMAT_LIST_EXTENSION_NAME))
        enabled.erase(VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME);
    if (!enabled.contains(VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME))
        enabled.erase(VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME);

    for (const auto& ext : requested) {
        if (ext.required && !enabled.contains(ext.name)) {
            LOG_INFO("missing Vulkan device extension %s", ext.name.data());
            return false;
        }
    }
    return true;
}

} // namespace

bool Device::SelectPhysicalDevice(const Instance& inst, const DeviceRequest& request) {
    for (const auto& gpu : inst.inst().EnumeratePhysicalDevices()) {
        VkPhysicalDeviceIDProperties id { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
        VkPhysicalDeviceProperties2 props {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id
        };
        gpu.GetProperties2(props);
        if (!request.uuid.empty() && !std::ranges::equal(request.uuid, id.deviceUUID)) continue;
        if (!request.driver_uuid.empty() && !std::ranges::equal(request.driver_uuid, id.driverUUID))
            continue;

        // Keep the first usable fallback. Only a preferred device can replace
        // it, and even a caller-specified GPU must have usable queues and extensions.
        const bool preferred = !request.preferred || props.properties.deviceType == *request.preferred;
        if (m_gpu && !preferred) continue;

        const auto queues = FindQueues(gpu, *inst.surface());
        if (!queues) {
            LOG_INFO("no suitable Vulkan queues on %s", props.properties.deviceName);
            continue;
        }
        Set<std::string> extensions;
        if (!SelectExtensions(gpu, request.extensions, extensions)) continue;

        m_gpu = gpu;
        m_properties = props.properties;
        m_uuid = std::to_array(id.deviceUUID);
        m_graphics_queue.family_index = queues->graphics;
        m_present_queue.family_index = queues->present;
        m_extensions = std::move(extensions);
        if (preferred || !request.uuid.empty()) break;
    }

    if (!m_gpu) {
        LOG_ERROR("no compatible Vulkan device matches the requested GPU and driver");
        return false;
    }
    LOG_INFO("vulkan device: %s", m_properties.deviceName);
    return true;
}

bool Device::Create(Instance& inst,
                    const DeviceRequest& request,
                    VkExtent2D extent,
                    Device& device) {
    if (!device.SelectPhysicalDevice(inst, request)) return false;
    device.dld = vvk::DeviceDispatch { inst.inst().Dispatch() };
    device.set_out_extent(extent);

    const float priority = 0.0f;
    const auto queue_info = [&](uint32_t family) {
        return VkDeviceQueueCreateInfo {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = family,
            .queueCount = 1,
            .pQueuePriorities = &priority,
        };
    };
    const auto graphics = device.m_graphics_queue.family_index;
    const auto present = device.m_present_queue.family_index;
    const std::array queues { queue_info(graphics), queue_info(present) };

    std::vector<const char*> extensions;
    extensions.reserve(device.m_extensions.size());
    for (const auto& name : device.m_extensions) extensions.push_back(name.c_str());

    const auto supported_features = device.m_gpu.GetFeatures();
    device.m_features.geometryShader = supported_features.geometryShader;
    device.m_features.occlusionQueryPrecise = supported_features.occlusionQueryPrecise;
    device.m_features.textureCompressionBC = supported_features.textureCompressionBC;
    device.m_features.samplerAnisotropy = supported_features.samplerAnisotropy;
    VVK_CHECK_BOOL_RE(vvk::Device::Create(device.m_device,
                                          *device.m_gpu,
                                          { queues.data(), graphics == present ? 1u : 2u },
                                          extensions,
                                          &device.m_features,
                                          nullptr,
                                          device.dld));

    device.m_graphics_queue.handle = device.m_device.GetQueue(graphics);
    device.m_present_queue.handle  = device.m_device.GetQueue(present);

    if (!inst.offscreen()) {
        if (! Swapchain::Create(device, *inst.surface(), extent, device.m_swapchain)) {
            LOG_ERROR("create swapchain failed");
            return false;
        }
    }
    {
        VkCommandPoolCreateInfo info { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                       .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT |
                                                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                       .queueFamilyIndex = device.m_graphics_queue.family_index };
        VVK_CHECK_BOOL_RE(device.m_device.CreateCommandPool(info, device.m_command_pool));
    }
    {
        VmaAllocatorCreateInfo allocatorInfo = {};
        allocatorInfo.vulkanApiVersion       = WP_VULKAN_VERSION;
        allocatorInfo.physicalDevice         = *device.m_gpu;
        allocatorInfo.device                 = *device.m_device;
        allocatorInfo.instance               = *inst.inst();
        VVK_CHECK_BOOL_RE(vvk::CreateVmaAllocator(allocatorInfo, device.m_allocator));
    }
    device.m_tex_cache       = std::make_unique<TextureCache>(device);
    device.m_video_tex_cache = std::make_unique<VideoTextureCache>(device, request.render_node);
    return true;
}

VkDeviceSize Device::GetUsage() const {
    if (!*m_allocator) return 0;

    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets {};
    vmaGetHeapBudgets(*m_allocator, budgets.data());

    const auto memory_properties = m_gpu.GetMemoryProperties().memoryProperties;
    VkDeviceSize total_usage = 0;
    for (uint32_t heap_index = 0; heap_index < memory_properties.memoryHeapCount; heap_index++) {
        total_usage += budgets[heap_index].usage;
    }
    return total_usage;
}

bool Device::CreateUploadBuffer(std::size_t size, VmaBufferParameters& buffer) const {
    // One-shot mesh and texture transfers share a pool on the render thread.
    // VMA can keep an empty block for reuse, so mixing these with long-lived
    // mappings would pin a large host allocation for the rest of the scene.
    const auto allocator = vma_allocator();
    // A growing pool can map an entire large heap block to fit just one
    // remaining texture. Pack small uploads in fixed-size blocks and size
    // larger mappings to their contents. The default allocator remains the
    // fallback when a separate mapping would hit the device allocation limit.
    constexpr VkDeviceSize block_size = 16 * 1024 * 1024;
    if (size > block_size / 2)
        return CreateStagingBuffer(allocator, size, buffer,
                                   VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT);
    if (!m_upload_pool) {
        const auto ci = StagingBufferInfo(size);
        VmaPoolCreateInfo info {};
        info.blockSize = block_size;
        VmaPool pool {};
        if (vmaFindMemoryTypeIndexForBufferInfo(allocator, &ci, &kStagingAllocation,
                                                &info.memoryTypeIndex) == VK_SUCCESS &&
            vmaCreatePool(allocator, &info, &pool) == VK_SUCCESS) {
            m_upload_pool.emplace(allocator, pool);
        }
    }
    return CreateStagingBuffer(allocator, size, buffer, 0,
                               m_upload_pool ? m_upload_pool->handle : nullptr);
}

void Device::RetireUploadPool() {
    if (!m_upload_pool) return;
    // A later batch may already own staging buffers when a fence retires.
    VmaPoolStats stats {};
    vmaGetPoolStats(vma_allocator(), m_upload_pool->handle, &stats);
    if (!stats.allocationCount) m_upload_pool.reset();
}

Device::Device() = default;
Device::~Device() {};

bool Device::supportsMemoryFdExport() const {
    return supportExt(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME) &&
           m_device.Dispatch().vkGetMemoryFdKHR;
}

bool Device::supportExt(std::string_view name) const { return exists(m_extensions, name); }
