#pragma once
#include <array>
#include <optional>
#include <string_view>

#include "Instance.hpp"
#include "Swapchain.hpp"
#include "vk_mem_alloc.h"
#include "Parameters.hpp"
#include "TextureCache.hpp"
#include "VideoTextureCache.hpp"

namespace wallpaper
{
namespace vulkan
{

struct DeviceRequest {
    std::span<const Extension> extensions;
    std::span<const std::uint8_t> uuid;
    std::span<const std::uint8_t> driver_uuid;
    std::string_view render_node;
    std::optional<VkPhysicalDeviceType> preferred {};
};

class Device : NoCopy, NoMove {
public:
    Device();
    ~Device();

    static bool Create(Instance&, const DeviceRequest&, VkExtent2D extent, Device&);

    const auto& graphics_queue() const { return m_graphics_queue; }
    const auto& present_queue() const { return m_present_queue; }
    const auto& device() const { return m_device; }
    const auto& handle() const { return m_device; }
    const auto& gpu() const { return m_gpu; }
    const auto& features() const { return m_features; }
    const auto& properties() const { return m_properties; }
    const auto& limits() const { return m_properties.limits; }
    const auto& uuid() const { return m_uuid; }
    const auto& vma_allocator() const { return *m_allocator; }
    const auto& cmd_pool() const { return m_command_pool; }
    const auto& swapchain() const { return m_swapchain; }
    const auto& out_extent() const { return m_extent; }
    void        set_out_extent(VkExtent2D v) { m_extent = v; }

    bool supportExt(std::string_view) const;
    bool supportsMemoryFdExport() const;

    TextureCache& tex_cache() const { return *m_tex_cache; }
    VideoTextureCache& video_tex_cache() const { return *m_video_tex_cache; }

    bool CreateUploadBuffer(std::size_t size, VmaBufferParameters& buffer) const;
    void RetireUploadPool();

    VkDeviceSize GetUsage() const;

private:
    bool SelectPhysicalDevice(const Instance&, const DeviceRequest&);

    vvk::DeviceDispatch     dld;
    vvk::Device             m_device;
    vvk::PhysicalDevice     m_gpu;
    vvk::VmaAllocatorHandle m_allocator;

    // Outlive pending texture uploads, but release the pool before its allocator.
    struct UploadPool {
        VmaAllocator allocator;
        VmaPool handle;
        ~UploadPool() { vmaDestroyPool(allocator, handle); }
    };
    mutable std::optional<UploadPool> m_upload_pool;

    VkPhysicalDeviceFeatures m_features {};
    VkPhysicalDeviceProperties m_properties {};
    std::array<std::uint8_t, VK_UUID_SIZE> m_uuid {};
    Set<std::string> m_extensions;

    Swapchain m_swapchain;

    vvk::CommandPool m_command_pool;

    QueueParameters m_graphics_queue;
    QueueParameters m_present_queue;

    // output extent
    VkExtent2D m_extent { 1, 1 };

    std::unique_ptr<TextureCache> m_tex_cache;
    std::unique_ptr<VideoTextureCache> m_video_tex_cache;
};

} // namespace vulkan
} // namespace wallpaper
