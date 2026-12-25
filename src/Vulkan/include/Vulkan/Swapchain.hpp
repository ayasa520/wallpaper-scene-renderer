#pragma once

#include "Parameters.hpp"

namespace wallpaper::vulkan
{

class Device;
class Swapchain {
public:
    struct Slot {
        ImageParameters image {};
        vvk::Semaphore ready;
    };

    static bool Create(Device&, VkSurfaceKHR, VkExtent2D, Swapchain&);

    const vvk::SwapchainKHR& handle() const { return m_handle; }
    VkFormat format() const { return m_format.format; }
    VkExtent2D extent() const { return m_extent; }
    const Slot& slot(uint32_t index) const { return m_slots[index]; }

private:
    vvk::SwapchainKHR m_handle;
    VkSurfaceFormatKHR m_format {};
    VkExtent2D m_extent {};
    std::vector<Slot> m_slots;
};

} // namespace wallpaper::vulkan
