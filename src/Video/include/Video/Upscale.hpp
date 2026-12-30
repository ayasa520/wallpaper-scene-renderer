#pragma once

#include <vulkan/vulkan.h>
#include <memory>

namespace wallpaper::video
{

// The caller owns the device and retires this object after its last submission.
// A supplied view is sampled directly from the scene's upload cache. Standalone
// video uses a private upload image for decoder buffers and transfer-only imports.
class Upscale {
public:
    static bool Needed(uint32_t width, uint32_t height, double draw_width, double draw_height);
    // S and M are magnification-only. Both restoration modes can also
    // produce a native-resolution frame without the second network.
    static constexpr int            SoftRestore = 3;
    static constexpr int            Restore     = 4;
    static std::shared_ptr<Upscale> Create(VkPhysicalDevice gpu, VkDevice device, uint32_t family,
                                           int mode, bool enlarge, VkExtent2D size, VkFormat format,
                                           VkResult& status, VkImageView source = VK_NULL_HANDLE);
    ~Upscale();
    VkImage      BeginUpload(VkCommandBuffer cmd);
    void         Record(VkCommandBuffer cmd);
    void         ReleaseScratch();
    VkDeviceSize Bytes() const;
    VkImage      Output() const;
    VkImageView  View() const;
    uint32_t     Scale() const;

private:
    struct Impl;
    explicit Upscale(VkDevice device);
    std::unique_ptr<Impl> impl_;
};

} // namespace wallpaper::video
