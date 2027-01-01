#pragma once

#include <vulkan/vulkan.h>
#include <memory>

namespace wallpaper::video
{

// Padded scene images keep their storage extent and UVs. Optional content
// bounds describe the top-left rectangle used by the image layer. A restored
// texture can retain its mip count for the layer's original minification filter.
struct UpscaleSource {
    VkImageView view {};
    VkExtent2D  content {};
    uint32_t    mip_levels { 1 };
    VkExtent2D  target {}; // Desired visible raster, defaulting to 2x on magnification.
    // Standalone video can resolve a crop in decoded pixels directly to
    // the draw size. The caller still positions it in the export image.
    VkRect2D    crop {};
    VkExtent2D  draw {};
};

// The caller owns the device and retires this object after its last submission.
// A supplied view is sampled directly from the scene's upload cache. Standalone
// video uses a private upload image for decoder buffers and transfer-only imports.
class Upscale {
public:
    // Each Anime4K mode occupies a Fast/HQ pair in the settings menu.
    enum Mode : int
    {
        Off           = 0,
        AFast         = 1,
        AHQ           = 2,
        BFast         = 3,
        BHQ           = 4,
        CFast         = 5,
        CHQ           = 6,
        AAFast        = 7,
        AAHQ          = 8,
        BBFast        = 9,
        BBHQ          = 10,
        CAFast        = 11,
        CAHQ          = 12,
        C4F16         = 13,
        C4F16DS       = 14,
        C4F32         = 15,
        Easu          = 16,
        Rcas10        = 17,
        Rcas05        = 18,
        Rcas02        = 19,
        Nis0          = 20,
        Nis20         = 21,
        Nis50         = 22,
        Nis80         = 23,
        CunnyVeryFast = 24,
        CunnyFaster   = 25,
        CunnyFast     = 26,
        Cunny3x12     = 27,
        Cunny4x12     = 28,
        Cunny4x16     = 29,
        Cunny4x24     = 30,
        Cunny4x32     = 31,
        Cunny8x32     = 32,
        CunnyDSFaster = 33,
        CunnyDSFast   = 34,
        CunnyDS2x12   = 35,
        CunnyDS3x12   = 36,
        CunnyDS4x12   = 37,
        CunnyDS4x16   = 38,
        CunnyDS4x24   = 39,
        CunnyDS4x32   = 40,
        CunnyDS8x32   = 41,
        LastMode      = CunnyDS8x32,
    };
    static constexpr bool Fixed2x(int mode) {
        return (mode >= C4F16 && mode <= C4F32) || (mode >= CunnyVeryFast && mode <= CunnyDS8x32);
    }
    static constexpr bool RunsAtNativeSize(int mode) {
        return (mode >= AFast && mode <= CAHQ && mode != CFast && mode != CHQ) ||
               (mode >= Easu && mode <= Nis80);
    }
    static constexpr bool Enlarges(VkExtent2D content, VkExtent2D target) {
        return target.width > content.width || target.height > content.height;
    }
    static VkExtent2D Target(int mode, VkExtent2D content, double draw_width, double draw_height);
    static std::shared_ptr<Upscale> Create(VkPhysicalDevice gpu, VkDevice device, uint32_t family,
                                           int mode, bool enlarge, VkExtent2D size, VkFormat format,
                                           VkResult& status, UpscaleSource source = {});
    ~Upscale();
    VkImage      BeginUpload(VkCommandBuffer cmd);
    void         Record(VkCommandBuffer cmd);
    void         ReleaseScratch();
    VkDeviceSize Bytes() const;
    VkImage      Output() const;
    VkImageView  View() const;
    VkExtent2D   Extent() const;
    bool         Enlarged() const;
    bool         Resolved() const;

private:
    struct Impl;
    explicit Upscale(VkDevice device);
    std::unique_ptr<Impl> impl_;
};

} // namespace wallpaper::video
