#include "Video/Upscale.hpp"

#include <glib.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <vector>

using wallpaper::video::Upscale;
namespace
{

// Both dimensions leave a partial workgroup. The repeating pattern crosses
// several band boundaries; every interior period must render identically.
constexpr uint32_t width = 37, height = 1031, period = 31;
constexpr size_t   pixels = width * height;
constexpr size_t   mip_offset = 5 * pixels;
using Pixel               = std::array<uint8_t, 4>;
using Frame               = std::vector<Pixel>;

struct Fixture {
    VkInstance       instance {};
    VkPhysicalDevice gpu {};
    VkDevice         device {};
    VkQueue          queue {};
    uint32_t         family {};
    VkCommandPool    pool {};
    VkCommandBuffer  cmd {};
    VkBuffer         buffer {};
    VkDeviceMemory   memory {};
    Pixel*           mapped {};

    Fixture()                          = default;
    Fixture(const Fixture&)            = delete;
    Fixture& operator=(const Fixture&) = delete;

    ~Fixture() {
        if (mapped) vkUnmapMemory(device, memory);
        if (device) {
            vkDestroyBuffer(device, buffer, nullptr);
            vkFreeMemory(device, memory, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    bool init() {
        VkApplicationInfo api { VK_STRUCTURE_TYPE_APPLICATION_INFO };
        api.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo info { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        info.pApplicationInfo = &api;
        if (vkCreateInstance(&info, nullptr, &instance) != VK_SUCCESS) return false;
        uint32_t count = 0;
        if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || ! count)
            return false;
        std::vector<VkPhysicalDevice> devices(count);
        g_assert_cmpint(
            vkEnumeratePhysicalDevices(instance, &count, devices.data()), ==, VK_SUCCESS);
        for (auto physical : devices) {
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
            std::vector<VkQueueFamilyProperties> queues(count);
            vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, queues.data());
            for (family = 0; family < count; ++family) {
                if (queues[family].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    gpu = physical;
                    break;
                }
            }
            if (gpu) break;
        }
        if (! gpu) return false;
        float                   priority = 1;
        VkDeviceQueueCreateInfo q { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
        q.queueFamilyIndex = family;
        q.queueCount       = 1;
        q.pQueuePriorities = &priority;
        VkDeviceCreateInfo d { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
        d.queueCreateInfoCount = 1;
        d.pQueueCreateInfos    = &q;
        g_assert_cmpint(vkCreateDevice(gpu, &d, nullptr, &device), ==, VK_SUCCESS);
        vkGetDeviceQueue(device, family, 0, &queue);
        VkCommandPoolCreateInfo p { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        p.queueFamilyIndex = family;
        g_assert_cmpint(vkCreateCommandPool(device, &p, nullptr, &pool), ==, VK_SUCCESS);
        VkCommandBufferAllocateInfo a { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        a.commandPool        = pool;
        a.commandBufferCount = 1;
        g_assert_cmpint(vkAllocateCommandBuffers(device, &a, &cmd), ==, VK_SUCCESS);
        // The upload and readback use disjoint ranges of one coherent
        // buffer. No window, external memory extensions or decoder needed.
        VkBufferCreateInfo b { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        b.size  = (mip_offset + pixels) * sizeof(Pixel);
        b.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        g_assert_cmpint(vkCreateBuffer(device, &b, nullptr, &buffer), ==, VK_SUCCESS);
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(gpu, &props);
        constexpr auto flags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        VkMemoryAllocateInfo alloc { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        alloc.allocationSize = req.size;
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) &&
                (props.memoryTypes[i].propertyFlags & flags) == flags) {
                alloc.memoryTypeIndex = i;
                g_assert_cmpint(vkAllocateMemory(device, &alloc, nullptr, &memory), ==, VK_SUCCESS);
                break;
            }
        }
        if (! memory) return false;
        g_assert_cmpint(vkBindBufferMemory(device, buffer, memory, 0), ==, VK_SUCCESS);
        void* data {};
        g_assert_cmpint(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &data), ==, VK_SUCCESS);
        mapped = static_cast<Pixel*>(data);
        for (uint32_t y = 0; y < height; ++y) {
            for (uint32_t x = 0; x < width; ++x) {
                uint32_t n            = x + width * (y % period);
                mapped[y * width + x] = {
                    uint8_t(n * 7), uint8_t(n * 13), uint8_t(n * 73), uint8_t(n * 19)
                };
            }
        }
        return true;
    }

    Frame run(int mode, bool enlarge, VkExtent2D content = { width, height },
              uint32_t mip_levels = 1) {
        VkResult status;
        auto     effect = Upscale::Create(gpu,
                                          device,
                                          family,
                                          mode,
                                          enlarge,
                                          { width, height },
                                          VK_FORMAT_R8G8B8A8_UNORM,
                                          status,
                                          { VK_NULL_HANDLE, content, mip_levels });
        if (mode == 1 && ! effect && status == VK_ERROR_FEATURE_NOT_PRESENT) return {};
        g_assert_cmpint(status, ==, VK_SUCCESS);
        g_assert_nonnull(effect.get());
        const auto scale = effect->Scale();
        g_assert_cmpuint(scale, ==, enlarge ? 2 : 1);
        g_assert_cmpint(vkResetCommandPool(device, pool, 0), ==, VK_SUCCESS);
        VkCommandBufferBeginInfo begin { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        g_assert_cmpint(vkBeginCommandBuffer(cmd, &begin), ==, VK_SUCCESS);
        VkBufferImageCopy copy {};
        copy.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        copy.imageExtent      = { width, height, 1 };
        const auto image      = effect->BeginUpload(cmd);
        vkCmdCopyBufferToImage(cmd, buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        effect->Record(cmd);
        copy.bufferOffset = pixels * sizeof(Pixel);
        copy.imageExtent  = { width * scale, height * scale, 1 };
        vkCmdCopyImageToBuffer(
            cmd, effect->Output(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        if (mip_levels > 1) {
            copy.bufferOffset              = mip_offset * sizeof(Pixel);
            copy.imageSubresource.mipLevel = mip_levels - 1;
            copy.imageExtent = { std::max(1u, width * scale >> (mip_levels - 1)),
                                 std::max(1u, height * scale >> (mip_levels - 1)), 1 };
            vkCmdCopyImageToBuffer(
                cmd, effect->Output(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        }
        VkMemoryBarrier read { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        read.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0,
                             1,
                             &read,
                             0,
                             nullptr,
                             0,
                             nullptr);
        g_assert_cmpint(vkEndCommandBuffer(cmd), ==, VK_SUCCESS);
        VkSubmitInfo submit { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1;
        submit.pCommandBuffers    = &cmd;
        g_assert_cmpint(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE), ==, VK_SUCCESS);
        g_assert_cmpint(vkQueueWaitIdle(queue), ==, VK_SUCCESS);
        // A static texture retains only the final sampling image once
        // its upload fence signals. Later draws keep using the same view.
        const auto bytes  = effect->Bytes();
        const auto output = effect->Output();
        const auto view   = effect->View();
        effect->ReleaseScratch();
        g_assert_true(effect->Output() == output && effect->View() == view);
        g_assert_cmpuint(effect->Bytes(), >, 0);
        g_assert_cmpuint(effect->Bytes(), <, bytes);
        auto       out    = mapped + pixels;
        const auto stride = width * scale;
        // Ignore the physical image edges. Interior rows see identical
        // input over the full receptive field of both networks. Normalized
        // texture coordinates may differ by one UNORM step after filtering.
        for (uint32_t y = 16 * scale; y + (period + 16) * scale < content.height * scale; ++y) {
            for (uint32_t x = 0; x < stride; ++x) {
                const auto& a = out[y * stride + x];
                const auto& b = out[(y + period * scale) * stride + x];
                for (size_t c = 0; c < 4; ++c)
                    g_assert_cmpint(std::abs(int(a[c]) - int(b[c])), <=, 1);
            }
        }
        if (! enlarge) {
            for (size_t i = 0; i < pixels; ++i) g_assert_cmpuint(out[i][3], ==, mapped[i][3]);
        }
        return { out, out + pixels * scale * scale };
    }
};

void CheckThreshold() {
    g_assert_false(Upscale::Needed(100, 100, 120, 121));
    g_assert_false(Upscale::Needed(100, 100, 121, 120));
    g_assert_true(Upscale::Needed(100, 100, 121, 121));
}

void CheckBands() {
    Fixture fixture;
    if (! fixture.init()) {
        g_test_skip("Vulkan compute or host-visible staging unavailable");
        return;
    }
    const auto s = fixture.run(1, true);
    if (s.empty()) {
        g_test_skip("Vulkan image formats unavailable");
        return;
    }
    const auto m       = fixture.run(2, true);
    const auto soft    = fixture.run(Upscale::SoftRestore, true);
    const auto restore = fixture.run(Upscale::Restore, true);
    g_assert_true(m != s);
    g_assert_true(m != soft);
    g_assert_true(m != restore);
    g_assert_true(restore != soft);
    for (size_t i = 0; i < m.size(); ++i) {
        g_assert_cmpuint(s[i][3], ==, m[i][3]);
        g_assert_cmpuint(s[i][3], ==, soft[i][3]);
        g_assert_cmpuint(s[i][3], ==, restore[i][3]);
    }
    const auto native_soft = fixture.run(Upscale::SoftRestore, false);
    const auto native      = fixture.run(Upscale::Restore, false);
    g_assert_true(native != native_soft);

    // A padded image uses the same UV rectangle at either scale.
    constexpr VkExtent2D content { 31, 731 };
    const auto large  = fixture.run(Upscale::Restore, true, content);
    for (size_t i = 0; i < large.size(); ++i)
        g_assert_cmpuint(large[i][3], ==, m[i][3]);

    // A linear alpha ramp survives successive bilinear blits, including
    // across odd extents. Check the last level after four UNORM roundings.
    constexpr uint32_t levels = 5, last_width = width >> (levels - 1);
    for (size_t i = 0; i < pixels; ++i) fixture.mapped[i][3] = uint8_t((i % width) * 6);
    const auto padded = fixture.run(Upscale::Restore, false, content, levels);
    for (size_t i = 0; i < last_width * (height >> (levels - 1)); ++i) {
        const double x = (i % last_width + 0.5) * width / last_width - 0.5;
        g_assert_cmpfloat(std::abs(fixture.mapped[mip_offset + i][3] - x * 6), <=, 2.0);
    }
    // Poison the unused area to detect convolution past the card's last texel.
    for (size_t i = 0; i < pixels; ++i) {
        if (i % width < content.width && i / width < content.height) continue;
        g_assert_true(padded[i] == fixture.mapped[i]);
        fixture.mapped[i] = { 255, 0, 255, 0 };
    }
    const auto changed = fixture.run(Upscale::Restore, false, content);
    for (uint32_t y = 0; y < content.height; ++y)
        for (uint32_t x = 0; x < content.width; ++x)
            g_assert_true(padded[y * width + x] == changed[y * width + x]);
}
} // namespace

int main(int argc, char** argv) {
    g_test_init(&argc, &argv, nullptr);
    g_test_add_func("/video/upscale/threshold", CheckThreshold);
    g_test_add_func("/video/upscale/bands-and-alpha", CheckBands);
    return g_test_run();
}
