#include "Video/Upscale.hpp"

#include <glib.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <vector>

using wallpaper::video::Upscale;
namespace
{

// Both dimensions leave a partial workgroup. The repeating pattern crosses
// several band boundaries; every interior period must render identically.
constexpr uint32_t width = 37, height = 1031, period = 31;
constexpr size_t   pixels     = width * height;
constexpr size_t   mip_offset = 17 * pixels;
using Pixel                   = std::array<uint8_t, 4>;
using Frame                   = std::vector<Pixel>;

struct Presentation {
    VkRect2D   crop;
    VkExtent2D draw;
    bool       resolved;
};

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
              uint32_t mip_levels = 1, VkExtent2D target = {}, Presentation presentation = {}) {
        g_test_message(
            "mode %d, enlarge %d, target %ux%u", mode, enlarge, target.width, target.height);
        VkResult status;
        auto     effect = Upscale::Create(
            gpu,
            device,
            family,
            mode,
            enlarge,
            { width, height },
            VK_FORMAT_R8G8B8A8_UNORM,
            status,
            { VK_NULL_HANDLE, content, mip_levels, target, presentation.crop, presentation.draw });
        if ((mode == Upscale::AFast || mode == Upscale::C4F16) && ! effect &&
            status == VK_ERROR_FEATURE_NOT_PRESENT)
            return {};
        g_assert_cmpint(status, ==, VK_SUCCESS);
        g_assert_nonnull(effect.get());
        const auto extent = effect->Extent();
        g_assert_true(effect->Enlarged() == enlarge);
        g_assert_true(effect->Resolved() == presentation.resolved);
        if (presentation.resolved) target = presentation.draw;
        g_assert_cmpuint(extent.width, ==, target.width ? target.width : width * (enlarge ? 2 : 1));
        g_assert_cmpuint(
            extent.height, ==, target.height ? target.height : height * (enlarge ? 2 : 1));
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
        copy.imageExtent  = { extent.width, extent.height, 1 };
        vkCmdCopyImageToBuffer(
            cmd, effect->Output(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        if (mip_levels > 1) {
            copy.bufferOffset              = mip_offset * sizeof(Pixel);
            copy.imageSubresource.mipLevel = mip_levels - 1;
            copy.imageExtent               = { std::max(1u, extent.width >> (mip_levels - 1)),
                                               std::max(1u, extent.height >> (mip_levels - 1)),
                                               1 };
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
        const auto stride = extent.width;
        const auto scale =
            presentation.resolved || extent.height % height ? 0 : extent.height / height;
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
        return { out, out + extent.width * extent.height };
    }
};

// Compare the two-pass tile against an independent full 2D convolution
// over the actual reconstructed frame, including its quantized alpha.
void CheckResolvedPixels(const Frame& source, const Frame& actual, VkRect2D crop, VkExtent2D draw,
                         int taps) {
    const auto texel = [&](int x, int y) {
        return source[std::clamp(y, 0, int(height * 2 - 1)) * width * 2 +
                      std::clamp(x, 0, int(width * 2 - 1))];
    };
    const auto lanczos = [](double x) {
        if (std::abs(x) >= 2) return 0.0;
        if (x == 0) return 1.0;
        const auto a = std::numbers::pi * x;
        return 2 * std::sin(a) * std::sin(a / 2) / (a * a);
    };
    const double sx = 2.0 * crop.extent.width / draw.width;
    const double sy = 2.0 * crop.extent.height / draw.height;
    for (uint32_t y : { 0u, 7u, 8u, draw.height / 2, draw.height - 1 }) {
        for (uint32_t x = 0; x < draw.width; ++x) {
            const double px = crop.offset.x * 2 + (x + 0.5) * sx - 0.5;
            const double py = crop.offset.y * 2 + (y + 0.5) * sy - 0.5;
            const int    ix = int(std::floor(px)), iy = int(std::floor(py));
            Pixel        lo { 255, 255, 255, 255 }, hi {};
            double       sum[3] {}, total = 0;
            for (int j = iy + 1 - taps / 2; j <= iy + taps / 2; ++j) {
                for (int i = ix + 1 - taps / 2; i <= ix + taps / 2; ++i) {
                    const auto   p = texel(i, j);
                    const double w = lanczos((i - px) / sx) * lanczos((j - py) / sy);
                    total += w;
                    lo[3] = std::min(lo[3], p[3]);
                    for (int c = 0; c < 3; ++c) {
                        sum[c] += p[c] * p[c] * w;
                        lo[c] = std::min(lo[c], p[c]);
                        hi[c] = std::max(hi[c], p[c]);
                    }
                }
            }
            for (int c = 0; c < 4; ++c) {
                double expected = 255;
                if (lo[3] < 255) {
                    const auto row = [&](int j) {
                        return std::lerp(
                            double(texel(ix, j)[c]), double(texel(ix + 1, j)[c]), px - ix);
                    };
                    expected = std::lerp(row(iy), row(iy + 1), py - iy);
                } else if (c < 3) {
                    expected = std::clamp(
                        std::sqrt(std::max(0.0, sum[c] / total)), double(lo[c]), double(hi[c]));
                }
                const auto pixel = actual[y * draw.width + x][c];
                g_assert_cmpfloat(std::abs(pixel - expected), <=, 2.0);
            }
        }
    }
}

void CheckResolve() {
    Fixture fixture;
    if (! fixture.init()) {
        g_test_skip("Vulkan compute or host-visible staging unavailable");
        return;
    }
    // Transparent colors on the left exercise the bilinear fallback. The
    // opaque remainder must follow the widened kernel through the last tile.
    for (size_t i = 0; i < pixels; ++i) {
        if (i % width >= 6) fixture.mapped[i][3] = 255;
    }
    constexpr VkExtent2D full { width, height };
    constexpr VkRect2D   crop { { 2, 6 }, { 33, 1019 } };
    for (int mode : { Upscale::C4F16, Upscale::Cunny3x12, Upscale::CunnyDS3x12 }) {
        const auto original = fixture.run(mode, true);
        if (original.empty()) {
            g_test_skip("Vulkan image formats unavailable");
            return;
        }
        const auto check = [&](VkExtent2D draw, int taps) {
            const auto output = fixture.run(mode, true, full, 1, {}, { crop, draw, true });
            CheckResolvedPixels(original, output, crop, draw, taps);
        };
        check({ 53, 1601 }, 6);
        check(crop.extent, 8);
        if (mode == Upscale::C4F16) {
            // Exercise the tile-height boundary and one-axis filtering.
            check({ 44, 1529 }, 6);
            check({ 44, 1528 }, 8);
            check({ 66, 1601 }, 6);
        }
    }
    // Equal sizes, reductions past 2:1 and mixed magnification keep the
    // original raster available for the player's crop and reduction chain.
    const auto original = fixture.run(Upscale::CunnyFaster, true);
    for (const auto draw :
         { VkExtent2D { 66, 2038 }, VkExtent2D { 32, 1019 }, VkExtent2D { 67, 1019 } }) {
        const auto output =
            fixture.run(Upscale::CunnyFaster, true, full, 1, {}, { crop, draw, false });
        g_assert_true(output == original);
    }
}

void CheckThreshold() {
    constexpr VkExtent2D size { 100, 100 };
    for (int mode = Upscale::Off; mode <= Upscale::CAHQ; ++mode) {
        const bool restore =
            (mode >= Upscale::AFast && mode <= Upscale::BHQ) || mode >= Upscale::AAFast;
        g_assert_true(Upscale::RunsAtNativeSize(mode) == restore);
        g_assert_false(Upscale::Enlarges(size, Upscale::Target(mode, size, 150, 120)));
        g_assert_false(Upscale::Enlarges(size, Upscale::Target(mode, size, 120, 150)));
        g_assert_true(Upscale::Enlarges(size, Upscale::Target(mode, size, 121, 121)) ==
                      (mode != Upscale::Off));
    }
    for (int mode = Upscale::C4F16; mode <= Upscale::LastMode; ++mode) {
        const bool fixed = mode <= Upscale::C4F32 || mode >= Upscale::CunnyVeryFast;
        g_assert_true(Upscale::RunsAtNativeSize(mode) == ! fixed);
        const auto small = Upscale::Target(mode, size, 110, 110);
        g_assert_cmpuint(small.width, ==, fixed ? 200 : 110);
        g_assert_cmpuint(small.height, ==, fixed ? 200 : 110);
        const auto shrink = Upscale::Target(mode, size, 90, 90);
        g_assert_cmpuint(shrink.width, ==, fixed ? 200 : 100);
        g_assert_cmpuint(shrink.height, ==, fixed ? 200 : 100);
        const auto vertical = Upscale::Target(mode, size, 90, 101);
        g_assert_true(Upscale::Enlarges(size, vertical));
        g_assert_cmpuint(vertical.width, ==, fixed ? 200 : 100);
        g_assert_cmpuint(vertical.height, ==, fixed ? 200 : 101);
    }
    g_assert_cmpuint(Upscale::Target(Upscale::AFast, size, 150, 150).width, ==, 150);
    g_assert_cmpuint(Upscale::Target(Upscale::AFast, size, 240, 240).width, ==, 200);
    g_assert_cmpuint(Upscale::Target(Upscale::CHQ, size, 300, 300).width, ==, 300);
    g_assert_cmpuint(Upscale::Target(Upscale::CAHQ, size, 500, 500).width, ==, 400);
    g_assert_cmpuint(Upscale::Target(Upscale::C4F32, size, 150, 150).width, ==, 200);
    g_assert_cmpuint(Upscale::Target(Upscale::Easu, size, 150, 150).width, ==, 150);
    g_assert_cmpuint(Upscale::Target(Upscale::Nis50, size, 300, 300).width, ==, 200);
}

void CheckBands() {
    Fixture fixture;
    if (! fixture.init()) {
        g_test_skip("Vulkan compute or host-visible staging unavailable");
        return;
    }
    std::vector<Frame> frames;
    for (int mode = Upscale::AFast; mode <= Upscale::LastMode; mode++) {
        auto frame = fixture.run(mode, true);
        if (frame.empty()) {
            g_test_skip("Vulkan image formats unavailable");
            return;
        }
        if (! frames.empty()) {
            for (size_t i = 0; i < frame.size(); ++i)
                g_assert_cmpint(std::abs(int(frame[i][3]) - int(frames[0][i][3])), <=, 1);
        }
        // Detect unused settings and accidental aliasing between presets.
        for (const auto& previous : frames) g_assert_true(previous != frame);
        frames.push_back(std::move(frame));
    }
    constexpr VkExtent2D full { width, height };
    const auto x4 = fixture.run(Upscale::AAFast, true, full, 1, { 4 * width, 4 * height });
    g_assert_cmpuint(x4.size(), ==, 16 * pixels);
    constexpr VkExtent2D fractional { 57, 1551 };
    const auto           fractional_anime = fixture.run(Upscale::BBFast, true, full, 1, fractional);
    const auto           fractional_fsr   = fixture.run(Upscale::Rcas05, true, full, 1, fractional);
    const auto           fractional_nis   = fixture.run(Upscale::Nis20, true, full, 1, fractional);
    for (size_t i = 0; i < fractional_anime.size(); i++) {
        g_assert_cmpint(std::abs(int(fractional_anime[i][3]) - int(fractional_fsr[i][3])), <=, 1);
        g_assert_cmpint(std::abs(int(fractional_anime[i][3]) - int(fractional_nis[i][3])), <=, 1);
    }

    for (int mode = Upscale::Easu; mode <= Upscale::Nis80; ++mode) {
        const auto spatial = fixture.run(mode, false);
        g_assert_cmpuint(spatial.size(), ==, pixels);
        const auto vertical = fixture.run(mode, true, full, 1, { width, height + 1 });
        g_assert_cmpuint(vertical.size(), ==, width * (height + 1));
    }

    const auto native_soft = fixture.run(Upscale::BFast, false);
    const auto native      = fixture.run(Upscale::AFast, false);
    g_assert_true(native != native_soft);

    // A padded image uses the same UV rectangle at either scale.
    constexpr VkExtent2D content { 31, 731 };
    const auto           large = fixture.run(Upscale::AFast, true, content);
    for (size_t i = 0; i < large.size(); ++i) g_assert_cmpuint(large[i][3], ==, frames[0][i][3]);

    // A linear alpha ramp survives successive bilinear blits, including
    // across odd extents. Check the last level after four UNORM roundings.
    constexpr uint32_t levels = 5, last_width = width >> (levels - 1);
    for (size_t i = 0; i < pixels; ++i) fixture.mapped[i][3] = uint8_t((i % width) * 6);
    const auto padded = fixture.run(Upscale::AFast, false, content, levels);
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
    const auto changed = fixture.run(Upscale::AFast, false, content);
    for (uint32_t y = 0; y < content.height; ++y)
        for (uint32_t x = 0; x < content.width; ++x)
            g_assert_true(padded[y * width + x] == changed[y * width + x]);
}
} // namespace

int main(int argc, char** argv) {
    g_test_init(&argc, &argv, nullptr);
    g_test_add_func("/video/upscale/threshold", CheckThreshold);
    g_test_add_func("/video/upscale/bands-and-alpha", CheckBands);
    g_test_add_func("/video/upscale/resolve", CheckResolve);
    return g_test_run();
}
