#pragma once

#include "Swapchain/ExSwapchain.hpp"
#include "Device.hpp"
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <vector>

namespace wallpaper
{
namespace vulkan
{

struct VulkanExHandle : NoCopy {
    ExHandle          handle;
    ExImageParameters image;

    VulkanExHandle()  = default;
    ~VulkanExHandle() = default;
    VulkanExHandle(VulkanExHandle&& o) noexcept: handle(o.handle), image(std::move(o.image)) {}
    VulkanExHandle& operator=(VulkanExHandle&& o) noexcept {
        handle = o.handle;
        image  = std::move(o.image);
        return *this;
    }
};

inline std::optional<std::array<VulkanExHandle, 3>> CreateExHandles(
    const Device& device, uint w, uint h, VkImageTiling tiling, ExternalFrameExportMode export_mode,
    uint32_t export_drm_fourcc, std::span<const uint64_t> export_drm_modifiers,
    ExternalFrameMemoryPreference memory_preference) {
    std::array<VulkanExHandle, 3> handles;
    for (auto& handle : handles) {
        auto image = device.tex_cache().CreateExTex(w, h, VK_FORMAT_R8G8B8A8_UNORM, tiling,
                                                    export_mode, export_drm_fourcc,
                                                    export_drm_modifiers, memory_preference);
        if (!image) return std::nullopt;
        handle.image = std::move(*image);
    }
    return handles;
}

class VulkanExSwapchain : public ExSwapchain {
    using atomic_ = std::atomic<ExHandle*>;

public:
    VulkanExSwapchain(std::array<VulkanExHandle, 3> handles, VkExtent2D ext)
        : m_active(std::make_unique<Generation>(std::move(handles), ext)) {
        activateGeneration(*m_active);
    }
    virtual ~VulkanExSwapchain() = default;

    uint width() const override {
        std::lock_guard<std::mutex> lk(m_generation_mutex);
        return m_active ? m_active->extent.width : 0;
    }
    uint height() const override {
        std::lock_guard<std::mutex> lk(m_generation_mutex);
        return m_active ? m_active->extent.height : 0;
    }

    std::vector<ExHandle> handlesSnapshot() const {
        std::lock_guard<std::mutex> lk(m_generation_mutex);
        if (!m_active) return {};

        std::vector<ExHandle> snapshot;
        snapshot.reserve(m_active->handles.size());
        for (const auto& h : m_active->handles) {
            snapshot.push_back(h.handle);
        }
        return snapshot;
    }

    [[nodiscard]] std::lock_guard<std::mutex> acquireRenderLock() {
        return std::lock_guard(m_generation_mutex);
    }

    ExImageParameters& GetInprogressImage() {
        auto* active = m_active.get();
        return active->handles.at((usize)(*inprogress()).id()).image;
    }

    bool Reconfigure(const Device& device,
                     uint          w,
                     uint          h,
                     VkImageTiling tiling,
                     ExternalFrameExportMode export_mode,
                     uint32_t export_drm_fourcc = 0,
                     std::span<const uint64_t> export_drm_modifiers = {},
                     ExternalFrameMemoryPreference memory_preference =
                         ExternalFrameMemoryPreference::Default) {
        auto next_handles =
            CreateExHandles(device, w, h, tiling, export_mode, export_drm_fourcc,
                            export_drm_modifiers, memory_preference);
        if (!next_handles.has_value()) return false;

        std::lock_guard<std::mutex> generation_lk(m_generation_mutex);

        /*
         * Acquire the generation lock before waiting for the device. The render
         * path holds the same lock from slot selection through queue submission,
         * so this ordering closes the window where a renderer could submit work
         * against the old images after WaitIdle() returned. The producer has
         * already passed the display release gate, and WaitIdle() now guarantees
         * that every GPU command referencing the old generation has completed
         * before its VkImages and exported memory are destroyed.
         *
         * Destroying the old generation here also avoids retaining three images
         * and their DMA-BUF fds for every rejected export contract during a
         * multi-display negotiation loop.
         */
        if (device.handle().WaitIdle() != VK_SUCCESS) return false;

        std::lock_guard<std::mutex> state_lk(stateMutex());
        m_active.reset();
        m_active = std::make_unique<Generation>(std::move(next_handles.value()),
                                                VkExtent2D { w, h });
        activateGeneration(*m_active);
        resetDirty();
        /* Stashed acquire fences reference retired submissions. */
        clearAcquireFds();
        return true;
    }

    constexpr VkFormat format() const { return VK_FORMAT_R8G8B8A8_UNORM; };

protected:
    atomic_& presented() override { return m_presented; };
    atomic_& ready() override { return m_ready; };
    atomic_& inprogress() override { return m_inprogress; };

private:
    struct Generation {
        Generation(std::array<VulkanExHandle, 3> next_handles, VkExtent2D next_extent)
            : handles(std::move(next_handles)), extent(next_extent) {
            int index = 0;
            for (auto& h : handles) {
                auto& handle  = h.handle;
                handle        = ExHandle(index++);
                handle.handle_type = h.image.handle_type;
                handle.width  = (i32)h.image.extent.width;
                handle.height = (i32)h.image.extent.height;
                handle.fd     = h.image.fd;
                handle.size   = h.image.mem_reqs.size;
                handle.drm_fourcc = h.image.drm_fourcc;
                handle.drm_modifier = h.image.drm_modifier;
                handle.n_planes = h.image.n_planes;
                handle.premultiplied = h.image.premultiplied;
                handle.planes = h.image.planes;
            }
        }

        std::array<VulkanExHandle, 3> handles;
        VkExtent2D                    extent;
    };

    void activateGeneration(Generation& generation) {
        m_presented  = &generation.handles[0].handle;
        m_ready      = &generation.handles[1].handle;
        m_inprogress = &generation.handles[2].handle;
    }

    mutable std::mutex                m_generation_mutex;
    std::unique_ptr<Generation>       m_active;
    atomic_                       m_presented { nullptr };
    atomic_                       m_ready { nullptr };
    atomic_                       m_inprogress { nullptr };
};

inline std::unique_ptr<VulkanExSwapchain> CreateExSwapchain(const Device& device,
                                                            uint          w,
                                                            uint          h,
                                                            VkImageTiling tiling,
                                                            ExternalFrameExportMode export_mode,
                                                            uint32_t export_drm_fourcc = 0,
                                                            std::span<const uint64_t> export_drm_modifiers = {},
                                                            ExternalFrameMemoryPreference memory_preference =
                                                                ExternalFrameMemoryPreference::Default) {
    auto handles = CreateExHandles(device, w, h, tiling, export_mode, export_drm_fourcc,
                                   export_drm_modifiers, memory_preference);
    if (!handles) return nullptr;
    return std::make_unique<VulkanExSwapchain>(std::move(*handles), VkExtent2D { w, h });
}

} // namespace vulkan
} // namespace wallpaper
