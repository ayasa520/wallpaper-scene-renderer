#pragma once

#include "Resource.hpp"
#include "SpecTexs.hpp"

#include <array>
#include <cassert>

namespace wallpaper::vulkan
{

// A scene draw binds its uniform block, optional data buffer and textures in set
// zero. Keep the payloads next to the writes so their pointers remain valid
// through a single driver call, including when a masked draw rebinds them.
class DrawDescriptors : NoCopy, NoMove {
public:
    void image(uint32_t binding, VkSampler sampler, VkImageView view,
               VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
        assert(m_count < m_writes.size());
        auto& info = m_images[m_count];
        info = { sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        m_writes[m_count++] = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = binding,
            .descriptorCount = 1,
            .descriptorType = type,
            .pImageInfo = &info,
        };
    }

    void uniform(uint32_t binding, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size) {
        writeBuffer(binding, buffer, offset, size, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    }

    void storage(uint32_t binding, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size) {
        writeBuffer(binding, buffer, offset, size, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    }

private:
    void writeBuffer(uint32_t binding, VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size,
                     VkDescriptorType type) {
        assert(m_count < m_writes.size());
        auto& info = m_buffers[type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? 1 : 0];
        info = { buffer, offset, size };
        m_writes[m_count++] = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = binding,
            .descriptorCount = 1,
            .descriptorType = type,
            .pBufferInfo = &info,
        };
    }

public:
    [[nodiscard]] bool bind(RenderingResources& resources, const PipelineParameters& pipeline) {
        if (!m_count) return true;
        if (auto& sets = pipeline.cached_state->descriptor_sets) {
            return sets->bind(resources.draw_index, resources.command, *pipeline.layout,
                              { m_writes.data(), m_count });
        }
        resources.command.PushDescriptorSetKHR(VK_PIPELINE_BIND_POINT_GRAPHICS,
                                               *pipeline.layout, 0, { m_writes.data(), m_count });
        return true;
    }

private:
    static constexpr size_t capacity = WE_GLTEX_NAMES.size() + 2;
    std::array<VkWriteDescriptorSet, capacity> m_writes;
    std::array<VkDescriptorImageInfo, capacity> m_images;
    std::array<VkDescriptorBufferInfo, 2> m_buffers;
    size_t m_count { 0 };
};

} // namespace wallpaper::vulkan
