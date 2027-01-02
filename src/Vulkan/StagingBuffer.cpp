#include "StagingBuffer.hpp"
#include <algorithm>
#include <cstring>
#include "Util.hpp"
#include "Device.hpp"

using namespace wallpaper::vulkan;

#define CHECK_REF(ref, act)                                                  \
    if (! ref) {                                                             \
        LOG_ERROR("stage ref not available, index %d", ref.m_virtual_index); \
        { act; }                                                             \
    }

StagingBuffer::StagingBuffer(const Device& d, VkDeviceSize size, VkBufferUsageFlags usage)
    : m_device(d), m_size_step(size), m_usage(usage) {}
StagingBuffer::~StagingBuffer() {}

namespace
{
std::optional<VmaBufferParameters> CreateGpuBuffer(VmaAllocator allocator, VkBufferUsageFlags usage,
                                                   std::size_t size) {
    do {
        VmaBufferParameters buffer;
        VkBufferCreateInfo  ci {
             .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
             .pNext = nullptr,
             .size  = size,
             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage,
        };
        buffer.req_size                  = ci.size;
        VmaAllocationCreateInfo vma_info = {};
        vma_info.usage                   = VMA_MEMORY_USAGE_GPU_ONLY;
        VVK_CHECK_ACT(break, vvk::CreateBuffer(allocator, ci, vma_info, buffer.handle));
        return buffer;
    } while (false);
    return std::nullopt;
}

// Small gaps include std140 padding and adjacent uniform blocks. Both
// buffers use the same offsets and the mapped copy is authoritative, so the
// gaps can travel in the same transfer without copying an entire mesh.
bool MergeCopy(VkBufferCopy& current, const VkBufferCopy& next) {
    constexpr VkDeviceSize max_gap = 256;
    const auto end = current.srcOffset + current.size;
    const auto next_end = next.srcOffset + next.size;
    if (next.srcOffset > end + max_gap || current.srcOffset > next_end + max_gap) return false;

    current.srcOffset = current.dstOffset = std::min(current.srcOffset, next.srcOffset);
    current.size = std::max(end, next_end) - current.srcOffset;
    return true;
}

} // namespace

void StagingBuffer::markDirty(VkDeviceSize offset, VkDeviceSize size) {
    if (!size) return;
    // Consecutive writes usually belong to the same draw. Merge only with
    // the last range here to keep a long series of uniform writes linear.
    const VkBufferCopy next { offset, offset, size };
    if (m_copies.empty() || !MergeCopy(m_copies.back(), next)) m_copies.push_back(next);
}

void StagingBuffer::coalesceDirtyRanges() {
    if (m_copies.size() < 2) return;
    std::ranges::sort(m_copies, {}, &VkBufferCopy::srcOffset);
    size_t last = 0;
    for (size_t i = 1; i < m_copies.size(); ++i) {
        if (!MergeCopy(m_copies[last], m_copies[i])) m_copies[++last] = m_copies[i];
    }
    m_copies.resize(last + 1);
}

StagingBuffer::VirtualBlock* StagingBuffer::newVirtualBlock(VkDeviceSize nsize) {
    auto it = std::find_if(m_virtual_blocks.begin(), m_virtual_blocks.end(), [nsize](auto& b) {
        return ! b.enabled && b.size >= nsize;
    });
    if (it == std::end(m_virtual_blocks)) {
        VkDeviceSize offset = m_virtual_blocks.empty()
                                  ? 0
                                  : m_virtual_blocks.back().offset + m_virtual_blocks.back().size;

        m_virtual_blocks.push_back({});
        it         = m_virtual_blocks.end() - 1;
        it->size   = nsize > m_size_step ? nsize : m_size_step;
        it->index  = (size_t)std::distance(m_virtual_blocks.begin(), it);
        it->offset = offset;
    }
    auto& block = *it;

    VmaVirtualBlockCreateInfo blockCreateInfo = {};
    blockCreateInfo.size                      = block.size;

    VVK_CHECK_ACT(return nullptr, vmaCreateVirtualBlock(&blockCreateInfo, &block.handle));
    block.enabled = true;

    LOG_INFO("new buffer block(%p), size: %d, index: %d / %d",
             this,
             block.size,
             block.index,
             m_virtual_blocks.size());
    return &block;
}

bool StagingBuffer::increaseBuf(VkDeviceSize additional_size) {
    VmaBufferParameters next;
    const auto old_size = m_stage_buf.req_size;
    if (!CreateStagingBuffer(m_device.vma_allocator(), old_size + additional_size, next,
                             VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT)) return false;

    std::memcpy(next.mappedData(), m_stage_buf.mappedData(), old_size);
    std::memset(next.mappedData() + old_size, 0, additional_size);
    m_stage_buf = std::move(next);
    m_gpu_buf = {};
    // The new GPU mirror has no copy of the earlier suballocations.
    m_copies.assign(1, VkBufferCopy { 0, 0, m_stage_buf.req_size });
    return true;
}

bool StagingBuffer::allocate() {
    // Only the vertex and dynamic buffers keep their mappings across frames.
    // Size these two allocations to the buffers instead of retaining a VMA block.
    if (!CreateStagingBuffer(m_device.vma_allocator(), m_size_step, m_stage_buf,
                             VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT)) return false;
    auto* block = newVirtualBlock(m_size_step);
    return block != nullptr;
}

void StagingBuffer::destroy() {
    for (auto& block : m_virtual_blocks) {
        if (block.enabled) {
            vmaClearVirtualBlock(block.handle);
            vmaDestroyVirtualBlock(block.handle);
        }
    }
    m_virtual_blocks.clear();

    m_stage_buf = {};
    m_gpu_buf   = {};
    m_copies.clear();
}

bool StagingBuffer::allocateSubRef(VkDeviceSize size, StagingBufferRef& ref,
                                   VkDeviceSize alignment) {
    VkResult                       result;
    VmaVirtualAllocationCreateInfo allocCreateInfo = {};
    allocCreateInfo.size                           = size;
    allocCreateInfo.alignment                      = alignment;

    VmaVirtualAllocation allocation;
    VkDeviceSize         offset;

    auto setRef = [&offset, &allocation, size](StagingBufferRef& ref, VirtualBlock& block) {
        ref.size   = size;
        ref.offset = offset + block.offset;

        ref.m_allocation    = allocation;
        ref.m_virtual_index = block.index;
    };

    for (auto& block : m_virtual_blocks) {
        if (block.enabled && block.size >= size) {
            if (auto res = vmaVirtualAllocate(block.handle, &allocCreateInfo, &allocation, &offset);
                res == VK_SUCCESS) {
                setRef(ref, block);
                return true;
            }
        }
    }

    auto  old_block_num = m_virtual_blocks.size();
    auto* p_block       = newVirtualBlock(size);
    if (p_block == nullptr) return false;

    auto& block = *p_block;
    if (old_block_num < m_virtual_blocks.size()) {
        if (! increaseBuf(block.size)) {
            auto& block = m_virtual_blocks.back();
            vmaClearVirtualBlock(block.handle);
            vmaDestroyVirtualBlock(block.handle);
            m_virtual_blocks.pop_back();
            LOG_ERROR("increase buf failed, pop_back block, current: %d", m_virtual_blocks.size());
            return false;
        }
    }
    VVK_CHECK_BOOL_RE(vmaVirtualAllocate(block.handle, &allocCreateInfo, &allocation, &offset));
    setRef(ref, block);
    return true;
}
void StagingBuffer::unallocateSubRef(StagingBufferRef& ref) {
    if (!ref) return;
    if (ref.m_virtual_index < m_virtual_blocks.size()) {
        auto& block = m_virtual_blocks[ref.m_virtual_index];
        vmaVirtualFree(block.handle, ref.m_allocation);
        if (block.enabled && vmaIsVirtualBlockEmpty(block.handle)) {
            vmaDestroyVirtualBlock(block.handle);
            block.handle  = VK_NULL_HANDLE;
            block.enabled = false;
        }
    } else {
        LOG_ERROR("unallocate stagingbuffer failed: wrong index %d", ref.m_virtual_index);
    }
    // Resource-only refreshes can tear down and immediately retry a pass when text-backed effect
    // geometry changes. Clearing the ref after the virtual allocation is released makes repeated
    // cleanup idempotent instead of allowing a stale VMA handle to be freed twice.
    ref.size = 0;
    ref.offset = 0;
    ref.m_allocation = VK_NULL_HANDLE;
    ref.m_virtual_index = 0;
}

bool StagingBuffer::writeToBuf(const StagingBufferRef& ref, std::span<const uint8_t> data,
                               size_t offset) {
    CHECK_REF(ref, return false);

    const auto size = std::min<VkDeviceSize>(ref.size - offset, data.size());
    std::copy_n(data.begin(), size, m_stage_buf.mappedData() + ref.offset + offset);
    markDirty(ref.offset + offset, size);
    return true;
}

bool StagingBuffer::writeStridedFloats(const StagingBufferRef& ref, std::span<const float> data,
                                       size_t offset, size_t stride) {
    CHECK_REF(ref, return false);
    if (stride < sizeof(float) || offset > ref.size || data.size() > (ref.size - offset) / stride)
        return false;

    // The mapped mirror owns all bytes, including the existing padding between
    // lanes. Preserve those bytes and schedule one transfer for the entire array.
    auto* dst = m_stage_buf.mappedData() + ref.offset + offset;
    for (size_t i = 0; i < data.size(); ++i) {
        std::memcpy(dst + i * stride, &data[i], sizeof(float));
    }
    markDirty(ref.offset + offset, data.size() * stride);
    return true;
}

bool StagingBuffer::fillBuf(const StagingBufferRef& ref, size_t offset, size_t size, uint8_t c) {
    CHECK_REF(ref, return false);

    size = std::min<VkDeviceSize>(ref.size - offset, size);
    std::fill_n(m_stage_buf.mappedData() + ref.offset + offset, size, c);
    markDirty(ref.offset + offset, size);
    return true;
}

bool StagingBuffer::recordUpload(vvk::CommandBuffer& cmd) {
    if (! m_gpu_buf.handle) {
        if (auto opt = CreateGpuBuffer(m_device.vma_allocator(), m_usage, m_stage_buf.req_size);
            opt.has_value()) {
            m_gpu_buf = std::move(opt.value());
        } else
            return false;
    }
    if (m_copies.empty()) return true;
    coalesceDirtyRanges();
    cmd.CopyBuffer(*m_stage_buf.handle, *m_gpu_buf.handle, m_copies);

    // One transfer covers the disjoint regions. Make writes visible to
    // index and vertex fetch, and to each shader stage reading a uniform.
    VkPipelineStageFlags readers = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
    VkAccessFlags access = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT;
    if (m_usage & (VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
        if (m_usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) access |= VK_ACCESS_UNIFORM_READ_BIT;
        if (m_usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) access |= VK_ACCESS_SHADER_READ_BIT;
        readers |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        if (m_device.features().geometryShader) readers |= VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT;
    }
    const VkBufferMemoryBarrier barrier {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = access,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = *m_gpu_buf.handle,
        .offset = m_copies.front().dstOffset,
        .size = m_copies.back().dstOffset + m_copies.back().size - m_copies.front().dstOffset,
    };
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, readers, 0, barrier);
    m_copies.clear();
    return true;
}

VkBuffer StagingBuffer::gpuBuf() const { return *m_gpu_buf.handle; }

VkDeviceSize StagingBuffer::stageBytes() const {
    return m_stage_buf.handle ? m_stage_buf.handle.AllocationSize() : 0;
}

VkDeviceSize StagingBuffer::gpuBytes() const {
    return m_gpu_buf.handle ? m_gpu_buf.handle.AllocationSize() : 0;
}

VkDeviceSize StagingBuffer::trackedBytes() const {
    return stageBytes() + gpuBytes();
}

size_t StagingBuffer::blockCount() const {
    return m_virtual_blocks.size();
}
