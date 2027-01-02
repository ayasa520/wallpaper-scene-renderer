#pragma once
#include "Core/MapSet.hpp"
#include "Instance.hpp"
#include "ShaderComp.hpp"

namespace wallpaper
{
namespace vulkan
{

struct ShaderReflected {
    struct BlockedUniform {
        int    block_index;
        uint   offset;
        size_t size { 0 };
        size_t num { 1 }; // for array,vector,matrix
    };
    struct Block {
        int         index;
        uint        size;
        std::string name;

        StringMap<BlockedUniform> member_map;
    };
    std::vector<Block> blocks;

    Map<std::string, VkDescriptorSetLayoutBinding> binding_map;

    // Union of uniform-member accesses across stages, independent of the buffer layout.
    // Unused members still occupy their reflected offsets but do not declare live controls.
    Set<std::string> accessed_uniforms;

    struct Input {
        uint     location;
        VkFormat format;
    };
    Map<std::string, Input> input_location_map;
};

struct ShaderProgram {
    std::vector<std::shared_ptr<const ShaderSpv>> stages;
    ShaderReflected reflection;
    // Preprocessing can retain a sampler that the compiler optimizes out.
    Set<uint> active_tex_slots;
    Set<uint> sampled_tex_slots;
};

bool GenReflect(std::span<const std::vector<uint>> codes, std::vector<Uni_ShaderSpv>& spvs,
                ShaderReflected& ref);
} // namespace vulkan
} // namespace wallpaper
