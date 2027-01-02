#pragma once
#include <string>
#include <cstdint>
#include <array>
#include <vector>
#include <memory>
#include <Eigen/Dense>

#include "WPPuppet.hpp"

namespace wallpaper
{

class WPShaderInfo;

namespace wpscene
{
class WPMaterial;
};
namespace fs
{
class VFS;
};

struct WPMdl {
    enum class MeshKind
    {
        Unknown,
        Static,
        StaticImage,
        Puppet,
    };

    i32 mdlv { 13 };
    i32 mdls { 1 };
    i32 mdla { 1 };
    MeshKind kind { MeshKind::Unknown };

    std::string source_path;
    std::string mat_json_file;
    struct StaticChunk {
        uint32_t                            chunk_info { 0 };
        std::string                         material_json_file;
        // Older static model formats can store a prefixed material table before the geometry bytes.
        // Scene model objects select one of those entries through their `skin` index, so the parser
        // keeps the full table here while material_json_file remains the default/fallback material.
        std::vector<std::string>            material_json_variants;
        uint32_t                            vertex_flag { 0 };
        uint32_t                            vertex_stride { 0 };
        uint32_t                            vertex_count { 0 };
        std::unique_ptr<float[]>            vertices;
        std::unique_ptr<uint32_t[]>         indices;
        uint32_t                            index_words { 0 };
        uint32_t                            index_element_bytes { 2 };
        std::array<float, 3>                bounds_min { 0.0f, 0.0f, 0.0f };
        std::array<float, 3>                bounds_max { 0.0f, 0.0f, 0.0f };
    };
    std::vector<StaticChunk> static_chunks;

    struct Vertex {
        std::array<float, 3>    position;
        std::array<float, 3>    normal;
        std::array<float, 4>    tangent;
        // Lighting skins the primary position, while PRELIGHTINGDUALVERTEX rasterizes the
        // authored auxiliary xyz stream unchanged. Assets without that stream use their primary
        // xyz in both attribute slots.
        std::array<float, 3>    prelighting_position;
        std::array<uint32_t, 4> blend_indices;
        std::array<float, 4>    weight;
        std::array<float, 2>    texcoord;
    };
    // The image chunk's info word is independent of the vertex layout and mask-part table; bit1
    // excludes direct skinning.
    uint32_t                            chunk_info { 0 };
    uint32_t                            vertex_flag { 0 };
    std::vector<Vertex>                  vertexs;
    std::vector<std::array<uint16_t, 3>> indices;
    // Vertex positions are stored in the MDL asset's puppet-local coordinate space.
    PuppetBounds3D asset_bounds;
    // Immutable union of the authored animation envelopes, also in puppet-local coordinates.
    // Runtime pose observation is intentionally not written back into this parsed asset contract.
    PuppetBounds3D authored_pose_bounds;

    struct Part {
        uint32_t id { 0 };
        uint32_t first_index { 0 };
        uint32_t index_count { 0 };
    };
    std::vector<Part> parts;

    struct MaskBlock {
        uint64_t              identity { 0 };
        uint32_t              flags { 0 };
        std::string           material;
        std::vector<uint32_t> clipped_part_indices;
        std::vector<uint32_t> source_part_indices;
    };
    std::vector<MaskBlock> masks;

    // std::vector<Eigen::Matrix<float, 3, 4>> bones;
    std::shared_ptr<WPPuppet> puppet;
    bool HasImagePrivateChunk() const {
        constexpr uint32_t kPrivateChunkMask = 1u << 1;
        return (chunk_info & kPrivateChunkMask) != 0;
    }
    bool HasImageBoneOpacity() const {
        constexpr uint32_t kBoneOpacityMask = 1u << 2;
        return HasImageSkinning() && (chunk_info & kBoneOpacityMask) != 0;
    }
    bool HasImageSkinning() const {
        // Image skinning requires vertex-layout bit23 and a nonempty live bone vector; the
        // filename or a static image mesh does not enable skinning.
        constexpr uint32_t kImageSkinningAttributeMask = 1u << 23;
        return kind == MeshKind::Puppet && (vertex_flag & kImageSkinningAttributeMask) != 0 &&
            puppet != nullptr && !puppet->bones.empty();
    }
    // combo
    // SKINNING = 1
    // BONECOUNT

    // input
    // uvec4 a_BlendIndices
    // vec4 a_BlendWeights
    // uniform mat4x3 g_Bones[BONECOUNT]
};

class SceneMesh;

class WPMdlParser {
public:
    enum class PuppetShaderRole { Image, PrelightingSource };
    static bool Parse(std::string_view path, fs::VFS&, WPMdl&);
    static bool ParseStaticModel(std::string_view path, fs::VFS&, WPMdl&,
                                 bool load_animation_data = false);

    static void AddPuppetShaderInfo(WPShaderInfo& info, const WPMdl& mdl);
    static void AddPuppetMatInfo(wpscene::WPMaterial& mat, const WPMdl& mdl,
                                 PuppetShaderRole role = PuppetShaderRole::Image);

    static void GenPuppetMesh(SceneMesh& mesh, const WPMdl& mdl);
    // Transfers the packed geometry to the mesh, retaining the material variants on the chunk.
    static void GenStaticMesh(SceneMesh& mesh, WPMdl::StaticChunk& chunk);
};

} // namespace wallpaper
