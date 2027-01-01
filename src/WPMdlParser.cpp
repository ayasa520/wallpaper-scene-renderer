#include "WPMdlParser.hpp"
#include "Fs/VFS.h"
#include "Fs/IBinaryStream.h"
#include "Fs/MemBinaryStream.h"
#include "WPCommon.hpp"
#include "WPJson.hpp"
#include "Utils/Logging.h"
#include "Scene/SceneMesh.h"
#include "SpecTexs.hpp"
#include "wpscene/WPMaterial.h"
#include "WPShaderParser.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>

using namespace wallpaper;

namespace
{
constexpr uint32_t kStaticPositionTexcoordFlag = 9;
constexpr uint32_t kStaticNormalFlag           = 11;
constexpr uint32_t kStaticTangentSpaceFlag     = 15;
constexpr uint32_t kStaticTangentSpaceSecondUvFlag = 39;
constexpr uint32_t kStaticPositionTexcoordFloats = 5;
constexpr uint32_t kStaticNormalFloats           = 8;
constexpr uint32_t kStaticTangentSpaceFloats     = 12;
constexpr uint32_t kStaticTangentSpaceSecondUvFloats = 14;
constexpr uint32_t kStaticTriangleIndexBytes     = 2 * 3;
constexpr uint32_t kStaticSkinnedAttributeMask   = 0x01800000;
constexpr uint32_t kStaticSkinFloats             = 8;
constexpr uint32_t kStaticWideIndexFlag          = 1;
constexpr uint32_t kStaticExtraFieldFlag         = 2;
constexpr uint32_t kVertexNormalMask             = 0x00000002;
constexpr uint32_t kVertexTangentMask            = 0x00000004;

std::optional<WPPuppet::TranslationSpring> ReadTranslationSpring(const nlohmann::json& config) {
    if (!ReadJsonLiteralBoolean(config, "se", false)) return std::nullopt;

    // Translation springs have their own world-space state and integration parameters.
    // Other simulation modes and constraints cannot be represented by this state, so they
    // must not accidentally activate a partial translation simulation.
    if (!ReadJsonLiteralBoolean(config, "t", false)) return std::nullopt;
    for (const char* field : {"r", "re", "ge", "ik", "ikce", "lt", "la"}) {
        if (ReadJsonLiteralBoolean(config, field, false)) {
            LOG_INFO("puppet translation spring has unsupported mode or constraint '%s'", field);
            return std::nullopt;
        }
    }
    // Axis booleans enable motion; a complete true triplet is an unconstrained spring.
    // The axis group takes effect only when all three literal booleans are present.
    // Rotation is disabled on this path, so its saved axis options do not constrain
    // translation. A disabled translation axis needs a different integration step.
    constexpr std::array translation_axes {"tax", "tay", "taz"};
    const bool has_translation_axes = std::all_of(
        translation_axes.begin(), translation_axes.end(), [&](const char* field) {
            const auto value = config.find(field);
            return value != config.end() && value->is_boolean();
        });
    if (has_translation_axes) {
        for (const char* field : translation_axes) {
            if (!config[field].get<bool>()) {
                LOG_INFO("puppet translation spring has unsupported disabled axis '%s'", field);
                return std::nullopt;
            }
        }
    }
    for (const char* field : {"ts", "tf", "ti", "tm"}) {
        const auto value = config.find(field);
        if (value == config.end() || !value->is_number() ||
            !std::isfinite(value->get<float>())) {
            LOG_INFO("puppet translation spring requires numeric parameter '%s'", field);
            return std::nullopt;
        }
    }
    return WPPuppet::TranslationSpring {
        .stiffness = config["ts"].get<float>(),
        .friction = config["tf"].get<float>(),
        .response = 1.0f - config["ti"].get<float>() / 100.0f,
        .max_distance = config["tm"].get<float>(),
    };
}

std::optional<WPPuppet::RotationSimulation> ReadRotationSimulation(const nlohmann::json& config) {
    const bool rigid = ReadJsonLiteralBoolean(config, "re", false);
    if ((!rigid && !ReadJsonLiteralBoolean(config, "se", false)) ||
        !ReadJsonLiteralBoolean(config, "r", false)) return std::nullopt;
    // Spring and rigid rotation retain the same angular velocity and relative orientation.
    // Rigid mode omits the spring's restoring force. Combined translation/rotation, torque
    // limits and axis locks require different state transitions and remain separate modes.
    for (const char* field : {"t", "ik", "ikce", "lt",
                              "tax", "tay", "taz", "rax", "ray", "raz"}) {
        if (ReadJsonLiteralBoolean(config, field, false)) {
            LOG_INFO("puppet rotation simulation has unsupported mode or constraint '%s'", field);
            return std::nullopt;
        }
    }
    for (const char* field : {"rf", "ri"}) {
        const auto value = config.find(field);
        if (value == config.end() || !value->is_number() ||
            !std::isfinite(value->get<float>())) {
            LOG_INFO("puppet rotation simulation requires numeric parameter '%s'", field);
            return std::nullopt;
        }
    }
    std::optional<float> restoring_stiffness;
    if (!rigid) {
        const auto stiffness = config.find("rs");
        if (stiffness == config.end() || !stiffness->is_number() ||
            !std::isfinite(stiffness->get<float>())) {
            LOG_INFO("puppet rotation spring requires numeric parameter 'rs'");
            return std::nullopt;
        }
        restoring_stiffness = stiffness->get<float>();
    }
    Eigen::Vector3f tip;
    const auto value = config.find("tp");
    if (value == config.end() || !ReadJsonFloatVectorValue(*value, {tip.data(), 3}) ||
        !tip.allFinite() || tip.squaredNorm() == 0.0f) {
        LOG_INFO("puppet rotation simulation requires a nonzero finite tip");
        return std::nullopt;
    }
    std::optional<WPPuppet::RotationLimits> limits;
    if (ReadJsonLiteralBoolean(config, "la", false)) {
        WPPuppet::RotationLimits bounds;
        const auto minimum = config.find("lamin");
        const auto maximum = config.find("lamax");
        if (minimum == config.end() || maximum == config.end() ||
            !ReadJsonFloatVectorValue(*minimum, {bounds.minimum.data(), 3}) ||
            !ReadJsonFloatVectorValue(*maximum, {bounds.maximum.data(), 3}) ||
            !bounds.minimum.allFinite() || !bounds.maximum.allFinite()) {
            LOG_INFO("puppet rotation simulation requires finite angle limits");
            return std::nullopt;
        }
        limits = bounds;
    }
    std::optional<WPPuppet::RotationGravity> gravity;
    if (ReadJsonLiteralBoolean(config, "ge", false)) {
        WPPuppet::RotationGravity parameters;
        const auto direction = config.find("gd");
        const auto mass = config.find("m");
        if (direction == config.end() || mass == config.end() || !mass->is_number() ||
            !ReadJsonFloatVectorValue(*direction, {parameters.direction.data(), 3}) ||
            !parameters.direction.allFinite() || !std::isfinite(mass->get<float>())) {
            LOG_INFO("puppet rotation simulation requires finite gravity direction and mass");
            return std::nullopt;
        }
        parameters.mass = mass->get<float>();
        gravity = parameters;
    }
    return WPPuppet::RotationSimulation {
        .restoring_stiffness = restoring_stiffness,
        .friction = config["rf"].get<float>(),
        .response = 1.0f - config["ri"].get<float>() / 100.0f,
        .tip = tip,
        .limits = limits,
        .gravity = gravity,
    };
}

enum class StaticHeaderFieldRole
{
    Reserved,
    MaterialPathCount,
    GeometryChunkCount,
    GeometryAndMaterialPathCount,
};

enum class StaticMaterialPathLayout
{
    InterleavedPerChunk,
    PrefixedSkinVariantTable,
};

enum class StaticChunkLayout
{
    LegacyReservedVertexBlock,
    // Versions 15 and 16: each chunk starts with an info word (plus one extra word when its
    // bit 1 is set) and its own vertex flag, then the vertex and index blobs. There are no
    // bounds floats and no trailing aux/part/record data; bounds come from the vertices.
    PerChunkVertexFlag,
    Version23Chunk,
};

struct StaticMdlFormat {
    int32_t                  version { 0 };
    StaticHeaderFieldRole    second_field { StaticHeaderFieldRole::Reserved };
    StaticHeaderFieldRole    third_field { StaticHeaderFieldRole::GeometryChunkCount };
    StaticMaterialPathLayout material_layout { StaticMaterialPathLayout::InterleavedPerChunk };
    StaticChunkLayout        chunk_layout { StaticChunkLayout::LegacyReservedVertexBlock };
};

struct StaticMdlHeader {
    uint32_t mdl_flag { 0 };
    uint32_t reserved { 0 };
    uint32_t material_path_count { 0 };
    uint32_t geometry_chunk_count { 0 };
    StaticMaterialPathLayout material_layout { StaticMaterialPathLayout::InterleavedPerChunk };
    StaticChunkLayout        chunk_layout { StaticChunkLayout::LegacyReservedVertexBlock };

    bool HasPrefixedMaterialTable() const {
        return material_layout == StaticMaterialPathLayout::PrefixedSkinVariantTable;
    }

    bool UsesSkinVariantMaterials() const {
        return material_layout == StaticMaterialPathLayout::PrefixedSkinVariantTable;
    }

    bool UsesVersion23Chunks() const {
        return chunk_layout == StaticChunkLayout::Version23Chunk;
    }

    bool UsesPerChunkVertexFlag() const {
        return chunk_layout == StaticChunkLayout::PerChunkVertexFlag;
    }

    // Formats whose header material count is the number of material strings stored inside every
    // chunk (the first one names the chunk material), as opposed to one interleaved string per
    // chunk or a prefixed table before the chunks.
    bool ReadsMaterialStringsPerChunk() const {
        return UsesVersion23Chunks() || UsesPerChunkVertexFlag();
    }
};

constexpr std::array<StaticMdlFormat, 6> kStaticMdlFormats {{
    { 4,
      StaticHeaderFieldRole::MaterialPathCount,
      StaticHeaderFieldRole::GeometryChunkCount,
      StaticMaterialPathLayout::PrefixedSkinVariantTable,
      StaticChunkLayout::LegacyReservedVertexBlock },
    { 14,
      StaticHeaderFieldRole::Reserved,
      StaticHeaderFieldRole::GeometryAndMaterialPathCount,
      StaticMaterialPathLayout::InterleavedPerChunk,
      StaticChunkLayout::LegacyReservedVertexBlock },
    { 15,
      StaticHeaderFieldRole::MaterialPathCount,
      StaticHeaderFieldRole::GeometryChunkCount,
      StaticMaterialPathLayout::InterleavedPerChunk,
      StaticChunkLayout::PerChunkVertexFlag },
    { 16,
      StaticHeaderFieldRole::MaterialPathCount,
      StaticHeaderFieldRole::GeometryChunkCount,
      StaticMaterialPathLayout::InterleavedPerChunk,
      StaticChunkLayout::PerChunkVertexFlag },
    { 23,
      StaticHeaderFieldRole::MaterialPathCount,
      StaticHeaderFieldRole::GeometryChunkCount,
      StaticMaterialPathLayout::InterleavedPerChunk,
      StaticChunkLayout::Version23Chunk },
    { 26,
      StaticHeaderFieldRole::MaterialPathCount,
      StaticHeaderFieldRole::GeometryChunkCount,
      StaticMaterialPathLayout::InterleavedPerChunk,
      StaticChunkLayout::Version23Chunk },
}};

bool CanReadBytes(const fs::IBinaryStream& f, uint64_t byte_count);
bool ReadBoundedString(fs::IBinaryStream& f, std::string& value,
                       idx end = std::numeric_limits<idx>::max());

std::optional<WPPuppet::PlayMode> ToPlayMode(std::string_view m) {
    if (m == "loop" || m.empty()) return WPPuppet::PlayMode::Loop;
    if (m == "mirror") return WPPuppet::PlayMode::Mirror;
    if (m == "single") return WPPuppet::PlayMode::Single;

    LOG_ERROR("unknown puppet animation play mode '%.*s'", static_cast<int>(m.size()), m.data());
    return std::nullopt;
}

int32_t SeekNextMDLVersion(fs::IBinaryStream& f, std::string_view prefix) {
    const auto start = f.Tell();
    const auto end = f.Size();
    for (auto pos = start; pos + 9 <= end; ++pos) {
        f.SeekSet(pos);
        auto ver = ReadVersion(prefix, f);
        if (ver > 0)
            return ver;
    }
    f.SeekSet(start);
    return 0;
}

bool SeekNextMDLSection(fs::IBinaryStream& f, std::span<const std::string_view> prefixes) {
    const auto start = f.Tell();
    const auto end = f.Size();
    idx best_pos = -1;
    for (const auto prefix : prefixes) {
        for (auto pos = start; pos + 9 <= end; ++pos) {
            f.SeekSet(pos);
            auto ver = ReadVersion(prefix, f);
            if (ver > 0) {
                if (best_pos < 0 || pos < best_pos)
                    best_pos = pos;
                break;
            }
        }
    }
    if (best_pos >= 0) {
        f.SeekSet(best_pos);
        return true;
    }
    f.SeekSet(start);
    return false;
}

uint32_t StaticAttributeFlag(uint32_t mdl_flag) { return mdl_flag & 0xffu; }

bool StaticVertexHasSkinAttributes(uint32_t mdl_flag) {
    return (mdl_flag & kStaticSkinnedAttributeMask) != 0;
}

uint32_t StaticAttributeFloatCount(uint32_t mdl_flag) {
    switch (StaticAttributeFlag(mdl_flag)) {
    case kStaticPositionTexcoordFlag: return kStaticPositionTexcoordFloats;
    case kStaticNormalFlag: return kStaticNormalFloats;
    case kStaticTangentSpaceFlag: return kStaticTangentSpaceFloats;
    case kStaticTangentSpaceSecondUvFlag: return kStaticTangentSpaceSecondUvFloats;
    default: return 0;
    }
}

constexpr std::array<uint32_t, 26> kOfficialVertexMasks {{
    0x00000001, 0x00010000, 0x02000000, 0x00000002, 0x00000004, 0x00800000,
    0x01000000, 0x00000008, 0x00000010, 0x00000020, 0x00000040, 0x00000080,
    0x00000100, 0x00000200, 0x00000400, 0x00000800, 0x00001000, 0x00002000,
    0x00004000, 0x00020000, 0x00040000, 0x00080000, 0x00100000, 0x00200000,
    0x00400000, 0x00008000,
}};
constexpr std::array<uint32_t, 26> kOfficialVertexSizes {{
    12, 16, 12, 12, 16, 16, 16, 8, 12, 16, 8, 12, 16, 8, 12, 16, 8, 12, 16, 8, 12, 16, 8, 12, 16, 16,
}};

uint32_t OfficialVertexStride(uint32_t mdl_flag) {
    // Attribute bits are independent; stride is the sum of each set bit's payload size
    // in table order. Known scene flags (9, 11, 15, 39, and the skinned 0x0180000F
    // variant) match the older exact-flag float counts used to unpack vertices.
    uint32_t stride = 0;
    for (size_t i = 0; i < kOfficialVertexMasks.size(); i++) {
        if ((mdl_flag & kOfficialVertexMasks[i]) != 0) stride += kOfficialVertexSizes[i];
    }
    return stride;
}

const char* OfficialVertexAttrName(uint32_t mask) {
    switch (mask) {
    case 0x00000001: return WE_IN_POSITION.data();
    case 0x00000002: return WE_IN_NORMAL.data();
    case 0x00000004: return WE_IN_TANGENT4.data();
    case 0x00800000: return WE_IN_BLENDINDICES.data();
    case 0x01000000: return WE_IN_BLENDWEIGHTS.data();
    case 0x00000008: return WE_IN_TEXCOORD.data();
    case 0x00000020: return WE_IN_TEXCOORDVEC4.data();
    default: return nullptr;
    }
}

VertexType OfficialVertexAttrType(uint32_t mask, uint32_t size) {
    if (mask == 0x00800000) return VertexType::UINT4;
    switch (size) {
    case 8: return VertexType::FLOAT2;
    case 12: return VertexType::FLOAT3;
    default: return VertexType::FLOAT4;
    }
}

std::vector<SceneVertexArray::SceneVertexAttribute>
BuildOfficialStaticVertexAttributes(uint32_t mdl_flag) {
    std::vector<SceneVertexArray::SceneVertexAttribute> attrs;
    usize offset            = 0;
    usize texcoord_vec4_off = 0;
    bool  has_texcoord      = false;
    bool  has_texcoord_c2   = false;
    bool  has_texcoord_vec4 = false;

    for (size_t i = 0; i < kOfficialVertexMasks.size(); i++) {
        const uint32_t mask = kOfficialVertexMasks[i];
        if ((mdl_flag & mask) == 0) continue;
        const uint32_t size = kOfficialVertexSizes[i];
        SceneVertexArray::SceneVertexAttribute attr;
        attr.padding = false;
        attr.type    = OfficialVertexAttrType(mask, size);
        if (const char* name = OfficialVertexAttrName(mask); name != nullptr) {
            attr.name = name;
        } else {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "_mdl_0x%08x", mask);
            attr.name = buf;
        }
        if (attr.name == WE_IN_TEXCOORD) {
            has_texcoord = true;
        } else if (attr.name == WE_IN_TEXCOORDC2) {
            has_texcoord_c2 = true;
        } else if (attr.name == WE_IN_TEXCOORDVEC4) {
            has_texcoord_vec4 = true;
            texcoord_vec4_off = offset;
        }
        attrs.push_back(std::move(attr));
        offset += size;
    }

    auto add_alias = [&](std::string_view name, VertexType type, usize byte_offset) {
        SceneVertexArray::SceneVertexAttribute alias;
        alias.name              = std::string(name);
        alias.type              = type;
        alias.padding           = false;
        alias.alias             = true;
        alias.alias_byte_offset = byte_offset;
        attrs.push_back(std::move(alias));
    };
    // Flag 39 stores a_TexCoordVec4 instead of a_TexCoord. generic4 still declares
    // a_TexCoord; LIGHTMAP generic declares a_TexCoordVec4. Aliases share the file slot
    // and do not add stride. Flag 15 has only the 8-byte a_TexCoord at the end of 48 B.
    if (has_texcoord_vec4) {
        if (! has_texcoord)
            add_alias(WE_IN_TEXCOORD, VertexType::FLOAT2, texcoord_vec4_off);
        if (! has_texcoord_c2)
            add_alias(WE_IN_TEXCOORDC2, VertexType::FLOAT2, texcoord_vec4_off + 8);
    }
    return attrs;
}

uint32_t StaticVertexFloatCount(uint32_t mdl_flag) {
    const uint32_t attribute_floats = StaticAttributeFloatCount(mdl_flag);
    if (attribute_floats == 0) return 0;
    return attribute_floats + (StaticVertexHasSkinAttributes(mdl_flag) ? kStaticSkinFloats : 0);
}

const StaticMdlFormat* FindStaticMdlFormat(int32_t mdl_version) {
    const auto it = std::find_if(kStaticMdlFormats.begin(),
                                 kStaticMdlFormats.end(),
                                 [mdl_version](const StaticMdlFormat& format) {
                                     return format.version == mdl_version;
                                 });
    return it != kStaticMdlFormats.end() ? &*it : nullptr;
}

void ApplyStaticHeaderField(StaticMdlHeader& header,
                            StaticHeaderFieldRole role,
                            uint32_t value) {
    switch (role) {
    case StaticHeaderFieldRole::Reserved:
        header.reserved = value;
        break;
    case StaticHeaderFieldRole::MaterialPathCount:
        header.material_path_count = value;
        break;
    case StaticHeaderFieldRole::GeometryChunkCount:
        header.geometry_chunk_count = value;
        break;
    case StaticHeaderFieldRole::GeometryAndMaterialPathCount:
        header.geometry_chunk_count = value;
        header.material_path_count  = value;
        break;
    }
}

bool ReadStaticMdlHeader(fs::IBinaryStream& f,
                         int32_t            mdl_version,
                         std::string_view   path,
                         StaticMdlHeader&   header) {
    header.mdl_flag = f.ReadUint32();
    const uint32_t second_header_field = f.ReadUint32();
    const uint32_t third_header_field  = f.ReadUint32();

    const auto* format = FindStaticMdlFormat(mdl_version);
    if (format == nullptr) {
        LOG_ERROR("static mdl unsupported header version path='%.*s' version=%d flag=%u raw-field-1=%u "
                  "raw-field-2=%u",
                  static_cast<int>(path.size()),
                  path.data(),
                  mdl_version,
                  header.mdl_flag,
                  second_header_field,
                  third_header_field);
        return false;
    }

    // The static MDL header has only two numeric slots after the vertex flag, but those slots have
    // different meanings across format versions. A small format descriptor keeps the parse policy
    // data-driven and prevents version-specific branches from leaking into the chunk reader.
    header.material_layout = format->material_layout;
    header.chunk_layout    = format->chunk_layout;
    ApplyStaticHeaderField(header, format->second_field, second_header_field);
    ApplyStaticHeaderField(header, format->third_field, third_header_field);
    return true;
}

std::vector<std::string> ReadPrefixedStaticMaterialPaths(fs::IBinaryStream& f,
                                                         const StaticMdlHeader& header) {
    std::vector<std::string> material_paths;
    if (! header.HasPrefixedMaterialTable()) return material_paths;

    material_paths.reserve(header.material_path_count);
    for (uint32_t material_index = 0; material_index < header.material_path_count;
         material_index++) {
        // Prefixed material tables belong to the model header, not to individual chunk byte blocks.
        // Reading the whole table up front lets the chunk reader stay focused on geometry bytes and
        // lets the scene material resolver apply the skin index later.
        material_paths.push_back(f.ReadStr());
    }
    return material_paths;
}

std::string ReadStaticChunkMaterialPath(fs::IBinaryStream& f,
                                        const StaticMdlHeader& header,
                                        const std::vector<std::string>& prefixed_material_paths,
                                        uint32_t chunk_index) {
    if (! header.HasPrefixedMaterialTable()) return f.ReadStr();

    // For prefixed material tables, the first entries are valid fallback materials for geometry
    // chunks, while the full table is retained as skin variants on the chunk. The invariant below
    // is validated before parsing begins so this index is stable and version-agnostic.
    return prefixed_material_paths[chunk_index];
}

void UpdateStaticBounds(WPMdl::StaticChunk& chunk) {
    const uint32_t stride = chunk.vertex_stride;
    if (stride < 12 || chunk.vertex_blob.size() < stride) return;

    const size_t count = chunk.vertex_blob.size() / stride;
    const float* first = reinterpret_cast<const float*>(chunk.vertex_blob.data());
    chunk.bounds_min   = { first[0], first[1], first[2] };
    chunk.bounds_max   = chunk.bounds_min;
    for (size_t i = 0; i < count; ++i) {
        const float* vertex =
            reinterpret_cast<const float*>(chunk.vertex_blob.data() + i * stride);
        for (uint j = 0; j < 3; j++) {
            chunk.bounds_min[j] = std::min(chunk.bounds_min[j], vertex[j]);
            chunk.bounds_max[j] = std::max(chunk.bounds_max[j], vertex[j]);
        }
    }
}

bool ReadStaticChunk(fs::IBinaryStream& f,
                     uint32_t          mdl_flag,
                     std::string       material_json_file,
                     WPMdl::StaticChunk& chunk) {
    const uint32_t vertex_float_count = StaticVertexFloatCount(mdl_flag);
    if (vertex_float_count == 0) {
        LOG_ERROR("static mdl has unknown vertex flag %u before material '%s'",
                  mdl_flag,
                  material_json_file.c_str());
        return false;
    }

    f.ReadInt32(); // Static MDLV0014 chunks carry a reserved zero before the vertex byte block.

    const uint32_t vertex_size = f.ReadUint32();
    const uint32_t vertex_stride = vertex_float_count * sizeof(float);
    if (vertex_size == 0 || vertex_size % vertex_stride != 0) {
        LOG_ERROR("static mdl material '%s' has unsupported vertex byte size %u for stride %u",
                  material_json_file.c_str(),
                  vertex_size,
                  vertex_stride);
        return false;
    }

    chunk.material_json_file = std::move(material_json_file);
    chunk.vertex_flag        = mdl_flag;
    chunk.vertex_stride      = vertex_stride;
    chunk.vertex_blob.resize(vertex_size);
    if (f.Read(chunk.vertex_blob.data(), vertex_size) != vertex_size) {
        LOG_ERROR("static mdl material '%s' vertex blob is truncated",
                  chunk.material_json_file.c_str());
        return false;
    }

    const uint32_t indices_size = f.ReadUint32();
    if (indices_size == 0 || indices_size % kStaticTriangleIndexBytes != 0) {
        LOG_ERROR("static mdl material '%s' has unsupported index byte size %u",
                  chunk.material_json_file.c_str(),
                  indices_size);
        return false;
    }

    chunk.indices.resize(indices_size / kStaticTriangleIndexBytes);
    for (auto& index : chunk.indices) {
        for (auto& v : index) v = f.ReadUint16();
    }
    UpdateStaticBounds(chunk);
    return true;
}

bool SkipSizedBlob(fs::IBinaryStream& f, uint32_t chunk_index, std::string_view path,
                   std::string_view material, const char* field) {
    if (! CanReadBytes(f, sizeof(uint32_t))) {
        LOG_ERROR("static mdl v23 chunk %u %s size is truncated: path='%.*s' material='%s'",
                  chunk_index,
                  field,
                  static_cast<int>(path.size()),
                  path.data(),
                  material.data());
        return false;
    }
    const uint32_t byte_size = f.ReadUint32();
    if (! CanReadBytes(f, byte_size) || ! f.SeekCur(static_cast<idx>(byte_size))) {
        LOG_ERROR("static mdl v23 chunk %u %s payload is truncated: path='%.*s' material='%s' "
                  "bytes=%u",
                  chunk_index,
                  field,
                  static_cast<int>(path.size()),
                  path.data(),
                  material.data(),
                  byte_size);
        return false;
    }
    return true;
}

bool SkipStaticV23ChunkTail(fs::IBinaryStream& f, uint32_t chunk_index, std::string_view path,
                            const std::string& material, size_t vertex_count) {
    if (! CanReadBytes(f, 2)) {
        LOG_ERROR("static mdl v23 chunk %u aux/part flags are truncated: path='%.*s' "
                  "material='%s'",
                  chunk_index,
                  static_cast<int>(path.size()),
                  path.data(),
                  material.c_str());
        return false;
    }

    const uint8_t has_aux = f.ReadUint8();
    if (has_aux > 1) {
        LOG_ERROR("static mdl v23 chunk %u has invalid aux flag %u: path='%.*s' material='%s'",
                  chunk_index,
                  has_aux,
                  static_cast<int>(path.size()),
                  path.data(),
                  material.c_str());
        return false;
    }
    if (has_aux != 0) {
        if (! CanReadBytes(f, sizeof(uint32_t))) {
            LOG_ERROR("static mdl v23 chunk %u aux header is truncated: path='%.*s' "
                      "material='%s'",
                      chunk_index,
                      static_cast<int>(path.size()),
                      path.data(),
                      material.c_str());
            return false;
        }
        f.ReadUint32();
        if (! SkipSizedBlob(f, chunk_index, path, material, "aux-positions")) return false;
    }

    const uint8_t has_parts = f.ReadUint8();
    if (has_parts > 1) {
        LOG_ERROR("static mdl v23 chunk %u has invalid part flag %u: path='%.*s' material='%s'",
                  chunk_index,
                  has_parts,
                  static_cast<int>(path.size()),
                  path.data(),
                  material.c_str());
        return false;
    }
    if (has_parts != 0 && ! SkipSizedBlob(f, chunk_index, path, material, "parts")) {
        return false;
    }

    if (! CanReadBytes(f, sizeof(uint32_t))) {
        LOG_ERROR("static mdl v23 chunk %u record count is truncated: path='%.*s' material='%s'",
                  chunk_index,
                  static_cast<int>(path.size()),
                  path.data(),
                  material.c_str());
        return false;
    }
    const uint32_t rec_count = f.ReadUint32();
    for (uint32_t rec_index = 0; rec_index < rec_count; rec_index++) {
        if (! CanReadBytes(f, sizeof(uint64_t) + sizeof(uint32_t))) {
            LOG_ERROR("static mdl v23 chunk %u record %u is truncated: path='%.*s' material='%s'",
                      chunk_index,
                      rec_index,
                      static_cast<int>(path.size()),
                      path.data(),
                      material.c_str());
            return false;
        }
        f.ReadUint64();
        std::string rec_name;
        if (! ReadBoundedString(f, rec_name)) {
            LOG_ERROR("static mdl v23 chunk %u record %u name is truncated: path='%.*s' "
                      "material='%s'",
                      chunk_index,
                      rec_index,
                      static_cast<int>(path.size()),
                      path.data(),
                      material.c_str());
            return false;
        }
        f.ReadUint32();
        for (const char* list_name : { "record-a", "record-b" }) {
            if (! CanReadBytes(f, sizeof(uint32_t))) {
                LOG_ERROR("static mdl v23 chunk %u record %u %s count is truncated: "
                          "path='%.*s' material='%s' name='%s'",
                          chunk_index,
                          rec_index,
                          list_name,
                          static_cast<int>(path.size()),
                          path.data(),
                          material.c_str(),
                          rec_name.c_str());
                return false;
            }
            const uint32_t count = f.ReadUint32();
            const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(uint32_t);
            if (! CanReadBytes(f, bytes) || ! f.SeekCur(static_cast<idx>(bytes))) {
                LOG_ERROR("static mdl v23 chunk %u record %u %s payload is truncated: "
                          "path='%.*s' material='%s' name='%s' count=%u",
                          chunk_index,
                          rec_index,
                          list_name,
                          static_cast<int>(path.size()),
                          path.data(),
                          material.c_str(),
                          rec_name.c_str(),
                          count);
                return false;
            }
        }
    }
    (void)vertex_count;
    return true;
}

// Reads the chunk info word that opens every chunk of the flagged layouts (v15+): bit 1 announces
// one extra word that is skipped. The info word is returned so the index reader can pick the
// index width from it.
bool ReadStaticChunkInfo(fs::IBinaryStream& f, const char* layout, uint32_t chunk_index,
                         std::string_view path, const std::string& material,
                         uint32_t& chunk_info) {
    if (! CanReadBytes(f, sizeof(uint32_t))) {
        LOG_ERROR("static mdl %s chunk %u header is truncated: path='%.*s' material='%s'",
                  layout,
                  chunk_index,
                  static_cast<int>(path.size()),
                  path.data(),
                  material.c_str());
        return false;
    }
    chunk_info = f.ReadUint32();
    if ((chunk_info & kStaticExtraFieldFlag) != 0) {
        if (! CanReadBytes(f, sizeof(uint32_t))) {
            LOG_ERROR("static mdl %s chunk %u extra field is truncated: path='%.*s' "
                      "material='%s'",
                      layout,
                      chunk_index,
                      static_cast<int>(path.size()),
                      path.data(),
                      material.c_str());
            return false;
        }
        f.ReadUint32();
    }
    return true;
}

// Reads a chunk's own vertex flag, the vertex blob, and the index blob. The stride comes from the
// attribute-mask table for that flag; the index width comes from the chunk info word.
bool ReadStaticFlaggedGeometry(fs::IBinaryStream& f, const char* layout, uint32_t chunk_info,
                               std::string material_json_file, uint32_t chunk_index,
                               std::string_view path, WPMdl::StaticChunk& chunk) {
    if (! CanReadBytes(f, sizeof(uint32_t) * 2)) {
        LOG_ERROR("static mdl %s chunk %u vertex header is truncated: path='%.*s' material='%s'",
                  layout,
                  chunk_index,
                  static_cast<int>(path.size()),
                  path.data(),
                  material_json_file.c_str());
        return false;
    }

    const uint32_t vertex_flag        = f.ReadUint32();
    const uint32_t vertex_size        = f.ReadUint32();
    const uint32_t vertex_float_count = StaticVertexFloatCount(vertex_flag);
    const uint32_t official_stride    = OfficialVertexStride(vertex_flag);
    if (vertex_float_count == 0 || official_stride == 0 ||
        official_stride != vertex_float_count * sizeof(float)) {
        LOG_ERROR("static mdl %s chunk %u has unknown vertex flag 0x%x: path='%.*s' "
                  "material='%s' official-stride=%u unpack-floats=%u",
                  layout,
                  chunk_index,
                  vertex_flag,
                  static_cast<int>(path.size()),
                  path.data(),
                  material_json_file.c_str(),
                  official_stride,
                  vertex_float_count);
        return false;
    }

    const uint32_t vertex_stride = official_stride;
    if (vertex_size == 0 || vertex_size % vertex_stride != 0 ||
        ! CanReadBytes(f, vertex_size)) {
        LOG_ERROR("static mdl %s chunk %u has unsupported vertex byte size %u for stride %u: "
                  "path='%.*s' material='%s' flag=0x%x",
                  layout,
                  chunk_index,
                  vertex_size,
                  vertex_stride,
                  static_cast<int>(path.size()),
                  path.data(),
                  material_json_file.c_str(),
                  vertex_flag);
        return false;
    }

    chunk.material_json_file = std::move(material_json_file);
    chunk.chunk_info         = chunk_info;
    chunk.vertex_flag        = vertex_flag;
    chunk.vertex_stride      = vertex_stride;
    chunk.vertex_blob.resize(vertex_size);
    if (f.Read(chunk.vertex_blob.data(), vertex_size) != vertex_size) {
        LOG_ERROR("static mdl %s chunk %u vertex blob is truncated: path='%.*s' material='%s'",
                  layout,
                  chunk_index,
                  static_cast<int>(path.size()),
                  path.data(),
                  chunk.material_json_file.c_str());
        return false;
    }

    if (! CanReadBytes(f, sizeof(uint32_t))) {
        LOG_ERROR("static mdl %s chunk %u index size is truncated: path='%.*s' material='%s'",
                  layout,
                  chunk_index,
                  static_cast<int>(path.size()),
                  path.data(),
                  chunk.material_json_file.c_str());
        return false;
    }

    const uint32_t vertex_count =
        chunk.vertex_stride > 0
            ? static_cast<uint32_t>(chunk.vertex_blob.size() / chunk.vertex_stride)
            : 0;
    const uint32_t indices_size     = f.ReadUint32();
    const bool     wide_indices     = (chunk_info & kStaticWideIndexFlag) != 0;
    const uint32_t index_value_bytes = wide_indices ? sizeof(uint32_t) : sizeof(uint16_t);
    const uint32_t triangle_bytes    = index_value_bytes * 3;
    chunk.index_element_bytes        = index_value_bytes;
    if (indices_size == 0 || indices_size % triangle_bytes != 0 ||
        ! CanReadBytes(f, indices_size)) {
        LOG_ERROR("static mdl %s chunk %u has unsupported index byte size %u (width=%u): "
                  "path='%.*s' material='%s' verts=%u info=%u",
                  layout,
                  chunk_index,
                  indices_size,
                  index_value_bytes,
                  static_cast<int>(path.size()),
                  path.data(),
                  chunk.material_json_file.c_str(),
                  vertex_count,
                  chunk_info);
        return false;
    }

    chunk.indices.resize(indices_size / triangle_bytes);
    uint32_t max_index = 0;
    for (auto& index : chunk.indices) {
        for (auto& v : index) {
            v = wide_indices ? f.ReadUint32() : f.ReadUint16();
            max_index = std::max(max_index, v);
        }
    }
    if (max_index >= vertex_count) {
        LOG_ERROR("static mdl %s chunk %u index %u is outside vertex count %u: path='%.*s' "
                  "material='%s' stride=%u width=%u",
                  layout,
                  chunk_index,
                  max_index,
                  vertex_count,
                  static_cast<int>(path.size()),
                  path.data(),
                  chunk.material_json_file.c_str(),
                  vertex_stride,
                  index_value_bytes);
        return false;
    }
    return true;
}

// Versions 15 and 16: info word, own vertex flag, vertex blob, index blob. No bounds floats are
// stored, so the bounds are derived from the vertex positions.
bool ReadStaticPerChunkVertexFlagChunk(fs::IBinaryStream& f, std::string material_json_file,
                                       uint32_t chunk_index, std::string_view path,
                                       WPMdl::StaticChunk& chunk) {
    constexpr const char* kLayout = "v15/v16";
    uint32_t chunk_info { 0 };
    if (! ReadStaticChunkInfo(f, kLayout, chunk_index, path, material_json_file, chunk_info)) {
        return false;
    }
    if (! ReadStaticFlaggedGeometry(
            f, kLayout, chunk_info, std::move(material_json_file), chunk_index, path, chunk)) {
        return false;
    }
    UpdateStaticBounds(chunk);
    return true;
}

bool ReadStaticV23Chunk(fs::IBinaryStream& f, std::string material_json_file,
                        uint32_t chunk_index, std::string_view path,
                        WPMdl::StaticChunk& chunk) {
    constexpr const char* kLayout = "v23";
    uint32_t chunk_info { 0 };
    if (! ReadStaticChunkInfo(f, kLayout, chunk_index, path, material_json_file, chunk_info)) {
        return false;
    }
    if (! CanReadBytes(f, sizeof(float) * 6)) {
        LOG_ERROR("static mdl v23 chunk %u bounds are truncated: path='%.*s' material='%s'",
                  chunk_index,
                  static_cast<int>(path.size()),
                  path.data(),
                  material_json_file.c_str());
        return false;
    }
    for (auto& v : chunk.bounds_min) v = f.ReadFloat();
    for (auto& v : chunk.bounds_max) v = f.ReadFloat();

    if (! ReadStaticFlaggedGeometry(
            f, kLayout, chunk_info, std::move(material_json_file), chunk_index, path, chunk)) {
        return false;
    }

    const uint32_t vertex_count =
        chunk.vertex_stride > 0
            ? static_cast<uint32_t>(chunk.vertex_blob.size() / chunk.vertex_stride)
            : 0;
    if (! SkipStaticV23ChunkTail(f, chunk_index, path, chunk.material_json_file, vertex_count)) {
        return false;
    }
    return true;
}

bool CanReadBytes(const fs::IBinaryStream& f, uint64_t byte_count) {
    const auto position = f.Tell();
    const auto size     = f.Size();
    return position >= 0 && size >= position &&
           byte_count <= static_cast<uint64_t>(size - position);
}

bool ReadBoundedString(fs::IBinaryStream& f, std::string& value, idx end) {
    value.clear();
    while (f.Tell() < end && CanReadBytes(f, 1)) {
        const char c = static_cast<char>(f.ReadUint8());
        if (c == '\0') return true;
        value.push_back(c);
    }
    return false;
}

bool ReadPuppetPartsAndMasks(fs::IBinaryStream& f,
                             std::string_view   path,
                             uint32_t           vertex_count,
                             WPMdl&             mdl) {
    mdl.parts.clear();
    mdl.masks.clear();

    if (mdl.mdlv >= 21) {
        if (! CanReadBytes(f, sizeof(uint8_t))) {
            LOG_ERROR("puppet mdl auxiliary-position flag is truncated: %.*s",
                      static_cast<int>(path.size()),
                      path.data());
            return false;
        }

        const uint8_t has_auxiliary_positions = f.ReadUint8();
        if (has_auxiliary_positions > 1) {
            LOG_ERROR("puppet mdl has invalid auxiliary-position flag %u: %.*s",
                      has_auxiliary_positions,
                      static_cast<int>(path.size()),
                      path.data());
            return false;
        }
        if (has_auxiliary_positions != 0) {
            if (! CanReadBytes(f, sizeof(uint32_t) * 2)) {
                LOG_ERROR("puppet mdl auxiliary-position header is truncated: %.*s",
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }

            const uint32_t stream_count = f.ReadUint32();
            const uint32_t payload_size = f.ReadUint32();
            const uint64_t expected_size =
                static_cast<uint64_t>(vertex_count) * 3 * sizeof(float);
            if (stream_count != 1 || payload_size != expected_size ||
                ! CanReadBytes(f, payload_size)) {
                LOG_ERROR("puppet mdl has invalid auxiliary-position payload: %.*s "
                          "streams=%u bytes=%u expected=%llu remaining=%lld",
                          static_cast<int>(path.size()),
                          path.data(),
                          stream_count,
                          payload_size,
                          static_cast<unsigned long long>(expected_size),
                          static_cast<long long>(f.Size() - f.Tell()));
                return false;
            }

            // This blob supplies a_PositionC1 in the prelighting source mesh. It is independent
            // of the skinned position and the following part/clipping table, so retain its xyz
            // values verbatim.
            for (auto& vertex : mdl.vertexs) {
                for (auto& value : vertex.prelighting_position) value = f.ReadFloat();
            }
        }
    }

    if (mdl.mdlv >= 21) {
        if (! CanReadBytes(f, sizeof(uint8_t))) {
            LOG_ERROR("puppet mdl part-table flag is truncated: %.*s",
                      static_cast<int>(path.size()),
                      path.data());
            return false;
        }

        const uint8_t has_parts = f.ReadUint8();
        if (has_parts > 1) {
            LOG_ERROR("puppet mdl has invalid part-table flag %u: %.*s",
                      has_parts,
                      static_cast<int>(path.size()),
                      path.data());
            return false;
        }
        if (has_parts != 0) {
            if (! CanReadBytes(f, sizeof(uint32_t))) {
                LOG_ERROR("puppet mdl part-table size is truncated: %.*s",
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }

            constexpr uint32_t kPartRecordBytes = sizeof(uint32_t) * 4;
            const uint32_t     parts_size       = f.ReadUint32();
            if (parts_size % kPartRecordBytes != 0 || ! CanReadBytes(f, parts_size)) {
                LOG_ERROR("puppet mdl has invalid part-table byte size %u: %.*s",
                          parts_size,
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }

            const uint32_t scalar_index_count = static_cast<uint32_t>(mdl.indices.size() * 3);
            const uint32_t part_count         = parts_size / kPartRecordBytes;
            uint32_t       next_first_index   = 0;
            mdl.parts.reserve(part_count);
            for (uint32_t part_index = 0; part_index < part_count; part_index++) {
                WPMdl::Part part;
                part.id                    = f.ReadUint32();
                const uint32_t reserved    = f.ReadUint32();
                part.first_index           = f.ReadUint32();
                part.index_count           = f.ReadUint32();
                const bool range_in_bounds =
                    part.first_index <= scalar_index_count &&
                    part.index_count <= scalar_index_count - part.first_index;
                if (reserved != 0 || ! range_in_bounds || part.index_count % 3 != 0 ||
                    part.first_index != next_first_index) {
                    LOG_ERROR("puppet mdl has invalid part %u: %.*s id=%u reserved=%u "
                              "first-index=%u index-count=%u expected-first=%u total-indices=%u",
                              part_index,
                              static_cast<int>(path.size()),
                              path.data(),
                              part.id,
                              reserved,
                              part.first_index,
                              part.index_count,
                              next_first_index,
                              scalar_index_count);
                    return false;
                }
                next_first_index += part.index_count;
                mdl.parts.push_back(part);
            }
            if (next_first_index != scalar_index_count) {
                LOG_ERROR("puppet mdl part table does not cover its index buffer: %.*s "
                          "covered=%u total=%u",
                          static_cast<int>(path.size()),
                          path.data(),
                          next_first_index,
                          scalar_index_count);
                return false;
            }
        }
    }

    if (mdl.mdlv >= 23) {
        if (! CanReadBytes(f, sizeof(uint32_t))) {
            LOG_ERROR("puppet mdl mask count is truncated: %.*s",
                      static_cast<int>(path.size()),
                      path.data());
            return false;
        }

        const uint32_t mask_count = f.ReadUint32();
        mdl.masks.reserve(mask_count);
        for (uint32_t mask_index = 0; mask_index < mask_count; mask_index++) {
            if (! CanReadBytes(f, sizeof(uint32_t) * 2)) {
                LOG_ERROR("puppet mdl mask %u header is truncated: %.*s",
                          mask_index,
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }

            WPMdl::MaskBlock mask;
            const uint64_t identity_low = f.ReadUint32();
            mask.identity = identity_low | (static_cast<uint64_t>(f.ReadUint32()) << 32);
            if (! ReadBoundedString(f, mask.material) ||
                ! CanReadBytes(f, sizeof(uint32_t) * 2)) {
                LOG_ERROR("puppet mdl mask %u material block is truncated: %.*s",
                          mask_index,
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }

            mask.flags = f.ReadUint32();
            const uint32_t clipped_count = f.ReadUint32();
            if (clipped_count > mdl.parts.size() ||
                ! CanReadBytes(f, static_cast<uint64_t>(clipped_count) * sizeof(uint32_t))) {
                LOG_ERROR("puppet mdl mask %u has invalid clipped-part count %u: %.*s",
                          mask_index,
                          clipped_count,
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }
            mask.clipped_part_indices.resize(clipped_count);
            for (auto& part_index : mask.clipped_part_indices) {
                part_index = f.ReadUint32();
                if (part_index >= mdl.parts.size()) {
                    LOG_ERROR("puppet mdl mask %u references clipped part %u of %zu: %.*s",
                              mask_index,
                              part_index,
                              mdl.parts.size(),
                              static_cast<int>(path.size()),
                              path.data());
                    return false;
                }
            }

            if (! CanReadBytes(f, sizeof(uint32_t))) {
                LOG_ERROR("puppet mdl mask %u source-part count is truncated: %.*s",
                          mask_index,
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }
            const uint32_t source_count = f.ReadUint32();
            if (source_count > mdl.parts.size() ||
                ! CanReadBytes(f, static_cast<uint64_t>(source_count) * sizeof(uint32_t))) {
                LOG_ERROR("puppet mdl mask %u has invalid source-part count %u: %.*s",
                          mask_index,
                          source_count,
                          static_cast<int>(path.size()),
                          path.data());
                return false;
            }
            mask.source_part_indices.resize(source_count);
            for (auto& part_index : mask.source_part_indices) {
                part_index = f.ReadUint32();
                if (part_index >= mdl.parts.size()) {
                    LOG_ERROR("puppet mdl mask %u references source part %u of %zu: %.*s",
                              mask_index,
                              part_index,
                              mdl.parts.size(),
                              static_cast<int>(path.size()),
                              path.data());
                    return false;
                }
            }

            mdl.masks.push_back(std::move(mask));
        }
    }

    LOG_INFO("read puppet mesh metadata: path='%.*s' mdlv=%d vertices=%u parts=%zu masks=%zu",
             static_cast<int>(path.size()),
             path.data(),
             mdl.mdlv,
             vertex_count,
             mdl.parts.size(),
             mdl.masks.size());
    return true;
}

Eigen::Vector3f SkinPuppetVertex(const WPMdl::Vertex& vertex,
                                std::span<const Eigen::Affine3f> skinning) {
    const Eigen::Vector3f bind_position(vertex.position.data());
    Eigen::Vector3f result = Eigen::Vector3f::Zero();
    float total_weight = 0.0f;
    for (size_t influence = 0; influence < vertex.weight.size(); influence++) {
        const float weight = vertex.weight[influence];
        const uint32_t bone_index = vertex.blend_indices[influence];
        if (weight <= 0.0f || bone_index >= skinning.size()) continue;
        result += weight * (skinning[bone_index] * bind_position);
        total_weight += weight;
    }
    return total_weight > 0.0f ? result : bind_position;
}

bool AnimationHasCompleteFrames(const WPPuppet& puppet, const WPPuppet::Animation& animation) {
    const auto& source = animation.source_range
        ? puppet.anims[animation.source_range->animation_index] : animation;
    if (source.bframes_array.size() < puppet.bones.size()) return false;
    const auto count = static_cast<usize>(std::max(1, source.length));
    return std::all_of(source.bframes_array.begin(),
                       source.bframes_array.begin() + puppet.bones.size(),
                       [count](const auto& frames) { return frames.frames.size() >= count; });
}

PuppetBounds3D SampleAnimationBounds(const WPMdl& mdl,
                                     const WPPuppet::Animation& animation) {
    PuppetBounds3D sampled_bounds;
    if (mdl.puppet == nullptr || !AnimationHasCompleteFrames(*mdl.puppet, animation)) {
        return sampled_bounds;
    }

    std::vector<WPPuppetLayer::AnimationLayer> layers {
        WPPuppetLayer::AnimationLayer {
            .id = animation.id,
            .rate = 1.0,
            .blend = 1.0,
            .visible = true,
            .playing = false,
        },
    };
    WPPuppetLayer layer(mdl.puppet);
    layer.prepared(layers);
    auto* runtime_layer = layer.AnimationLayerState(0);
    if (runtime_layer == nullptr) return sampled_bounds;

    // Every authored keyframe is sampled directly. Setting absolute clip time before genFrame()
    // makes the envelope deterministic and independent from loop/mirror wrapping or call order.
    for (int32_t frame = 0; frame < std::max(1, animation.length); frame++) {
        runtime_layer->cur_time = animation.frame_time * static_cast<double>(frame);
        const auto skinning = layer.genFrame(0.0);
        for (const auto& vertex : mdl.vertexs) {
            sampled_bounds.Include(SkinPuppetVertex(vertex, skinning));
        }
    }
    return sampled_bounds;
}

void ComputePuppetAnimationBounds(WPMdl& mdl) {
    mdl.asset_bounds = {};
    for (const auto& vertex : mdl.vertexs) {
        mdl.asset_bounds.Include(Eigen::Vector3f(vertex.position.data()));
    }
    if (!mdl.asset_bounds.IsFiniteAndOrdered()) return;

    mdl.authored_pose_bounds = mdl.asset_bounds;
    if (mdl.puppet == nullptr) return;

    for (auto& animation : mdl.puppet->anims) {
        // The clip already supplies its envelope in puppet-local space when available.
        // Skinning every vertex at every keyframe is only needed for the fallback.
        if (!animation.authored_pose_bounds.IsFiniteAndOrdered()) {
            const auto sampled_bounds = SampleAnimationBounds(mdl, animation);
            if (sampled_bounds.IsFiniteAndOrdered()) {
                animation.authored_pose_bounds = sampled_bounds;
                animation.authored_bounds_source = WPPuppet::AuthoredBoundsSource::SampledFrames;
            } else {
                LOG_ERROR("ScenePuppetAuthoredEnvelope: mdl='%s' mdlv=%d mdla=%d animation=%d "
                          "name='%s' incomplete bone frames; no deterministic sample envelope",
                          mdl.source_path.c_str(),
                          mdl.mdlv,
                          mdl.mdla,
                          animation.id,
                          animation.name.c_str());
            }
        }
        mdl.authored_pose_bounds.Include(animation.authored_pose_bounds);
    }
}
} // namespace

// bytes * size
constexpr uint32_t singile_indices = 2 * 3;
constexpr uint32_t std_format_vertex_size_herald_value = 0x01800009;

// number of bytes in an MDAT attachment after the attachment name
constexpr uint32_t mdat_attachment_data_byte_length = 64;

// alternative consts for alternative mdl format
constexpr uint32_t alt_format_vertex_size_herald_value = 0x0180000F;
constexpr uint32_t static_image_vertex_size_marker      = 0x0000000F;

constexpr uint32_t kBoneFrameBytes = sizeof(float) * 9;

namespace
{
idx MdlaReadEnd(const fs::MemBinaryStream& f, uint32_t declared_end) {
    if (declared_end > 0 && declared_end <= static_cast<uint32_t>(f.Size())) {
        return static_cast<idx>(declared_end);
    }
    return f.Size();
}

bool CanReadMdla(const fs::MemBinaryStream& f, uint64_t byte_count, uint32_t declared_end) {
    const idx end = MdlaReadEnd(f, declared_end);
    return f.Tell() >= 0 && f.Tell() <= end &&
           byte_count <= static_cast<uint64_t>(end - f.Tell());
}

bool PeekUint8At(fs::MemBinaryStream& f, idx offset, uint8_t& value, uint32_t declared_end) {
    const idx end = MdlaReadEnd(f, declared_end);
    if (offset < 0 || offset + 1 > end) return false;
    const idx saved = f.Tell();
    f.SeekSet(offset);
    value = f.ReadUint8();
    f.SeekSet(saved);
    return true;
}

bool PeekUint32At(fs::MemBinaryStream& f, idx offset, uint32_t& value,
                  uint32_t declared_end) {
    const idx end = MdlaReadEnd(f, declared_end);
    if (offset < 0 || offset + 4 > end) return false;
    const idx saved = f.Tell();
    f.SeekSet(offset);
    value = f.ReadUint32();
    f.SeekSet(saved);
    return true;
}

bool IsAnimTransMainSize(uint32_t byte_size, int32_t animation_length) {
    if (animation_length < 0 || byte_size == 0 || byte_size % sizeof(float) != 0) return false;
    const uint64_t samples = static_cast<uint64_t>(animation_length) + 1;
    return byte_size == samples * kBoneFrameBytes || byte_size == samples * sizeof(float);
}

bool NextIsAnimTransMain(fs::MemBinaryStream& f, int32_t animation_length,
                         uint32_t declared_end) {
    uint32_t byte_size = 0;
    return PeekUint32At(f, f.Tell(), byte_size, declared_end) &&
           IsAnimTransMainSize(byte_size, animation_length);
}

bool NextAfterZeroIsAnimTransMain(fs::MemBinaryStream& f, int32_t animation_length,
                                  uint32_t declared_end) {
    const idx offset = f.Tell();
    uint32_t zero = 0;
    uint32_t byte_size = 0;
    return PeekUint32At(f, offset, zero, declared_end) && zero == 0 &&
           PeekUint32At(f, offset + 4, byte_size, declared_end) &&
           IsAnimTransMainSize(byte_size, animation_length);
}

bool NextIsAnimBoneCurves(fs::MemBinaryStream& f, uint32_t declared_end) {
    const idx offset = f.Tell();
    uint8_t has_curves = 0;
    if (!PeekUint8At(f, offset, has_curves, declared_end)) return false;
    if (has_curves == 0) return true;
    if (has_curves != 1) return false;

    uint32_t zero = 0;
    uint32_t byte_size = 0;
    return PeekUint32At(f, offset + 1, zero, declared_end) && zero == 0 &&
           PeekUint32At(f, offset + 5, byte_size, declared_end) &&
           byte_size % sizeof(float) == 0;
}

bool NextIsAnimationRecordPadding(fs::MemBinaryStream& f, uint32_t declared_end) {
    const idx offset = f.Tell();
    if (declared_end == 0 || offset + 12 > static_cast<idx>(declared_end)) return false;
    uint32_t zero = 0;
    uint32_t next_id = 0;
    uint32_t next_unk = 0;
    return PeekUint32At(f, offset, zero, declared_end) && zero == 0 &&
           PeekUint32At(f, offset + 4, next_id, declared_end) && next_id != 0 &&
           PeekUint32At(f, offset + 8, next_unk, declared_end) && next_unk == 0;
}

bool ReadFloatPayload(fs::MemBinaryStream& f, uint32_t byte_size, uint32_t declared_end,
                      std::vector<float>& values, std::string_view label,
                      std::string_view path) {
    if (byte_size % sizeof(float) != 0 || !CanReadMdla(f, byte_size, declared_end)) {
        LOG_ERROR("MDLA %.*s payload has invalid byte size %u: %.*s",
                  static_cast<int>(label.size()), label.data(), byte_size,
                  static_cast<int>(path.size()), path.data());
        return false;
    }
    values.resize(byte_size / sizeof(float));
    for (auto& value : values) value = f.ReadFloat();
    return true;
}

bool ParseAnimationBoneCurves(fs::MemBinaryStream& f,
                              std::vector<WPPuppet::BoneFrameCurve>& curves,
                              uint32_t bone_count, uint32_t declared_end,
                              std::string_view label, std::string_view path,
                              std::optional<uint64_t> samples) {
    if (!CanReadMdla(f, 1, declared_end)) return false;
    const uint8_t has_curves = f.ReadUint8();
    if (has_curves == 0) return true;
    if (has_curves != 1) {
        LOG_ERROR("MDLA %.*s presence flag is %u, expected 0 or 1: %.*s",
                  static_cast<int>(label.size()), label.data(), has_curves,
                  static_cast<int>(path.size()), path.data());
        return false;
    }

    curves.resize(bone_count);
    for (uint32_t bone_index = 0; bone_index < bone_count; bone_index++) {
        if (!CanReadMdla(f, 8, declared_end)) return false;
        const uint32_t reserved = f.ReadUint32();
        const uint32_t byte_size = f.ReadUint32();
        if (reserved != 0) {
            LOG_ERROR("MDLA %.*s bone %u reserved field is %u: %.*s",
                      static_cast<int>(label.size()), label.data(), bone_index, reserved,
                      static_cast<int>(path.size()), path.data());
            return false;
        }
        if (samples && byte_size != *samples * sizeof(float)) {
            LOG_ERROR("MDLA %.*s bone %u has invalid byte size %u: %.*s",
                      static_cast<int>(label.size()), label.data(), bone_index, byte_size,
                      static_cast<int>(path.size()), path.data());
            return false;
        }
        if (!ReadFloatPayload(f, byte_size, declared_end, curves[bone_index].values,
                              label, path)) {
            return false;
        }
    }
    return true;
}

bool ParseAnimationTransMainTrack(fs::MemBinaryStream& f, std::vector<float>& values,
                                  int32_t animation_length, uint32_t declared_end,
                                  std::string_view path) {
    if (!CanReadMdla(f, 4, declared_end)) return false;
    const uint32_t byte_size = f.ReadUint32();
    if (!IsAnimTransMainSize(byte_size, animation_length)) {
        LOG_ERROR("MDLA animation translation track has invalid byte size %u for length %d: %.*s",
                  byte_size, animation_length, static_cast<int>(path.size()), path.data());
        return false;
    }
    return ReadFloatPayload(f, byte_size, declared_end, values, "translation", path);
}

constexpr int32_t  kCountedTracksVersion = 7;
constexpr uint32_t kAnimationRange       = 1u << 0;
constexpr uint32_t kAnimationWrapSample  = 1u << 2;
constexpr uint32_t kAnimationHoldSample  = 1u << 3;
constexpr uint32_t kAnimationBakedTracks = 1u << 10;
constexpr uint32_t kAnimationExtraData   = 0x1f800u;

bool ReadAnimationTracksV7(fs::MemBinaryStream& f, WPPuppet::Animation& animation,
                           uint64_t sample_count, uint32_t declared_end, std::string_view path) {
    // Version 7 gives the count explicitly. Probing for a legacy optional track here
    // could misinterpret the bytes at the start of the following opacity or morph data.
    if (!CanReadMdla(f, 4, declared_end)) return false;
    const uint32_t count = f.ReadUint32();
    if (count == 0) return true;
    const uint64_t track_size = 2 * sizeof(uint32_t) + sample_count * sizeof(float);
    const auto available = static_cast<uint64_t>(MdlaReadEnd(f, declared_end) - f.Tell());
    if (count > available / track_size) return false;
    auto& trans = animation.trans.emplace();
    for (uint32_t i = 0; i < count; ++i) {
        if (!CanReadMdla(f, 8, declared_end)) return false;
        f.ReadUint32(); // Track metadata.
        const uint32_t bytes = f.ReadUint32();
        auto& values = i == 0 ? trans.main_track : trans.tail_tracks.emplace_back();
        if (bytes != sample_count * sizeof(float) ||
            !ReadFloatPayload(f, bytes, declared_end, values, "translation", path)) return false;
    }
    return true;
}

bool ReadAnimationRange(fs::MemBinaryStream& f, uint32_t declared_end, const WPPuppet& puppet,
                        WPPuppet::Animation& animation, bool baked) {
    if (!CanReadMdla(f, sizeof(uint16_t) + 4 * sizeof(uint32_t), declared_end)) return false;
    const uint16_t source_index = f.ReadUint16();
    const uint32_t first = f.ReadUint32();
    const uint32_t last = f.ReadUint32();
    const uint32_t overlap = f.ReadUint32();
    const uint32_t bone = f.ReadUint32();
    if (source_index >= puppet.anims.size() ||
        (bone != UINT32_MAX && bone >= puppet.bones.size())) return false;

    // Baked clips carry the same source description, but sample their own tracks. A
    // shared range must point directly at an earlier clip with a full set of tracks.
    if (baked) return true;
    const auto& source = puppet.anims[source_index];
    if (source.source_range || first > last || last > static_cast<uint32_t>(source.length) ||
        last - first != static_cast<uint32_t>(animation.length) || overlap > last - first) {
        return false;
    }
    animation.source_range = WPPuppet::Animation::TrackRange { source_index, first };
    return true;
}

bool ReadLegacyAnimationTracks(fs::MemBinaryStream& f, WPPuppet::Animation& animation,
                                uint32_t declared_end, std::string_view path) {
    if (!CanReadMdla(f, sizeof(uint32_t), declared_end)) return false;
    const uint32_t flag = f.ReadUint32();
    if (flag == 0) {
        // Older exporters can omit the translation block or append additional
        // size-prefixed tracks separated by a zero word.
        if (!NextIsAnimTransMain(f, animation.length, declared_end)) return true;
        auto& trans = animation.trans.emplace();
        if (!ParseAnimationTransMainTrack(f, trans.main_track, animation.length,
                                          declared_end, path)) return false;
        while (NextAfterZeroIsAnimTransMain(f, animation.length, declared_end)) {
            f.ReadUint32();
            if (!ParseAnimationTransMainTrack(f, trans.tail_tracks.emplace_back(),
                                              animation.length, declared_end, path)) return false;
        }
        return true;
    }
    if (flag != 1) {
        LOG_ERROR("MDLA animation %d translation flag is %u: %.*s",
                  animation.id, flag, static_cast<int>(path.size()), path.data());
        return false;
    }

    // With an extra track, both payloads carry a trailing reserved word.
    auto& trans = animation.trans.emplace();
    if (!CanReadMdla(f, sizeof(uint32_t), declared_end)) return false;
    const uint32_t extra_size = f.ReadUint32();
    const auto read_track = [&](uint32_t size, auto& track, std::string_view label) {
        if (!ReadFloatPayload(f, size, declared_end, track, label, path)) return false;
        return extra_size == 0 || (CanReadMdla(f, sizeof(uint32_t), declared_end) &&
                                   f.ReadUint32() == 0);
    };
    if (extra_size && !read_track(extra_size, trans.extra_track, "translation-extra")) return false;
    return CanReadMdla(f, sizeof(uint32_t), declared_end) &&
           read_track(f.ReadUint32(), trans.main_track, "translation-main");
}

bool SetAnimationSampling(WPPuppet::Animation& animation, uint32_t flags, bool counted) {
    if (!std::isfinite(animation.fps) || animation.fps <= 0.0 || animation.length < 0) return false;
    if (!counted) return flags == 0 && animation.length > 0;
    if (flags & kAnimationExtraData) return false;

    using TerminalSample = WPPuppet::Animation::TerminalSample;
    switch (flags & (kAnimationWrapSample | kAnimationHoldSample)) {
    case 0: return true;
    case kAnimationWrapSample: animation.terminal_sample = TerminalSample::First; break;
    case kAnimationHoldSample: animation.terminal_sample = TerminalSample::Last; break;
    default: return false;
    }
    return animation.length > 0;
}

bool ReadAnimationBoneFrames(fs::MemBinaryStream& f, WPPuppet::Animation& animation,
                             const WPMdl& mdl, uint32_t declared_end, bool shared,
                             uint64_t sample_count) {
    const std::string_view path = mdl.source_path;
    const bool counted = mdl.mdla == kCountedTracksVersion;
    if (!CanReadMdla(f, sizeof(uint32_t), declared_end)) return false;
    const uint32_t bone_count = f.ReadUint32();
    const size_t expected_bones = shared ? 0 : mdl.puppet->bones.size();
    if ((counted && bone_count != expected_bones) ||
        !CanReadMdla(f, static_cast<uint64_t>(bone_count) * 8, declared_end)) {
        LOG_ERROR("MDLA animation %d has invalid bone count %u: %.*s",
                  animation.id, bone_count, static_cast<int>(path.size()), path.data());
        return false;
    }
    animation.bframes_array.resize(bone_count);
    for (uint32_t bone_index = 0; bone_index < bone_count; bone_index++) {
        if (!CanReadMdla(f, 8, declared_end)) return false;
        const uint32_t track_flags = f.ReadUint32();
        const uint32_t byte_size = f.ReadUint32();
        if (byte_size % kBoneFrameBytes != 0 ||
            (counted && byte_size != sample_count * kBoneFrameBytes) ||
            !CanReadMdla(f, byte_size, declared_end)) {
            LOG_ERROR("MDLA animation %d bone %u track is invalid flags=%u bytes=%u: %.*s",
                      animation.id, bone_index, track_flags, byte_size,
                      static_cast<int>(path.size()), path.data());
            return false;
        }
        auto& track = animation.bframes_array[bone_index];
        // Disabled tracks retain their frame payload in the file. Read it normally so later
        // tracks and animation metadata keep their boundaries, and retain participation
        // separately so pose blending does not replace an earlier layer with disabled values.
        track.enabled = (track_flags & 1u) == 0;
        // Opacity has its own participation bit: a disabled transform track may still supply
        // scalar animation. Keep the two decisions separate when the frame payload is parsed.
        track.opacity_enabled = (track_flags & 3u) != 1u;
        auto& frames = track.frames;
        frames.resize(byte_size / kBoneFrameBytes);
        for (auto& frame : frames) {
            for (auto& value : frame.position) value = f.ReadFloat();
            for (auto& value : frame.angle) value = f.ReadFloat();
            for (auto& value : frame.scale) value = f.ReadFloat();
        }
    }
    return true;
}

bool ReadAnimationMorphCurves(fs::MemBinaryStream& f, WPPuppet::Animation& animation,
                              const WPMdl& mdl, uint32_t declared_end, uint64_t sample_count) {
    if (!CanReadMdla(f, 1, declared_end)) return false;
    const uint8_t has_morph = f.ReadUint8();
    if (!has_morph) return true;
    if (has_morph != 1) return false;
    const std::string_view path = mdl.source_path;
    const size_t chunk_count = std::max<size_t>(1, mdl.static_chunks.size());
    // This section follows geometry order, including chunks without enabled curves.
    // It has no chunk-count field: consuming one would misalign every later animation.
    animation.morph_chunks.resize(chunk_count);
    for (auto& chunk : animation.morph_chunks) {
        if (!CanReadMdla(f, 4, declared_end)) return false;
        chunk.flags = f.ReadUint32();
        if ((chunk.flags & 1u) == 0) continue;
        if (!CanReadMdla(f, 6, declared_end)) return false;
        chunk.parameter = f.ReadFloat();
        const uint16_t curve_count = f.ReadUint16();
        const uint64_t curve_size = sizeof(uint16_t) + sizeof(uint32_t) + sample_count * sizeof(float);
        if (!CanReadMdla(f, curve_count * curve_size, declared_end)) return false;
        chunk.curves.resize(curve_count);
        for (auto& curve : chunk.curves) {
            if (!CanReadMdla(f, 6, declared_end)) return false;
            curve.target_index = f.ReadUint16();
            const uint32_t byte_size = f.ReadUint32();
            if (byte_size != sample_count * sizeof(float) ||
                !ReadFloatPayload(f, byte_size, declared_end, curve.values,
                                  "morph-curve", path)) {
                LOG_ERROR("MDLA animation %d has invalid morph curve target=%u bytes=%u: %.*s",
                          animation.id, curve.target_index, byte_size,
                          static_cast<int>(path.size()), path.data());
                return false;
            }
        }
    }
    return true;
}

bool ReadAnimationBounds(fs::MemBinaryStream& f, WPPuppet::Animation& animation,
                         uint32_t declared_end, std::string_view path) {
    if (!CanReadMdla(f, 6 * sizeof(float), declared_end)) return false;
    PuppetBounds3D parsed_bounds;
    parsed_bounds.valid = true;
    for (auto& value : parsed_bounds.min) value = f.ReadFloat();
    for (auto& value : parsed_bounds.max) value = f.ReadFloat();
    if (!parsed_bounds.IsFiniteAndOrdered()) {
        LOG_ERROR("MDLA animation %d name='%s' has invalid authored AABB "
                  "[%.3f %.3f %.3f]-[%.3f %.3f %.3f]: %.*s",
                  animation.id, animation.name.c_str(),
                  parsed_bounds.min.x(), parsed_bounds.min.y(), parsed_bounds.min.z(),
                  parsed_bounds.max.x(), parsed_bounds.max.y(), parsed_bounds.max.z(),
                  static_cast<int>(path.size()), path.data());
    } else {
        animation.authored_pose_bounds = parsed_bounds;
        animation.authored_bounds_source = WPPuppet::AuthoredBoundsSource::MdlaAabb;
    }
    return true;
}

bool ParseAnimationRecord(fs::MemBinaryStream& f, WPPuppet::Animation& animation,
                          const WPMdl& mdl, uint32_t declared_end) {
    const bool counted = mdl.mdla == kCountedTracksVersion;
    const std::string_view path = mdl.source_path;
    const idx end = MdlaReadEnd(f, declared_end);
    if (!CanReadMdla(f, 8, declared_end)) return false;
    animation.id = f.ReadInt32();
    animation.unk_after_id = f.ReadUint32();
    if (animation.id <= 0 || animation.unk_after_id != 0) {
        LOG_ERROR("MDLA animation header is invalid id=%d reserved=%u: %.*s",
                  animation.id, animation.unk_after_id,
                  static_cast<int>(path.size()), path.data());
        return false;
    }

    std::string mode;
    if (!ReadBoundedString(f, animation.name, end)) return false;
    if (!counted && animation.name.empty() && !ReadBoundedString(f, animation.name, end))
        return false;
    if (!ReadBoundedString(f, mode, end) ||
        !CanReadMdla(f, sizeof(float) + 2 * sizeof(uint32_t), declared_end)) return false;
    const auto play_mode = ToPlayMode(mode);
    if (!play_mode) return false;
    animation.mode = *play_mode;
    animation.fps = f.ReadFloat();
    animation.length = f.ReadInt32();
    const uint32_t flags = f.ReadUint32();
    const bool range = (flags & kAnimationRange) != 0;
    const bool baked = (flags & kAnimationBakedTracks) != 0;
    if (!SetAnimationSampling(animation, flags, counted)) {
        LOG_ERROR("MDLA animation metadata is invalid id=%d name='%s' fps=%.3f length=%d "
                  "flags=%u: %.*s",
                  animation.id, animation.name.c_str(), animation.fps, animation.length, flags,
                  static_cast<int>(path.size()), path.data());
        return false;
    }

    const bool authored_end =
        animation.terminal_sample == WPPuppet::Animation::TerminalSample::Authored;
    const uint64_t sample_count = static_cast<uint64_t>(animation.length) + authored_end;
    if (!ReadAnimationBoneFrames(f, animation, mdl, declared_end, range && !baked,
                                 sample_count)) return false;

    const auto bone_count = static_cast<uint32_t>(animation.bframes_array.size());
    if (mdl.mdla >= 3) {
        const bool tracks_ok = counted
            ? ReadAnimationTracksV7(f, animation, sample_count, declared_end, path)
            : ReadLegacyAnimationTracks(f, animation, declared_end, path);
        if (!tracks_ok ||
            !ParseAnimationBoneCurves(f, animation.opacity_curves, bone_count, declared_end,
                                      "opacity-curves", path, sample_count)) return false;
    }
    if (mdl.mdla >= 4 &&
        !ReadAnimationMorphCurves(f, animation, mdl, declared_end, sample_count)) return false;
    if (mdl.mdla >= 5 && !ReadAnimationBounds(f, animation, declared_end, path)) return false;

    // Version 6 has an optional scalar block without a fixed sample count.
    if (counted || (mdl.mdla == 6 && NextIsAnimBoneCurves(f, declared_end))) {
        if (!ParseAnimationBoneCurves(f, animation.scalar_curves, bone_count, declared_end,
                                      "scalar-curves", path,
                                      counted ? std::optional(sample_count) : std::nullopt))
            return false;
    }

    if (range && !ReadAnimationRange(f, declared_end, *mdl.puppet, animation, baked)) {
        LOG_ERROR("MDLA animation %d has an invalid source range: %s",
                  animation.id, mdl.source_path.c_str());
        return false;
    }

    if (!CanReadMdla(f, 4, declared_end)) return false;
    const uint32_t event_count = f.ReadUint32();
    for (uint32_t i = 0; i < event_count; ++i) {
        if (!CanReadMdla(f, 4, declared_end)) return false;
        auto& event = animation.events.emplace_back();
        event.time_value = f.ReadUint32();
        if (!ReadBoundedString(f, event.event_json, end)) return false;
    }

    if (counted) {
        // The extension count is present even on the last clip. Extended tracks can
        // remap sample indices and cannot be played as ordinary dense tracks.
        if (!CanReadMdla(f, 4, declared_end) || f.ReadUint32() != 0) {
            LOG_ERROR("MDLA animation %d has missing or unsupported extension data: %s",
                      animation.id, mdl.source_path.c_str());
            return false;
        }
    } else if (NextIsAnimationRecordPadding(f, declared_end)) {
        if (f.ReadUint32() != 0) return false;
    }
    return true;
}

bool ConsumeMdlaZeroPadding(fs::MemBinaryStream& f, uint32_t declared_end,
                            std::string_view path) {
    const idx end = MdlaReadEnd(f, declared_end);
    while (f.Tell() < end) {
        if (f.ReadUint8() != 0) {
            LOG_ERROR("MDLA body contains non-zero trailing data at 0x%llx before end 0x%llx: %.*s",
                      static_cast<unsigned long long>(f.Tell() - 1),
                      static_cast<unsigned long long>(end),
                      static_cast<int>(path.size()), path.data());
            return false;
        }
    }
    return f.Tell() == end;
}

bool ReadPuppetMorphTargets(fs::MemBinaryStream& f, WPMdl& mdl) {
    const auto section_start = f.Tell();
    if (!CanReadBytes(f, 9)) return true;
    const auto version = ReadVersion("MDMP", f);
    if (version == 0) {
        f.SeekSet(section_start);
        return true;
    }
    if (version != 1 || !CanReadBytes(f, 4)) return false;
    const uint32_t end = f.ReadUint32();
    if (end < f.Tell() || end > f.Size()) return false;
    const auto can_read = [&](uint64_t bytes) {
        return f.Tell() <= end && bytes <= static_cast<uint64_t>(end - f.Tell());
    };
    const size_t chunk_count = mdl.static_chunks.empty() ? 1 : mdl.static_chunks.size();
    auto& chunks = mdl.puppet->morph_chunks;
    chunks.resize(chunk_count);
    for (size_t index = 0; index < chunk_count; ++index) {
        auto& chunk = chunks[index];
        if (!can_read(2)) return false;
        const uint16_t count = f.ReadUint16();
        if (count == 0) continue;
        const uint32_t info = mdl.static_chunks.empty() ? mdl.chunk_info
                                                       : mdl.static_chunks[index].chunk_info;
        constexpr uint32_t kNormalDelta = 1u << 10;
        constexpr uint32_t kAdditionalMorphStreams = (1u << 11) | (1u << 12) | (1u << 13);
        if ((info & kAdditionalMorphStreams) != 0) {
            LOG_ERROR("MDMP chunk %zu has unsupported additional streams info=%u: %s",
                      index, info, mdl.source_path.c_str());
            return false;
        }
        if (!can_read(8)) return false;
        chunk.scale = f.ReadFloat();
        chunk.vertex_count = f.ReadUint32();
        chunk.has_normals = (info & kNormalDelta) != 0;
        const size_t geometry_vertices = mdl.static_chunks.empty() ? mdl.vertexs.size()
            : mdl.static_chunks[index].vertex_blob.size() / mdl.static_chunks[index].vertex_stride;
        if (chunk.vertex_count != geometry_vertices || !std::isfinite(chunk.scale)) return false;
        chunk.targets.resize(count);
        for (auto& target : chunk.targets) {
            if (!can_read(8)) return false;
            target.identity = f.ReadUint64();
            // Names and sized streams must remain inside this section, even when a subsequent
            // model section contains enough bytes to make an unbounded read appear successful.
            bool terminated = false;
            while (can_read(1)) {
                const char c = static_cast<char>(f.ReadUint8());
                if (c == '\0') { terminated = true; break; }
                target.name.push_back(c);
            }
            if (!terminated) return false;
            const auto read_delta = [&](std::vector<int16_t>& values) {
                if (!can_read(4)) return false;
                const uint32_t bytes = f.ReadUint32();
                const uint64_t expected = static_cast<uint64_t>(chunk.vertex_count) * 3 * sizeof(int16_t);
                if (bytes != expected || !can_read(bytes)) return false;
                values.resize(bytes / sizeof(int16_t));
                for (auto& value : values) value = f.ReadInt16();
                return true;
            };
            if (!read_delta(target.positions) ||
                (chunk.has_normals && !read_delta(target.normals))) return false;
        }
    }
    if (f.Tell() != end) return false;
    // Animation indices address the target order of their own geometry chunk. Validate after
    // both sections are available so runtime interpolation never crosses chunk ownership.
    for (const auto& animation : mdl.puppet->anims) {
        for (size_t index = 0; index < animation.morph_chunks.size(); ++index) {
            for (const auto& curve : animation.morph_chunks[index].curves) {
                if (curve.target_index >= chunks[index].targets.size()) {
                    LOG_ERROR("MDLA animation %d chunk %zu morph target %u is out of range: %s",
                              animation.id, index, curve.target_index, mdl.source_path.c_str());
                    return false;
                }
            }
        }
    }
    return true;
}

bool ReadModelChunkGroups(fs::IBinaryStream& f, size_t chunk_count) {
    // Version 26 stores model-wide settings after the last geometry chunk. Even a
    // model without groups has both words before the first tagged section.
    if (!CanReadBytes(f, 8)) return false;
    const uint32_t flags = f.ReadUint32();
    const uint32_t group_count = f.ReadUint32();
    for (uint32_t group = 0; group < group_count; ++group) {
        if (!CanReadBytes(f, 6)) return false;
        const uint16_t selected = f.ReadUint16();
        const uint32_t variants = f.ReadUint32();
        if (variants == 0 || (selected != UINT16_MAX && selected >= variants)) return false;
        for (uint32_t variant = 0; variant < variants; ++variant) {
            if (!CanReadBytes(f, 4)) return false;
            const uint32_t count = f.ReadUint32();
            if (count == 0 || !CanReadBytes(f, static_cast<uint64_t>(count) * 4)) return false;
            for (uint32_t i = 0; i < count; ++i) {
                if (f.ReadUint32() >= chunk_count) return false;
            }
        }
    }
    // These flags introduce additional model tables before the section tags.
    constexpr uint32_t kAdditionalModelTables = (1u << 2) | (1u << 3);
    return (flags & kAdditionalModelTables) == 0;
}

bool ReadPuppetSkeletonAndAnimations(fs::MemBinaryStream& f, std::string_view path,
                                     WPMdl& mdl) {
    const std::string str_path(path);
    if (mdl.mdlv >= 26) {
        if (!ReadModelChunkGroups(f, mdl.static_chunks.empty() ? 1 : mdl.static_chunks.size())) {
            LOG_ERROR("invalid or unsupported model group data: %s", str_path.c_str());
            return false;
        }
        if (!CanReadBytes(f, 9)) return false;
        mdl.mdls = ReadVersion("MDLS", f);
    } else {
        mdl.mdls = SeekNextMDLVersion(f, "MDLS");
    }
    if (mdl.mdls == 0) {
        LOG_ERROR("failed to locate MDLS section: %s", str_path.c_str());
        return false;
    }

    if (!CanReadBytes(f, 8)) return false;
    const uint32_t bones_file_end = f.ReadUint32();
    if (bones_file_end > f.Size() || (bones_file_end && bones_file_end < f.Tell() + 4)) return false;
    const idx bones_end = bones_file_end ? static_cast<idx>(bones_file_end) : f.Size();

    const uint16_t bones_num = f.ReadUint16();
    f.ReadUint16(); // MDLS bone-table header value.

    mdl.puppet  = std::make_shared<WPPuppet>();
    auto& bones = mdl.puppet->bones;
    auto& anims = mdl.puppet->anims;

    bones.resize(bones_num);
    for (uint i = 0; i < bones_num; i++) {
        auto& bone = bones[i];
        if (!ReadBoundedString(f, bone.name, bones_end) || bones_end - f.Tell() < 12 + 64)
            return false;
        f.ReadInt32(); // Authored MDLS bone metadata.

        bone.parent = f.ReadUint32();
        if (bone.parent >= i && ! bone.noParent()) {
            LOG_INFO("mdl bone %u has out-of-order parent index %u, fallback to root",
                     i,
                     bone.parent);
            bone.parent = 0xFFFFFFFFu;
        }

        const uint32_t size = f.ReadUint32();
        if (size != 64) {
            LOG_ERROR("mdl unsupport bones size: %d", size);
            return false;
        }
        for (auto column : bone.transform.matrix().colwise()) {
            for (auto& value : column) value = f.ReadFloat();
        }

        std::string simulation;
        if (!ReadBoundedString(f, simulation, bones_end)) return false;
        nlohmann::json simulation_config;
        if (!simulation.empty() && PARSE_JSON(simulation, simulation_config) &&
            simulation_config.is_object()) {
            bone.translation_spring = ReadTranslationSpring(simulation_config);
            bone.rotation_simulation = ReadRotationSimulation(simulation_config);
        }
    }

    if (!bones_file_end && mdl.mdls > 1) {
        const int16_t reserved = f.ReadInt16();
        if (reserved != 0) {
            LOG_INFO("puppet: one unk is not 0, may be wrong");
        }

        const uint8_t has_transforms = f.ReadUint8();
        if (has_transforms) {
            for (uint i = 0; i < bones_num; i++) {
                for (uint j = 0; j < 16; j++) f.ReadFloat();
            }
        }
        const uint32_t metadata_count = f.ReadUint32();
        for (uint i = 0; i < metadata_count; i++) {
            for (int j = 0; j < 3; j++) f.ReadUint32();
        }

        f.ReadUint32(); // MDLS metadata field.

        const uint8_t has_offset_transforms = f.ReadUint8();
        if (has_offset_transforms) {
            for (uint i = 0; i < bones_num; i++) {
                for (uint j = 0; j < 3; j++) f.ReadFloat();
                for (uint j = 0; j < 16; j++) f.ReadFloat();
            }
        }

        const uint8_t has_indices = f.ReadUint8();
        if (has_indices) {
            for (uint i = 0; i < bones_num; i++) f.ReadUint32();
        }
    }

    if (bones_file_end != 0) {
        // Extra skeleton metadata belongs to this section even if it contains bytes
        // resembling an attachment or animation tag.
        if (bones_file_end < f.Tell() || !f.SeekSet(bones_file_end)) return false;
    } else {
        const auto probe_pos = f.Tell();
        bool       aligned   = false;
        for (const auto prefix : { std::string_view("MDAT"), std::string_view("MDLA") }) {
            const auto version = ReadVersion(prefix, f);
            f.SeekSet(probe_pos);
            if (version > 0) {
                aligned = true;
                break;
            }
        }
        constexpr std::array<std::string_view, 2> kAnimSections { "MDAT", "MDLA" };
        if (! aligned) SeekNextMDLSection(f, kAnimSections);
    }

    // Skeletons and animation tables are independent sections. A skinned mesh can retain its
    // bind pose without any MDLA section; reaching the end of the section walk must therefore
    // preserve the parsed skeleton and prepare it with an empty animation list. MDAT attachment
    // matrices still belong to that skeleton whether or not an animation table follows them.
    std::string section_type;
    std::string section_version;
    mdl.mdla = 0;
    do {
        if (f.Tell() >= f.Size()) {
            break;
        }
        std::string section;
        if (!ReadBoundedString(f, section)) return false;
        if (section.length() != 8) continue;

        section_type    = section.substr(0, 4);
        section_version = section.substr(4, 4);
        if (section_type != "MDAT") continue;

        if (!CanReadBytes(f, 6)) return false;
        const uint32_t attachment_end = f.ReadUint32();
        if (attachment_end > f.Size()) return false;
        const idx end = attachment_end ? static_cast<idx>(attachment_end) : f.Size();
        const uint16_t attachment_count = f.ReadUint16();
        for (uint16_t i = 0; i < attachment_count; i++) {
            WPPuppet::Attachment attachment;
            if (end - f.Tell() < 2) return false;
            attachment.bone_index = f.ReadUint16();
            if (!ReadBoundedString(f, attachment.name, end) || end - f.Tell() < 64) return false;
            for (auto column : attachment.transform.matrix().colwise()) {
                for (auto& value : column) value = f.ReadFloat();
            }
            mdl.puppet->attachments.push_back(std::move(attachment));
        }
        if (attachment_end && (f.Tell() > end || !f.SeekSet(end))) return false;
    } while (section_type != "MDLA");

    if (section_type == "MDLA") {
        const auto* version_end = section_version.data() + section_version.size();
        const auto [ptr, error] = std::from_chars(section_version.data(), version_end, mdl.mdla);
        if (error != std::errc() || ptr != version_end) return false;
        if (mdl.mdla != 0) {
            if (mdl.mdla < 1 || mdl.mdla > kCountedTracksVersion) {
                LOG_ERROR("unsupported MDLA version %d: %s", mdl.mdla, str_path.c_str());
                return false;
            }
            if (!CanReadBytes(f, 4)) return false;
            const uint32_t declared_end = f.ReadUint32();
            if (declared_end > static_cast<uint32_t>(f.Size()) ||
                (declared_end > 0 && declared_end < static_cast<uint32_t>(f.Tell()))) {
                LOG_ERROR("MDLA declared end 0x%x is outside file size 0x%llx: %s",
                          declared_end,
                          static_cast<unsigned long long>(f.Size()),
                          str_path.c_str());
                return false;
            }

            if (!CanReadMdla(f, 4, declared_end)) return false;
            const uint32_t animation_count = f.ReadUint32();
            for (uint32_t i = 0; i < animation_count; ++i) {
                WPPuppet::Animation animation {};
                if (!ParseAnimationRecord(f, animation, mdl, declared_end)) {
                    LOG_ERROR("invalid MDLA animation record %u: %s", i, str_path.c_str());
                    return false;
                }
                anims.push_back(std::move(animation));
            }
            if (mdl.mdla == kCountedTracksVersion) {
                // Three model-wide tables follow the clips. Only their empty form can
                // be consumed without additional animation bindings.
                if (!CanReadMdla(f, 12, declared_end) || f.ReadUint32() != 0 ||
                    f.ReadUint32() != 0 || f.ReadUint32() != 0) {
                    LOG_ERROR("missing or unsupported MDLA animation tables: %s", str_path.c_str());
                    return false;
                }
            }
            if (! ConsumeMdlaZeroPadding(f, declared_end, str_path)) return false;
        }
    }

    if (!ReadPuppetMorphTargets(f, mdl)) {
        LOG_ERROR("invalid MDMP target section: %s", str_path.c_str());
        return false;
    }
    mdl.puppet->prepared();
    ComputePuppetAnimationBounds(mdl);
    if (mdl.mdla == 0) {
        LOG_INFO("PuppetSkeletonOnly: path='%s' bones=%zu attachments=%zu animations=0",
                 str_path.c_str(),
                 bones.size(),
                 mdl.puppet->attachments.size());
    }
    LOG_INFO("read puppet: mdlv: %d, nmdls: %d, mdla: %d, bones: %d, anims: %d",
             mdl.mdlv,
             mdl.mdls,
             mdl.mdla,
             mdl.puppet->bones.size(),
             mdl.puppet->anims.size());
    return true;
}
} // namespace

bool WPMdlParser::ParseStaticModel(std::string_view path, fs::VFS& vfs, WPMdl& mdl,
                                   bool load_animation_data) {
    auto str_path = std::string(path);
    auto pfile    = vfs.Open("/assets/" + str_path);
    if (! pfile) {
        LOG_ERROR("static mdl open failed: %s", str_path.c_str());
        return false;
    }

    auto memfile = fs::MemBinaryStream(*pfile);
    auto& f      = memfile;

    mdl = WPMdl {};
    mdl.source_path = str_path;
    mdl.mdlv = ReadMDLVesion(f);
    if (mdl.mdlv <= 0) {
        LOG_ERROR("static mdl version read failed: %s", str_path.c_str());
        return false;
    }

    StaticMdlHeader header;
    if (! ReadStaticMdlHeader(f, mdl.mdlv, str_path, header)) return false;

    const uint32_t mdl_flag = header.mdl_flag;
    const uint32_t chunk_count = header.geometry_chunk_count;
    if (chunk_count == 0) {
        LOG_ERROR("static mdl has no chunks: %s", str_path.c_str());
        return false;
    }
    if (header.material_path_count == 0) {
        LOG_ERROR("static mdl has no material paths: %s", str_path.c_str());
        return false;
    }
    if (header.HasPrefixedMaterialTable() && header.material_path_count < chunk_count) {
        LOG_ERROR("static mdl has fewer prefixed material paths than chunks: %s materials=%u chunks=%u",
                  str_path.c_str(),
                  header.material_path_count,
                  chunk_count);
        return false;
    }

    mdl.kind = WPMdl::MeshKind::Static;
    mdl.static_chunks.clear();
    mdl.static_chunks.reserve(chunk_count);

    const auto prefixed_material_paths = ReadPrefixedStaticMaterialPaths(f, header);

    for (uint32_t chunk_index = 0; chunk_index < chunk_count; chunk_index++) {
        std::string material_json_file;
        if (header.ReadsMaterialStringsPerChunk()) {
            for (uint32_t material_index = 0; material_index < header.material_path_count;
                 material_index++) {
                std::string material_path;
                if (! ReadBoundedString(f, material_path) || material_path.empty()) {
                    LOG_ERROR("static mdl v%d chunk %u material %u is empty: %s",
                              mdl.mdlv,
                              chunk_index,
                              material_index,
                              str_path.c_str());
                    return false;
                }
                if (material_index == 0) material_json_file = std::move(material_path);
            }
        } else {
            material_json_file =
                ReadStaticChunkMaterialPath(f, header, prefixed_material_paths, chunk_index);
        }
        if (material_json_file.empty()) {
            LOG_ERROR("static mdl chunk %u has empty material path: %s",
                      chunk_index,
                      str_path.c_str());
            return false;
        }

        WPMdl::StaticChunk chunk;
        if (header.UsesVersion23Chunks()) {
            if (! ReadStaticV23Chunk(f, std::move(material_json_file), chunk_index, path, chunk)) {
                return false;
            }
        } else if (header.UsesPerChunkVertexFlag()) {
            if (! ReadStaticPerChunkVertexFlagChunk(
                    f, std::move(material_json_file), chunk_index, path, chunk)) {
                return false;
            }
        } else if (! ReadStaticChunk(f, mdl_flag, std::move(material_json_file), chunk)) {
            return false;
        }
        if (header.UsesSkinVariantMaterials()) {
            // Keep the variant table on the parsed chunk so WPSceneParser can apply the model
            // object's skin index after sidecar material remapping. This keeps binary parsing
            // independent from scene-object policy while still preserving the authored skin choice.
            chunk.material_json_variants = prefixed_material_paths;
        }
        mdl.static_chunks.push_back(std::move(chunk));
    }

    const bool has_skinning = std::any_of(
        mdl.static_chunks.begin(), mdl.static_chunks.end(), [](const WPMdl::StaticChunk& chunk) {
            return StaticVertexHasSkinAttributes(chunk.vertex_flag);
        });
    if (load_animation_data && has_skinning) {
        mdl.kind = WPMdl::MeshKind::Puppet;
        return ReadPuppetSkeletonAndAnimations(f, path, mdl);
    }
    return true;
}

bool WPMdlParser::Parse(std::string_view path, fs::VFS& vfs, WPMdl& mdl) {
    auto str_path = std::string(path);
    auto pfile    = vfs.Open("/assets/" + str_path);
    if (! pfile) return false;
    auto memfile  = fs::MemBinaryStream(*pfile);
    auto& f = memfile;

    mdl.source_path = str_path;

    mdl.mdlv = ReadMDLVesion(f);

    int32_t mdl_flag = f.ReadInt32();
    const bool static_image_mesh = mdl_flag == 9;
    if (static_image_mesh) {
        // Flag 9 image puppet files are authored static image meshes, not broken animated
        // puppets. They reuse the puppet slot to carry crop/shape geometry for image layers and
        // intentionally stop before MDLS/MDLA skeleton data, so routing them through the animated
        // puppet reader would either reject them or interpret their compact vertex stream with the
        // wrong stride.
        mdl.kind = WPMdl::MeshKind::StaticImage;
    } else {
        mdl.kind = WPMdl::MeshKind::Puppet;
    }
    f.ReadInt32(); // unk, 1
    f.ReadInt32(); // unk, 1

    mdl.mat_json_file = f.ReadStr();
    // Retain the chunk-info word used by the image instance's direct/private selector. Its bit1
    // also introduces an extra word before bounds and geometry, rather than a vertex-size value.
    mdl.chunk_info = mdl.mdlv >= 4 ? f.ReadUint32() : 0;
    if (mdl.HasImagePrivateChunk()) f.ReadUint32();

    uint32_t curr = f.ReadUint32();
    mdl.vertex_flag = static_image_mesh ? static_image_vertex_size_marker
                                        : std_format_vertex_size_herald_value;

    auto is_vertex_marker = [&](uint32_t value) {
        return static_image_mesh ? value == static_image_vertex_size_marker
            : value == std_format_vertex_size_herald_value ||
              value == alt_format_vertex_size_herald_value;
    };

    // If the uint at the normal vertex size position is 0, this file uses a marker-delimited
    // vertex-size block. Static image puppets have their own marker value because their file
    // family is image-layer geometry rather than animated skeleton data, but the cursor contract is
    // the same: seek the marker, then read the byte size immediately after it.
    if(curr == 0){
        while (! is_vertex_marker(curr) && f.Tell() < f.Size()){
            curr = f.ReadUint32();
        }
        if (! is_vertex_marker(curr)) {
            LOG_ERROR("failed to locate alternative vertex herald 0x%08x", alt_format_vertex_size_herald_value);
            return false;
        }
    }
    // The marker is the actual vertex-layout bitfield, including when it appears
    // without a preceding reserved block. Its normal/tangent bits determine both
    // the file stride and which attributes the GPU mesh exposes.
    if (is_vertex_marker(curr)) {
        mdl.vertex_flag = curr;
        curr = f.ReadUint32();
    }

    uint32_t vertex_size = curr;
    const uint32_t vertex_stride = OfficialVertexStride(mdl.vertex_flag);
    if (vertex_size % vertex_stride != 0) {
        LOG_ERROR("unsupport mdl vertex size %d", vertex_size);
        return false;
    }

    uint32_t vertex_num = vertex_size / vertex_stride;
    mdl.vertexs.resize(vertex_num);
    for (auto& vert : mdl.vertexs) {
        for (auto& v : vert.position) v = f.ReadFloat();
        vert.prelighting_position = vert.position;
        if ((mdl.vertex_flag & kVertexNormalMask) != 0) {
            for (auto& v : vert.normal) v = f.ReadFloat();
        }
        if ((mdl.vertex_flag & kVertexTangentMask) != 0) {
            for (auto& v : vert.tangent) v = f.ReadFloat();
        }
        if (static_image_mesh) {
            // Static image meshes have no skinning attributes. Preserve their
            // authored position, tangent basis and UVs without creating a pose.
            vert.blend_indices = { 0, 0, 0, 0 };
            vert.weight        = { 0.0f, 0.0f, 0.0f, 1.0f };
        } else {
            for (auto& v : vert.blend_indices) v = f.ReadUint32();
            for (auto& v : vert.weight) v = f.ReadFloat();
        }
        for (auto& v : vert.texcoord) v = f.ReadFloat();
    }

    uint32_t indices_size = f.ReadUint32();
    if (indices_size % singile_indices != 0) {
        LOG_ERROR("unsupport mdl indices size %d", indices_size);
        return false;
    }

    uint32_t indices_num = indices_size / singile_indices;
    mdl.indices.resize(indices_num);
    for (auto& id : mdl.indices) {
        for (auto& v : id) v = f.ReadUint16();
    }

    if (static_image_mesh) {
        // Static image puppet meshes end after the index buffer. Returning here makes the contract
        // explicit for callers: the mesh is valid render geometry, but there is no WPPuppet object,
        // no bone uniforms, and no animation state to attach to the scene node.
        LOG_INFO("read static image puppet: mdlv: %d, vertices: %u, indices: %u",
                 mdl.mdlv,
                 vertex_num,
                 indices_num);
        return true;
    }

    if (! ReadPuppetPartsAndMasks(f, path, vertex_num, mdl)) return false;

    return ReadPuppetSkeletonAndAnimations(f, path, mdl);
}

namespace
{

std::vector<int32_t> ResolvePuppetMaskParents(const std::vector<WPMdl::MaskBlock>& masks) {
    std::vector<int32_t> parents(masks.size(), -1);
    for (size_t index = 0; index < masks.size(); ++index) {
        const auto& sources = masks[index].source_part_indices;
        if (sources.empty()) continue;

        // A mask inherits the first authored group that clips all of its source parts.
        // Resolve membership from the complete part lists, independently of the order in
        // which visible parts are drawn or the parent records appear in the asset.
        for (size_t candidate = 0; candidate < masks.size(); ++candidate) {
            if (candidate == index) continue;
            const auto& clipped = masks[candidate].clipped_part_indices;
            if (std::all_of(sources.begin(), sources.end(), [&](uint32_t part) {
                    return std::find(clipped.begin(), clipped.end(), part) != clipped.end();
                })) {
                parents[index] = static_cast<int32_t>(candidate);
                break;
            }
        }

        // Parent assignment is incremental: a later record can close a cycle through an
        // earlier one. Detach the link being assigned, leaving the preceding assignments
        // intact. Building all links before this check would choose a different break point.
        std::vector<bool> visited(masks.size(), false);
        for (int32_t parent = parents[index]; parent >= 0; parent = parents[parent]) {
            if (visited[parent]) {
                parents[index] = -1;
                LOG_INFO("masked draw parent cycle detached: group=%zu", index);
                break;
            }
            visited[parent] = true;
        }
    }
    return parents;
}

void SchedulePuppetParts(const WPMdl& mdl, const std::vector<int32_t>& group_by_part,
                         SceneMesh::MaskedDrawPlan& plan) {
    constexpr uint32_t kDrawInPlace = 1u << 3;
    std::vector<std::vector<int32_t>> groups_after(mdl.parts.size());
    std::vector<std::vector<size_t>>  content(mdl.masks.size());

    // A visible mask source (e.g. the white of an eye) must be painted before the
    // clipped detail, but later overlays such as eyelids must still cover both.
    // Visit parts in mesh order so groups sharing a boundary are ordered by their
    // first clipped part, independently of mask record order or shared identities.
    for (size_t part = 0; part < mdl.parts.size(); ++part) {
        const auto group = group_by_part[part];
        if (group < 0 || (mdl.masks[group].flags & kDrawInPlace)) continue;
        auto& parts = content[group];
        if (parts.empty()) {
            // A source can itself be clipped. Wait for the last source across the
            // entire coverage chain, falling back to the first part for an empty chain.
            std::optional<size_t> last_source;
            for (const auto writer : plan.groups[group].coverageGroups) {
                for (const auto source : mdl.masks[writer].source_part_indices) {
                    if (!last_source || source > *last_source) last_source = source;
                }
            }
            groups_after[last_source.value_or(part)].push_back(group);
            parts.reserve(mdl.masks[group].clipped_part_indices.size());
        }
        parts.push_back(part);
    }

    plan.unmaskedRanges.reserve(mdl.parts.size());
    plan.orderedRanges.reserve(mdl.parts.size());
    const auto emit = [&](size_t index) {
        const auto& part = mdl.parts[index];
        const auto group = group_by_part[index];
        const SceneMesh::DrawRange range {
            .firstIndex = part.first_index,
            .indexCount = part.index_count,
        };
        plan.orderedRanges.push_back({ .range = range, .groupIndex = group });
        if (group < 0) plan.unmaskedRanges.push_back(range);
    };
    for (size_t part = 0; part < mdl.parts.size(); ++part) {
        const auto group = group_by_part[part];
        if (group < 0) emit(part);
        for (const auto pending : groups_after[part]) {
            for (const auto index : content[pending]) emit(index);
        }
        if (group >= 0 && (mdl.masks[group].flags & kDrawInPlace)) emit(part);
    }
}

} // namespace

void WPMdlParser::GenPuppetMesh(SceneMesh& mesh, const WPMdl& mdl) {
    const bool skinned = (mdl.vertex_flag & kStaticSkinnedAttributeMask) != 0;
    const bool has_normal = (mdl.vertex_flag & kVertexNormalMask) != 0;
    const bool has_tangent = (mdl.vertex_flag & kVertexTangentMask) != 0;
    std::vector<SceneVertexArray::SceneVertexAttribute> attributes {
        { WE_IN_POSITION.data(), VertexType::FLOAT3 }
    };
    // One immutable payload can serve both image draw variants: only PRELIGHTINGDUALVERTEX
    // consumes C1, and all skinning inputs retain their original values and index order. Shader
    // attribute reflection selects the required slots for each draw.
    if (skinned) attributes.push_back({ WE_IN_POSITIONC1.data(), VertexType::FLOAT3 });
    if (has_normal) attributes.push_back({ WE_IN_NORMAL.data(), VertexType::FLOAT3 });
    if (has_tangent) attributes.push_back({ WE_IN_TANGENT4.data(), VertexType::FLOAT4 });
    if (skinned) {
        attributes.push_back({ WE_IN_BLENDINDICES.data(), VertexType::UINT4 });
        attributes.push_back({ WE_IN_BLENDWEIGHTS.data(), VertexType::FLOAT4 });
    }
    attributes.push_back({ WE_IN_TEXCOORD.data(), VertexType::FLOAT2 });
    SceneVertexArray vertex(attributes, mdl.vertexs.size());
    std::vector<float> one_vert(vertex.OneSize(), 0.0f);
    for (uint i = 0; i < mdl.vertexs.size(); i++) {
        const auto& v = mdl.vertexs[i];
        size_t slot = 0;
        const auto append = [&](const auto& values) {
            memcpy(one_vert.data() + 4 * slot++, values.data(), sizeof(values));
        };
        append(v.position);
        if (skinned) append(v.prelighting_position);
        if (has_normal) append(v.normal);
        if (has_tangent) append(v.tangent);
        if (skinned) {
            append(v.blend_indices);
            append(v.weight);
        }
        append(v.texcoord);
        vertex.SetVertexs(i, one_vert);
    }
    if (wallpaper::diagnostics::Options().trace_puppet_vertex_input) {
        float max_position_delta = 0.0f;
        for (const auto& v : mdl.vertexs) {
            const Eigen::Vector3f delta = Eigen::Vector3f(v.prelighting_position.data()) -
                                          Eigen::Vector3f(v.position.data());
            max_position_delta = std::max(max_position_delta, delta.norm());
        }
        LOG_INFO("ScenePuppetVertexInput: asset='%s' layout=0x%08x vertices=%zu "
                 "stride=%zu normal=%s tangent=%s dual-position=%s max-position-delta=%.6f",
                 mdl.source_path.c_str(), mdl.vertex_flag, mdl.vertexs.size(),
                 vertex.OneSizeOf(), has_normal ? "true" : "false",
                 has_tangent ? "true" : "false", skinned ? "true" : "false",
                 max_position_delta);
    }
    std::vector<uint32_t> indices;
    size_t                u16_count = mdl.indices.size() * 3;
    indices.resize(u16_count / 2 + 1);
    memcpy(indices.data(), mdl.indices.data(), u16_count * sizeof(uint16_t));

    mesh.AddVertexArray(std::move(vertex));
    mesh.AddIndexArray(SceneIndexArray(indices));

    SceneMesh::MaskedDrawPlan masked_draw;
    if (! mdl.masks.empty()) {
        // Resolve MDLV part indices at the parser boundary. Renderer code receives only concrete
        // index ranges and a stable authored draw schedule, so it never needs to understand MDLV
        // part tables or rebuild a range-to-mask lookup during Vulkan pass preparation.
        const auto parents = ResolvePuppetMaskParents(mdl.masks);
        std::vector<int32_t> group_by_part(mdl.parts.size(), -1);
        masked_draw.groups.reserve(mdl.masks.size());
        for (size_t group_index = 0; group_index < mdl.masks.size(); group_index++) {
            const auto& mask = mdl.masks[group_index];
            SceneMesh::MaskedDrawGroup group;
            group.identity = mask.identity;
            group.maskTexture = mask.material;
            group.blend = (mask.flags & 1u) != 0 ? BlendMode::Additive : BlendMode::Translucent;
            group.inverted = (mask.flags & 2u) != 0;
            for (int32_t parent = parents[group_index]; parent >= 0; parent = parents[parent]) {
                group.coverageGroups.push_back(static_cast<uint32_t>(parent));
            }
            group.coverageGroups.push_back(static_cast<uint32_t>(group_index));
            group.maskRanges.reserve(mask.source_part_indices.size());
            for (const auto part_index : mask.source_part_indices) {
                const auto& part = mdl.parts[part_index];
                group.maskRanges.push_back(
                    { .firstIndex = part.first_index, .indexCount = part.index_count });
            }
            group.contentRanges.reserve(mask.clipped_part_indices.size());
            for (const auto part_index : mask.clipped_part_indices) {
                const auto& part = mdl.parts[part_index];
                group.contentRanges.push_back(
                    { .firstIndex = part.first_index, .indexCount = part.index_count });
                // Preserve the established last-mask-wins rule for malformed overlapping metadata.
                // Valid Wallpaper Engine assets assign a clipped part to exactly one mask group.
                group_by_part[part_index] = static_cast<int32_t>(group_index);
            }
            masked_draw.groups.push_back(std::move(group));
        }

        SchedulePuppetParts(mdl, group_by_part, masked_draw);
    }
    const uint32_t bone_count = mdl.puppet != nullptr
                                    ? static_cast<uint32_t>(mdl.puppet->bones.size())
                                    : 0;
    if (! masked_draw.empty()) {
        LOG_INFO("build masked draw plan: groups=%zu unmasked-ranges=%zu ordered-ranges=%zu "
                 "bones=%u",
                 masked_draw.groups.size(),
                 masked_draw.unmaskedRanges.size(),
                 masked_draw.orderedRanges.size(),
                 bone_count);
        for (size_t group_index = 0; group_index < masked_draw.groups.size(); group_index++) {
            const auto& group = masked_draw.groups[group_index];
            LOG_INFO("masked draw group: group=%zu texture='%s' mask-ranges=%zu "
                     "content-ranges=%zu identity=%llu blend=%d inverted=%s ancestors=%zu",
                     group_index,
                     group.maskTexture.c_str(),
                     group.maskRanges.size(),
                     group.contentRanges.size(),
                     static_cast<unsigned long long>(group.identity),
                     static_cast<int>(group.blend), group.inverted ? "true" : "false",
                     group.coverageGroups.size() - 1);
            if (wallpaper::diagnostics::Options().trace_masked_draw) {
                for (size_t step = 0; step < group.coverageGroups.size(); ++step) {
                    LOG_INFO("masked draw ancestry: group=%zu step=%zu source-group=%u",
                             group_index, step, group.coverageGroups[step]);
                }
            }
            for (const auto& range : group.maskRanges) {
                LOG_INFO("masked draw range: group=%zu role=mask first-index=%u "
                         "index-count=%u",
                         group_index,
                         range.firstIndex,
                         range.indexCount);
            }
            for (const auto& range : group.contentRanges) {
                LOG_INFO("masked draw range: group=%zu role=content first-index=%u "
                         "index-count=%u",
                         group_index,
                         range.firstIndex,
                         range.indexCount);
            }
        }
    }
    mesh.SetMaskedDraw(std::move(masked_draw));
    mesh.SetSkinning({ .boneCount = bone_count });
    mesh.SetFileImmutable(true);
    if (mdl.asset_bounds.IsFiniteAndOrdered()) {
        mesh.SetBounds(mdl.asset_bounds.min, mdl.asset_bounds.max);
    }
}

void WPMdlParser::GenStaticMesh(SceneMesh& mesh, const WPMdl::StaticChunk& chunk) {
    const uint32_t stride = chunk.vertex_stride != 0
                                ? chunk.vertex_stride
                                : OfficialVertexStride(chunk.vertex_flag);
    const size_t vertex_count = stride > 0 ? chunk.vertex_blob.size() / stride : 0;
    auto         attrs        = BuildOfficialStaticVertexAttributes(chunk.vertex_flag);
    SceneVertexArray vertex(attrs, vertex_count);
    if (vertex.OneSizeOf() != stride ||
        ! vertex.SetPackedBytes(chunk.vertex_blob)) {
        LOG_ERROR("static mesh packed layout mismatch: flag=0x%x blob=%zu stride=%u packed=%zu",
                  chunk.vertex_flag,
                  chunk.vertex_blob.size(),
                  stride,
                  vertex.OneSizeOf());
        return;
    }

    const bool need_uint32 = chunk.index_element_bytes == 4;
    if (need_uint32) {
        std::vector<uint32_t> indices;
        indices.reserve(chunk.indices.size() * 3);
        for (const auto& triangle : chunk.indices) {
            indices.insert(indices.end(), triangle.begin(), triangle.end());
        }
        mesh.AddVertexArray(std::move(vertex));
        mesh.AddIndexArray(SceneIndexArray(indices));
        mesh.SetIndexElementBytes(4);
    } else {
        std::vector<uint16_t> packed;
        packed.reserve(chunk.indices.size() * 3);
        for (const auto& triangle : chunk.indices) {
            packed.push_back(static_cast<uint16_t>(triangle[0]));
            packed.push_back(static_cast<uint16_t>(triangle[1]));
            packed.push_back(static_cast<uint16_t>(triangle[2]));
        }
        std::vector<uint32_t> indices;
        indices.resize(packed.size() / 2 + 1);
        memcpy(indices.data(), packed.data(), packed.size() * sizeof(uint16_t));
        mesh.AddVertexArray(std::move(vertex));
        mesh.AddIndexArray(SceneIndexArray(indices));
        mesh.SetIndexElementBytes(2);
    }
    mesh.SetFileImmutable(true);
    mesh.SetBounds(Eigen::Vector3f(chunk.bounds_min[0], chunk.bounds_min[1], chunk.bounds_min[2]),
                   Eigen::Vector3f(chunk.bounds_max[0], chunk.bounds_max[1], chunk.bounds_max[2]));
}

void WPMdlParser::AddPuppetShaderInfo(WPShaderInfo& info, const WPMdl& mdl) {
    info.combos["SKINNING"]  = "1";
    info.combos["BONECOUNT"] = std::to_string(mdl.puppet->bones.size());
    if (mdl.HasImageBoneOpacity()) info.combos["SKINNING_ALPHA"] = "1";
}

void WPMdlParser::AddPuppetMatInfo(wpscene::WPMaterial& mat, const WPMdl& mdl,
                                  PuppetShaderRole role) {
    mat.combos["SKINNING"]  = 1;
    mat.combos["BONECOUNT"] = (i32)mdl.puppet->bones.size();
    mat.use_puppet          = true;
    // The final image draw applies bone opacity once. Prelighting only supplies the lit
    // source texture; applying opacity there as well would multiply it again on publication.
    if (role == PuppetShaderRole::Image && mdl.HasImageBoneOpacity()) {
        mat.combos["SKINNING_ALPHA"] = 1;
    }
}
