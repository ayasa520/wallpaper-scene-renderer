#include "WPShaderParser.hpp"

#include "Fs/IBinaryStream.h"
#include "BuiltinShaderHeaders.hpp"
#include "Utils/Logging.h"
#include "WPJson.hpp"

#include "wpscene/WPUniform.h"
#include "Fs/VFS.h"
#include "Utils/Sha.hpp"
#include "Utils/String.h"
#include "WPCommon.hpp"

#include "Vulkan/ShaderComp.hpp"
#include "Vulkan/Shader.hpp"
#include "SpecTexs.hpp"

#include <SPIRV-Reflect/spirv_reflect.h>
#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <sstream>
#include <string>

static constexpr std::string_view SHADER_PLACEHOLD { "__SHADER_PLACEHOLD__" };

#define SHADER_DIR    "spvs01"
#define SHADER_SUFFIX "spvs"
#define SHADER_META_DIR "pre-shaders01"
#define SHADER_META_SUFFIX "wpmeta"
#define SHADER_SRC_DIR "prepared-shaders02"
#define SHADER_SRC_SUFFIX "wpsrc"

static constexpr int              kPreShaderMetadataVersion { 10 };
static constexpr int              kPreparedShaderSourceVersion { 16 };
static constexpr int              kShaderBinaryVersion { 5 };
static constexpr std::string_view kPreparedShaderPipelineKey {
    "prepared-shader-v37-vertex-transform\n"
};

using namespace wallpaper;

namespace
{
inline void ApplyKnownIncludeSourceFixes(std::string_view include_name, std::string& source) {
    if (include_name != "common_perspective.h" ||
        source.find("_ww_squareToQuadColumnVectorCompat") != std::string::npos) {
        return;
    }

    // `common_perspective.h` is authored for WE's HLSL row-vector helper contract:
    // `squareToQuad()` builds a projective matrix with HLSL row indexing, `inverse(mat3)` returns a
    // matrix built from scalar constructor arguments, and callers use `mul(vec, matrix)`. Hanabi's
    // DXC bridge swaps authored `mul(vec, matrix)` into column-vector math, while the GLSL matrix
    // constructor bridge below now also converts scalar `mat3(...)` constructors to GLSL column
    // semantics. Those two bridges together mean the stock HLSL `inverse(mat3)` already produces
    // the transposed inverse needed by column-vector multiplication. Returning a further
    // `transpose(squareToQuad(...))` here double-transposes EffectPerspectiveUV and makes direct
    // draw perspective effects disappear, so this include-level shim now preserves the row-form
    // `squareToQuad()` output and lets `inverse()` perform the single required conversion.
    source.append(R"(

#if HLSL
#ifndef WW_COMMON_PERSPECTIVE_COLUMN_VECTOR_COMPAT
#define WW_COMMON_PERSPECTIVE_COLUMN_VECTOR_COMPAT 1
mat3 _ww_squareToQuadColumnVectorCompat(vec2 p0, vec2 p1, vec2 p2, vec2 p3) {
    return squareToQuad(p0, p1, p2, p3);
}
#endif
#define squareToQuad _ww_squareToQuadColumnVectorCompat
#endif
)");
}

inline size_t SkipWhitespace(std::string_view source, size_t pos) {
    while (pos < source.size() && std::isspace(static_cast<unsigned char>(source[pos]))) {
        pos++;
    }
    return pos;
}

inline char PrevNonWhitespace(std::string_view source, size_t pos) {
    while (pos > 0) {
        pos--;
        if (! std::isspace(static_cast<unsigned char>(source[pos]))) return source[pos];
    }
    return '\0';
}

inline bool LooksLikeObjectKeyAfterComma(std::string_view source, size_t pos) {
    pos = SkipWhitespace(source, pos);
    if (pos >= source.size() || source[pos] != '"') return false;

    bool saw_char { false };
    bool escaped { false };
    pos++;
    while (pos < source.size()) {
        const char ch = source[pos];
        if (escaped) {
            escaped  = false;
            saw_char = true;
            pos++;
            continue;
        }
        if (ch == '\\') {
            escaped = true;
            pos++;
            continue;
        }
        if (ch == '"') break;
        saw_char = true;
        pos++;
    }

    if (pos >= source.size() || ! saw_char) return false;
    pos = SkipWhitespace(source, pos + 1);
    return pos < source.size() && source[pos] == ':';
}

inline bool LooksLikeContainerClose(std::string_view source, size_t pos) {
    if (pos >= source.size() || (source[pos] != '}' && source[pos] != ']')) return false;

    pos = SkipWhitespace(source, pos + 1);
    return pos >= source.size() || source[pos] == ',' || source[pos] == '}' || source[pos] == ']';
}

inline std::string TruncateMetadataSnippet(std::string_view source) {
    constexpr size_t max_len { 120 };
    if (source.size() <= max_len) return std::string(source);
    return std::string(source.substr(0, max_len - 3)) + "...";
}

inline bool IsIdentifierStart(char ch) {
    const auto uch = static_cast<unsigned char>(ch);
    return std::isalpha(uch) || ch == '_';
}

inline bool IsIdentifierContinue(char ch) {
    const auto uch = static_cast<unsigned char>(ch);
    return std::isalnum(uch) || ch == '_';
}

inline size_t SkipIdentifier(std::string_view source, size_t pos) {
    while (pos < source.size() && IsIdentifierContinue(source[pos])) {
        pos++;
    }
    return pos;
}

inline size_t SkipBalanced(std::string_view source, size_t pos, char open_ch, char close_ch) {
    if (pos >= source.size() || source[pos] != open_ch) return std::string::npos;

    int depth { 0 };
    while (pos < source.size()) {
        if (source[pos] == open_ch) {
            depth++;
        } else if (source[pos] == close_ch) {
            depth--;
            if (depth == 0) return pos + 1;
        }
        pos++;
    }
    return std::string::npos;
}

inline bool ReplaceAll(std::string& text, std::string_view from, std::string_view to) {
    if (from.empty()) return false;

    bool   changed { false };
    size_t pos { 0 };
    while ((pos = text.find(from, pos)) != std::string::npos) {
        text.replace(pos, from.size(), to);
        pos += to.size();
        changed = true;
    }
    return changed;
}

inline std::string_view TrimLeadingHorizontalWhitespace(std::string_view source) {
    const auto pos = source.find_first_not_of(" \t\r");
    if (pos == std::string_view::npos) return {};
    return source.substr(pos);
}

inline bool StartsWithToken(std::string_view source, std::string_view token) {
    if (source.size() < token.size()) return false;
    if (source.substr(0, token.size()) != token) return false;
    return source.size() == token.size() ||
           ! IsIdentifierContinue(source[token.size()]);
}

inline void UpdateBraceDepth(std::string_view line, int& brace_depth, bool& in_block_comment) {
    bool in_string { false };
    bool escaped { false };
    char quote { '\0' };

    for (size_t i = 0; i < line.size(); i++) {
        const char ch = line[i];
        const char next = i + 1 < line.size() ? line[i + 1] : '\0';

        if (in_block_comment) {
            if (ch == '*' && next == '/') {
                in_block_comment = false;
                i++;
            }
            continue;
        }

        if (in_string) {
            if (escaped) {
                escaped = false;
                continue;
            }
            if (ch == '\\') {
                escaped = true;
                continue;
            }
            if (ch == quote) in_string = false;
            continue;
        }

        if (ch == '/' && next == '/') break;
        if (ch == '/' && next == '*') {
            in_block_comment = true;
            i++;
            continue;
        }
        if (ch == '"' || ch == '\'') {
            in_string = true;
            quote     = ch;
            continue;
        }

        if (ch == '{') {
            brace_depth++;
        } else if (ch == '}' && brace_depth > 0) {
            brace_depth--;
        }
    }
}

inline size_t FindStatementTerminator(std::string_view text, size_t pos) {
    bool in_block_comment { false };
    bool in_string { false };
    bool escaped { false };
    char quote { '\0' };
    int  paren_depth { 0 };
    int  bracket_depth { 0 };

    while (pos < text.size()) {
        const char ch   = text[pos];
        const char next = pos + 1 < text.size() ? text[pos + 1] : '\0';

        if (in_block_comment) {
            if (ch == '*' && next == '/') {
                in_block_comment = false;
                pos += 2;
                continue;
            }
            pos++;
            continue;
        }

        if (in_string) {
            if (escaped) {
                escaped = false;
                pos++;
                continue;
            }
            if (ch == '\\') {
                escaped = true;
                pos++;
                continue;
            }
            if (ch == quote) in_string = false;
            pos++;
            continue;
        }

        if (ch == '/' && next == '/') {
            const auto line_end = text.find('\n', pos);
            return line_end == std::string_view::npos ? std::string::npos : line_end;
        }
        if (ch == '/' && next == '*') {
            in_block_comment = true;
            pos += 2;
            continue;
        }
        if (ch == '"' || ch == '\'') {
            in_string = true;
            quote     = ch;
            pos++;
            continue;
        }

        if (ch == '(') paren_depth++;
        else if (ch == ')' && paren_depth > 0) paren_depth--;
        else if (ch == '[') bracket_depth++;
        else if (ch == ']' && bracket_depth > 0) bracket_depth--;
        else if (ch == ';' && paren_depth == 0 && bracket_depth == 0) return pos;

        pos++;
    }

    return std::string::npos;
}

struct DeclMatch {
    size_t      start { 0 };
    size_t      end { 0 };
    size_t      keep_prefix { 0 };
    std::string storage;
    std::string type;
    std::string name;
    std::string array;
};

inline std::optional<DeclMatch> TryParseDeclLine(
    std::string_view src,
    size_t line_start,
    std::initializer_list<std::string_view> storage_keywords) {
    size_t line_end = src.find('\n', line_start);
    if (line_end == std::string_view::npos) line_end = src.size();
    std::string_view line = src.substr(line_start, line_end - line_start);

    size_t pos = SkipWhitespace(line, 0);
    if (pos >= line.size() || ! IsIdentifierStart(line[pos])) return std::nullopt;

    const auto storage_end = SkipIdentifier(line, pos);
    const auto storage     = line.substr(pos, storage_end - pos);
    bool       matched_storage { false };
    for (auto keyword : storage_keywords) {
        if (storage == keyword) {
            matched_storage = true;
            break;
        }
    }
    if (! matched_storage) return std::nullopt;

    pos = SkipWhitespace(line, storage_end);
    if (pos >= line.size() || ! IsIdentifierStart(line[pos])) return std::nullopt;
    auto type_end = SkipIdentifier(line, pos);
    auto type     = line.substr(pos, type_end - pos);
    if (type == "highp" || type == "mediump" || type == "lowp") {
        pos = SkipWhitespace(line, type_end);
        if (pos >= line.size() || ! IsIdentifierStart(line[pos])) return std::nullopt;
        type_end = SkipIdentifier(line, pos);
        type     = line.substr(pos, type_end - pos);
    }

    pos = SkipWhitespace(line, type_end);
    if (pos >= line.size() || ! IsIdentifierStart(line[pos])) return std::nullopt;
    const auto name_end = SkipIdentifier(line, pos);
    const auto name     = line.substr(pos, name_end - pos);

    pos = SkipWhitespace(line, name_end);
    if (pos < line.size() && line[pos] == '.' &&
        (storage == "attribute" || storage == "varying" || storage == "in" || storage == "out")) {
        // Some Workshop effects export declarations such as `varying vec4 v_Size.xy;`. The suffix
        // is a stray swizzle on the declaration, while later `v_Size.xy` expressions are valid.
        // Treat the declaration as `v_Size` so the DXC bridge strips it and emits a valid interface.
        pos++;
        if (pos >= line.size() || ! IsIdentifierStart(line[pos])) return std::nullopt;
        const auto suffix_end = SkipIdentifier(line, pos);
        pos = SkipWhitespace(line, suffix_end);
    }

    std::string array;
    if (pos < line.size() && line[pos] == '[') {
        const auto array_begin = pos;
        pos                    = SkipBalanced(line, pos, '[', ']');
        if (pos == std::string::npos || pos <= array_begin) return std::nullopt;
        array = std::string(line.substr(array_begin, pos - array_begin));
        pos   = SkipWhitespace(line, pos);
    }

    if (pos >= line.size() || line[pos] != ';') return std::nullopt;
    return DeclMatch { .start       = line_start,
                       .end         = line_start + pos + 1,
                       .keep_prefix = 0,
                       .storage     = std::string(storage),
                       .type        = std::string(type),
                       .name        = std::string(name),
                       .array       = std::move(array) };
}

template<typename Fn>
inline void ForEachDeclLine(std::string_view src,
                            std::initializer_list<std::string_view> storage_keywords,
                            Fn&& fn) {
    size_t line_start { 0 };
    while (line_start <= src.size()) {
        if (auto match = TryParseDeclLine(src, line_start, storage_keywords); match.has_value()) {
            auto out = *match;
            if (line_start > 0 && src[line_start - 1] == '\n') {
                out.start       = line_start - 1;
                out.keep_prefix = 1;
            }
            fn(out);
        }

        const auto line_end = src.find('\n', line_start);
        if (line_end == std::string_view::npos) break;
        line_start = line_end + 1;
    }
}

inline bool IsSamplerType(std::string_view type) {
    return type == "sampler2D" || type == "sampler3D" || type == "samplerCube" ||
        type == "sampler2DComparison" || type == "sampler2DShadow" ||
        type == "sampler2DBackBuffer";
}

inline std::string ToHLSLType(std::string_view type) {
    if (type == "vec2") return "float2";
    if (type == "vec3") return "float3";
    if (type == "vec4") return "float4";
    if (type == "ivec2") return "int2";
    if (type == "ivec3") return "int3";
    if (type == "ivec4") return "int4";
    if (type == "uvec2") return "uint2";
    if (type == "uvec3") return "uint3";
    if (type == "uvec4") return "uint4";
    if (type == "bvec2") return "bool2";
    if (type == "bvec3") return "bool3";
    if (type == "bvec4") return "bool4";
    if (type == "mat2" || type == "mat2x2") return "float2x2";
    if (type == "mat3" || type == "mat3x3") return "float3x3";
    if (type == "mat4" || type == "mat4x4") return "float4x4";
    // WE uses GLSL matrix type names (`matCxR`: C columns by R rows) inside an HLSL-like shader
    // dialect. HLSL spells matrices as `floatRxC`, so only the type-name indices are swapped here;
    // multiplication semantics are handled once in the DXC prologue instead of by expression-level
    // source transformations.
    if (type == "mat2x3") return "float3x2";
    if (type == "mat2x4") return "float4x2";
    if (type == "mat3x2") return "float2x3";
    if (type == "mat3x4") return "float4x3";
    if (type == "mat4x2") return "float2x4";
    if (type == "mat4x3") return "float3x4";
    return std::string(type);
}

inline std::string MakeDeclLine(const DeclMatch& match) {
    return match.storage + " " + match.type + " " + match.name + match.array + ";";
}

struct IODecl {
    char        storage { 'v' };
    std::string type;
    std::string name;
    std::string array;
};

struct SamplerDecl {
    std::string sampler_type;
    std::string name;
};

inline char StorageCharFor(std::string_view storage) {
    if (storage == "attribute") return 'a';
    if (storage == "in") return 'i';
    if (storage == "out") return 'o';
    return 'v';
}

inline std::optional<IODecl> ParseIODecl(const std::string& line) {
    size_t start = 0;
    while (start < line.size() && std::isspace(static_cast<unsigned char>(line[start]))) start++;
    auto match = TryParseDeclLine(line, start, { "attribute", "varying", "in", "out" });
    if (! match.has_value()) return std::nullopt;
    return IODecl { .storage = StorageCharFor(match->storage),
                    .type    = match->type,
                    .name    = match->name,
                    .array   = match->array };
}

inline void RecordDxcPreprocessorInfo(const std::string& src, ShaderType stage,
                                      WPPreprocessorInfo& process_info) {
    process_info.input.clear();
    process_info.output.clear();
    process_info.uniforms.clear();
    process_info.active_tex_slots.clear();

    ForEachDeclLine(src, { "attribute", "varying", "in", "out" }, [&](const DeclMatch& match) {
        const bool is_input = match.storage == "attribute" ||
            (match.storage == "varying" && stage == ShaderType::FRAGMENT) ||
            (match.storage == "in" && (stage == ShaderType::GEOMETRY || stage == ShaderType::VERTEX));
        const auto line = MakeDeclLine(match);
        if (is_input) process_info.input[match.name] = line;
        else process_info.output[match.name] = line;
    });

    ForEachDeclLine(src, { "uniform" }, [&](const DeclMatch& match) {
        if (IsSamplerType(match.type)) {
            for (uint i = kMaterialTextureCount; i < WE_GLTEX_NAMES.size(); ++i) {
                if (match.name == WE_GLTEX_NAMES[i]) {
                    process_info.active_tex_slots.insert(i);
                    return;
                }
            }
            constexpr std::string_view prefix { "g_Texture" };
            if (match.name.size() > prefix.size() &&
                std::string_view(match.name).substr(0, prefix.size()) == prefix) {
                uint slot { 0 };
                const auto number = std::string_view(match.name).substr(prefix.size());
                auto [ptr, ec] = std::from_chars(number.data(), number.data() + number.size(), slot);
                if (ec == std::errc() && ptr == number.data() + number.size()) {
                    process_info.active_tex_slots.insert(slot);
                }
            }
            return;
        }
        process_info.uniforms[match.name] = ToHLSLType(match.type) + match.array;
    });
}

inline std::pair<std::vector<IODecl>, std::string> ScanAndStripIO(const std::string& src) {
    std::vector<IODecl> decls;
    std::string         out;
    out.reserve(src.size());
    size_t cursor { 0 };
    ForEachDeclLine(src, { "attribute", "varying", "in", "out" }, [&](const DeclMatch& match) {
        out.append(src, cursor, match.start - cursor);
        out.append(src, match.start, match.keep_prefix);
        cursor = match.end;
        decls.push_back(IODecl { .storage = StorageCharFor(match.storage),
                                 .type    = match.type,
                                 .name    = match.name,
                                 .array   = match.array });
    });
    out.append(src, cursor, std::string::npos);
    return { std::move(decls), std::move(out) };
}

inline std::pair<std::vector<SamplerDecl>, std::string> ScanAndStripSamplers(
    const std::string& src) {
    std::vector<SamplerDecl> decls;
    std::string              out;
    out.reserve(src.size());
    size_t cursor { 0 };
    ForEachDeclLine(src, { "uniform" }, [&](const DeclMatch& match) {
        if (! IsSamplerType(match.type)) return;
        out.append(src, cursor, match.start - cursor);
        out.append(src, match.start, match.keep_prefix);
        cursor = match.end;
        decls.push_back(SamplerDecl { .sampler_type = match.type, .name = match.name });
    });
    out.append(src, cursor, std::string::npos);
    return { std::move(decls), std::move(out) };
}

inline std::string StripUniforms(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    size_t cursor { 0 };
    ForEachDeclLine(src, { "uniform" }, [&](const DeclMatch& match) {
        out.append(src, cursor, match.start - cursor);
        out.append(src, match.start, match.keep_prefix);
        cursor = match.end;
    });
    out.append(src, cursor, std::string::npos);
    return out;
}

inline size_t ParseArrayCount(std::string_view array) {
    if (array.size() < 3 || array.front() != '[' || array.back() != ']') return 1;
    const auto inner = array.substr(1, array.size() - 2);
    size_t     count { 0 };
    for (const char ch : inner) {
        if (std::isspace(static_cast<unsigned char>(ch))) continue;
        if (ch < '0' || ch > '9') return 1;
        count = count * 10 + static_cast<size_t>(ch - '0');
    }
    return count == 0 ? 1 : count;
}

struct Std140Layout {
    size_t align { 16 };
    size_t size { 16 };
};

inline Std140Layout Std140Base(std::string_view hlsl_type) {
    if (hlsl_type == "float" || hlsl_type == "int" || hlsl_type == "uint" ||
        hlsl_type == "bool") return { 4, 4 };
    if (hlsl_type == "float2" || hlsl_type == "int2" || hlsl_type == "uint2" ||
        hlsl_type == "bool2") return { 8, 8 };
    if (hlsl_type == "float3" || hlsl_type == "int3" || hlsl_type == "uint3" ||
        hlsl_type == "bool3") return { 16, 12 };
    if (hlsl_type == "float4" || hlsl_type == "int4" || hlsl_type == "uint4" ||
        hlsl_type == "bool4") return { 16, 16 };
    if (hlsl_type.size() == 8 && hlsl_type.substr(0, 5) == "float" &&
        hlsl_type[6] == 'x' && hlsl_type[5] >= '2' && hlsl_type[5] <= '4' &&
        hlsl_type[7] >= '2' && hlsl_type[7] <= '4') {
        return { 16, static_cast<size_t>(hlsl_type[7] - '0') * 16 };
    }
    return { 16, 16 };
}

inline std::string EmitCBufferStd140(const Map<std::string, std::string>& uniforms) {
    if (uniforms.empty()) return {};

    std::string out;
    out += "[[vk::binding(0, 0)]] cbuffer ww_Uniforms {\n";
    size_t offset { 0 };
    for (const auto& [name, type_with_array] : uniforms) {
        std::string type = type_with_array;
        std::string array;
        if (const auto array_pos = type_with_array.find('['); array_pos != std::string::npos) {
            type  = type_with_array.substr(0, array_pos);
            array = type_with_array.substr(array_pos);
        }

        const auto hlsl_type = ToHLSLType(type);
        const auto count     = ParseArrayCount(array);
        const auto layout    = Std140Base(hlsl_type);
        const auto align     = count > 1 ? size_t(16) : layout.align;
        const auto size      = count > 1 ? ((layout.size + 15) & ~size_t(15)) * count
                                         : layout.size;
        offset               = (offset + align - 1) & ~(align - 1);

        const size_t reg  = offset / 16;
        const size_t comp = (offset % 16) / 4;
        const bool is_matrix = hlsl_type.rfind("float", 0) == 0 && hlsl_type.find('x') != std::string::npos;

        out += "    ";
        if (is_matrix) out += "column_major ";
        out += hlsl_type + " " + name + array + " : packoffset(c" + std::to_string(reg);
        if (comp != 0) {
            out += ".";
            out.push_back("xyzw"[comp]);
        }
        out += ");\n";
        offset += size;
    }
    out += "};\n";
    return out;
}

inline bool IsPositionIODecl(const IODecl& decl) {
    return decl.name == "gl_Position" || decl.name == "_ww_sv_position";
}

inline void EmitVSFSStruct(std::string& out, std::string_view name,
                           std::span<const IODecl> decls, bool include_sv_position) {
    out += "struct ";
    out += name;
    out += " {\n";
    if (include_sv_position) out += "    float4 _ww_sv_position : SV_Position;\n";
    for (const auto& decl : decls) {
        // System values have no vertex buffer binding. Keep the viewport
        // index as a built-in when carrying it across the rasterizer.
        std::string_view semantic = decl.name;
        if (decl.name == "gl_VertexID") semantic = "SV_VertexID";
        else if (decl.name == "gl_InstanceID") semantic = "SV_InstanceID";
        else if (decl.name == "gl_ViewportIndex") semantic = "SV_ViewportArrayIndex";
        out.append("    ").append(ToHLSLType(decl.type)).append(" ").append(decl.name)
            .append(decl.array).append(" : ")
            .append(semantic)
            .append(";\n");
    }
    out += "};\n";
}

inline bool IsHlslIdentifierCharacter(char value) {
    return std::isalnum(static_cast<unsigned char>(value)) || value == '_';
}

inline const char* DxcStageLogName(ShaderType stage);

enum class HlslTokenKind {
    Identifier,
    Number,
    Punctuation,
};

struct HlslToken {
    HlslTokenKind kind;
    size_t        begin;
    size_t        end;
};

struct HlslTokens {
    std::vector<HlslToken> tokens;
    std::vector<size_t>    matching_delimiter;
};

inline bool IsHlslIdentifierStart(char value) {
    return std::isalpha(static_cast<unsigned char>(value)) || value == '_';
}

inline std::string_view HlslTokenText(std::string_view source, const HlslToken& token) {
    return source.substr(token.begin, token.end - token.begin);
}

inline bool HlslPunctuationIs(std::string_view source, const HlslToken& token, char value) {
    return token.kind == HlslTokenKind::Punctuation && token.end == token.begin + 1 &&
        source[token.begin] == value;
}

inline std::string HlslDiagnosticSnippet(std::string_view source, size_t offset) {
    constexpr size_t radius = 96;
    const size_t begin = offset > radius ? offset - radius : 0;
    const size_t end   = std::min(source.size(), offset + radius);
    std::string  snippet(source.substr(begin, end - begin));
    std::replace(snippet.begin(), snippet.end(), '\n', ' ');
    std::replace(snippet.begin(), snippet.end(), '\r', ' ');
    return snippet;
}

inline void LogHlslAdapterError(std::string_view shader_name, ShaderType stage,
                                std::string_view message, std::string_view source,
                                size_t offset) {
    const auto snippet = HlslDiagnosticSnippet(source, offset);
    LOG_ERROR("DXC WE adapter failed shader='%.*s' stage=%s byte=%zu: %.*s; source='%s'",
              static_cast<int>(shader_name.size()),
              shader_name.data(),
              DxcStageLogName(stage),
              offset,
              static_cast<int>(message.size()),
              message.data(),
              snippet.c_str());
}

inline bool TokenizeHlslForRewrite(std::string_view source, std::string_view shader_name,
                                   ShaderType stage, HlslTokens& result) {
    result = {};
    struct Delimiter {
        char   value;
        size_t token_index;
    };
    std::vector<Delimiter> delimiters;
    bool                   line_has_code { false };

    const auto emit = [&](HlslTokenKind kind, size_t begin, size_t end) {
        result.tokens.push_back(HlslToken { kind, begin, end });
        result.matching_delimiter.push_back(std::numeric_limits<size_t>::max());
    };
    const auto fail = [&](std::string_view message, size_t offset) {
        LogHlslAdapterError(shader_name, stage, message, source, offset);
        return false;
    };

    size_t pos { 0 };
    while (pos < source.size()) {
        const char ch = source[pos];
        if (ch == '\n' || ch == '\r') {
            if (ch == '\r' && pos + 1 < source.size() && source[pos + 1] == '\n') pos++;
            pos++;
            line_has_code = false;
            continue;
        }
        if (ch == ' ' || ch == '\t' || ch == '\f' || ch == '\v') {
            pos++;
            continue;
        }
        if (ch == '/' && pos + 1 < source.size() && source[pos + 1] == '/') {
            pos += 2;
            while (pos < source.size() && source[pos] != '\n' && source[pos] != '\r') pos++;
            continue;
        }
        if (ch == '/' && pos + 1 < source.size() && source[pos + 1] == '*') {
            const size_t comment_start = pos;
            pos += 2;
            bool closed { false };
            while (pos + 1 < source.size()) {
                if (source[pos] == '\n' || source[pos] == '\r') line_has_code = false;
                if (source[pos] == '*' && source[pos + 1] == '/') {
                    pos += 2;
                    closed = true;
                    break;
                }
                pos++;
            }
            if (! closed) return fail("unterminated block comment", comment_start);
            continue;
        }
        if (ch == '#' && ! line_has_code) {
            // Preprocessor directives are not HLSL statements. Skip the complete logical line,
            // including backslash continuations, so delimiter-looking macro text is never parsed.
            pos++;
            while (pos < source.size()) {
                if (source[pos] == '\n' || source[pos] == '\r') {
                    size_t previous = pos;
                    while (previous > 0 &&
                           (source[previous - 1] == ' ' || source[previous - 1] == '\t')) {
                        previous--;
                    }
                    const bool continued = previous > 0 && source[previous - 1] == '\\';
                    if (source[pos] == '\r' && pos + 1 < source.size() &&
                        source[pos + 1] == '\n') {
                        pos++;
                    }
                    pos++;
                    if (! continued) break;
                    continue;
                }
                pos++;
            }
            line_has_code = false;
            continue;
        }
        if (ch == '"' || ch == '\'') {
            const size_t literal_start = pos;
            const char   quote         = ch;
            bool         escaped { false };
            bool         closed { false };
            pos++;
            while (pos < source.size()) {
                const char current = source[pos++];
                if (escaped) {
                    escaped = false;
                    continue;
                }
                if (current == '\\') {
                    escaped = true;
                    continue;
                }
                if (current == quote) {
                    closed = true;
                    break;
                }
                if (current == '\n' || current == '\r') {
                    return fail("unterminated string or character literal", literal_start);
                }
            }
            if (! closed) return fail("unterminated string or character literal", literal_start);
            line_has_code = true;
            continue;
        }
        if (IsHlslIdentifierStart(ch)) {
            const size_t begin = pos++;
            while (pos < source.size() && IsHlslIdentifierCharacter(source[pos])) pos++;
            emit(HlslTokenKind::Identifier, begin, pos);
            line_has_code = true;
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(ch))) {
            const size_t begin = pos++;
            while (pos < source.size()) {
                const char current = source[pos];
                if (! IsHlslIdentifierCharacter(current) && current != '.') break;
                pos++;
            }
            emit(HlslTokenKind::Number, begin, pos);
            line_has_code = true;
            continue;
        }

        const size_t token_index = result.tokens.size();
        emit(HlslTokenKind::Punctuation, pos, pos + 1);
        line_has_code = true;
        if (ch == '(' || ch == '{' || ch == '[') {
            delimiters.push_back(Delimiter { ch, token_index });
        } else if (ch == ')' || ch == '}' || ch == ']') {
            const char expected = ch == ')' ? '(' : (ch == '}' ? '{' : '[');
            if (delimiters.empty() || delimiters.back().value != expected) {
                return fail("mismatched closing delimiter", pos);
            }
            const size_t opening_index = delimiters.back().token_index;
            delimiters.pop_back();
            result.matching_delimiter[opening_index] = token_index;
            result.matching_delimiter[token_index]   = opening_index;
        }
        pos++;
    }

    if (! delimiters.empty()) {
        const auto& delimiter = delimiters.back();
        return fail("unterminated delimiter", result.tokens[delimiter.token_index].begin);
    }
    return true;
}

inline bool IsHlslDeclarationKeyword(std::string_view token) {
    return token == "return" || token == "if" || token == "else" || token == "for" ||
        token == "while" || token == "do" || token == "switch" || token == "case" ||
        token == "break" || token == "continue" || token == "discard" || token == "sizeof";
}

inline bool IsLikelyHlslLocalDeclaration(std::string_view source,
                                         const std::vector<HlslToken>& tokens, size_t name_index) {
    if (name_index == 0 || name_index + 1 >= tokens.size()) return false;
    const auto& type_token = tokens[name_index - 1];
    if (type_token.kind != HlslTokenKind::Identifier) return false;
    const auto type_name = HlslTokenText(source, type_token);
    if (IsHlslDeclarationKeyword(type_name)) return false;

    const auto& next = tokens[name_index + 1];
    return HlslPunctuationIs(source, next, '=') || HlslPunctuationIs(source, next, ';') ||
        HlslPunctuationIs(source, next, ',') || HlslPunctuationIs(source, next, '[');
}

inline bool RenameHlslForLoopVariablesShadowedByTheLoopBody(std::string& source,
                                                             std::string_view shader_name,
                                                             ShaderType stage) {
    HlslTokens parsed;
    if (! TokenizeHlslForRewrite(source, shader_name, stage, parsed)) return false;

    struct Replacement {
        size_t      begin;
        size_t      end;
        std::string value;
    };
    std::vector<Replacement> replacements;
    Set<std::string>         identifiers;
    for (const auto& token : parsed.tokens) {
        if (token.kind == HlslTokenKind::Identifier) {
            identifiers.insert(std::string(HlslTokenText(source, token)));
        }
    }

    size_t replacement_serial { 0 };
    for (size_t i = 0; i + 4 < parsed.tokens.size(); i++) {
        if (parsed.tokens[i].kind != HlslTokenKind::Identifier ||
            HlslTokenText(source, parsed.tokens[i]) != "for" ||
            ! HlslPunctuationIs(source, parsed.tokens[i + 1], '(')) {
            continue;
        }

        const size_t header_end = parsed.matching_delimiter[i + 1];
        if (header_end == std::numeric_limits<size_t>::max()) {
            LogHlslAdapterError(shader_name,
                                stage,
                                "could not resolve for-loop header",
                                source,
                                parsed.tokens[i].begin);
            return false;
        }

        size_t declaration_start = i + 2;
        while (declaration_start < header_end &&
               parsed.tokens[declaration_start].kind == HlslTokenKind::Identifier) {
            const auto text = HlslTokenText(source, parsed.tokens[declaration_start]);
            if (text != "const" && text != "static" && text != "precise" &&
                text != "volatile") {
                break;
            }
            declaration_start++;
        }
        if (declaration_start + 1 >= header_end ||
            parsed.tokens[declaration_start].kind != HlslTokenKind::Identifier ||
            HlslTokenText(source, parsed.tokens[declaration_start]) != "int" ||
            parsed.tokens[declaration_start + 1].kind != HlslTokenKind::Identifier) {
            i = header_end;
            continue;
        }

        const auto loop_variable = HlslTokenText(source, parsed.tokens[declaration_start + 1]);
        if (header_end + 1 >= parsed.tokens.size() ||
            ! HlslPunctuationIs(source, parsed.tokens[header_end + 1], '{')) {
            i = header_end;
            continue;
        }
        const size_t body_start = header_end + 1;
        const size_t body_end   = parsed.matching_delimiter[body_start];
        if (body_end == std::numeric_limits<size_t>::max()) {
            LogHlslAdapterError(shader_name,
                                stage,
                                "could not resolve for-loop body",
                                source,
                                parsed.tokens[body_start].begin);
            return false;
        }

        bool shadowed { false };
        for (size_t j = body_start + 1; j < body_end; j++) {
            if (HlslPunctuationIs(source, parsed.tokens[j], '{') ||
                HlslPunctuationIs(source, parsed.tokens[j], '(')) {
                const size_t nested_end = parsed.matching_delimiter[j];
                if (nested_end == std::numeric_limits<size_t>::max()) {
                    LogHlslAdapterError(shader_name,
                                        stage,
                                        "could not resolve nested loop-body scope",
                                        source,
                                        parsed.tokens[j].begin);
                    return false;
                }
                j = nested_end;
                continue;
            }
            if (parsed.tokens[j].kind == HlslTokenKind::Identifier &&
                HlslTokenText(source, parsed.tokens[j]) == loop_variable &&
                IsLikelyHlslLocalDeclaration(source, parsed.tokens, j)) {
                shadowed = true;
                break;
            }
        }
        if (! shadowed) {
            i = header_end;
            continue;
        }

        std::string replacement_name;
        do {
            replacement_name = "_ww_loop_" + std::string(loop_variable) + "_" +
                std::to_string(replacement_serial++);
        } while (identifiers.contains(replacement_name));
        identifiers.insert(replacement_name);

        // WE permits a loop index to share a name with a direct local declared by the loop body.
        // DXC rejects that scope. Rename only identifier tokens in the header; body identifiers
        // intentionally continue to resolve to the authored local declaration.
        for (size_t j = declaration_start + 1; j < header_end; j++) {
            if (parsed.tokens[j].kind == HlslTokenKind::Identifier &&
                HlslTokenText(source, parsed.tokens[j]) == loop_variable) {
                replacements.push_back(Replacement {
                    parsed.tokens[j].begin,
                    parsed.tokens[j].end,
                    replacement_name,
                });
            }
        }
        i = header_end;
    }

    std::sort(replacements.begin(), replacements.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.begin > rhs.begin;
    });
    for (const auto& replacement : replacements) {
        source.replace(replacement.begin, replacement.end - replacement.begin, replacement.value);
    }
    return true;
}

inline bool RewriteGSMain(std::string& source, std::string_view shader_name, ShaderType stage) {
    HlslTokens parsed;
    if (! TokenizeHlslForRewrite(source, shader_name, stage, parsed)) return false;

    std::optional<std::pair<size_t, size_t>> candidate;
    for (size_t i = 0; i + 4 < parsed.tokens.size(); i++) {
        if (parsed.tokens[i].kind != HlslTokenKind::Identifier ||
            HlslTokenText(source, parsed.tokens[i]) != "void" ||
            parsed.tokens[i + 1].kind != HlslTokenKind::Identifier ||
            HlslTokenText(source, parsed.tokens[i + 1]) != "main" ||
            ! HlslPunctuationIs(source, parsed.tokens[i + 2], '(')) {
            continue;
        }
        const size_t close = parsed.matching_delimiter[i + 2];
        if (close == i + 3 && close + 1 < parsed.tokens.size() &&
            HlslPunctuationIs(source, parsed.tokens[close + 1], '{')) {
            if (candidate.has_value()) {
                LogHlslAdapterError(shader_name,
                                    stage,
                                    "found multiple geometry void main() definitions",
                                    source,
                                    candidate->first);
                return false;
            }
            candidate = std::pair { parsed.tokens[i].begin, parsed.tokens[close].end };
        }
    }
    if (! candidate.has_value()) {
        LogHlslAdapterError(shader_name,
                            stage,
                            "could not find geometry void main()",
                            source,
                            0);
        return false;
    }

    constexpr std::string_view replacement {
        "void main_gs(point WW_VSOut IN[1], inout TriangleStream<WW_PSIn> OUT)"
    };
    source.replace(candidate->first, candidate->second - candidate->first, replacement);
    return true;
}

// A packed varying can reserve a vector per scalar sample while the vertex
// shader writes one vector per group of samples. Restrict only the stage
// interface, and only when the sole reference is the first statement of a
// bounded loop. Other access patterns keep the full declared extent.
inline size_t PackedVaryingCount(std::string_view source, const HlslTokens& parsed,
                                 std::string_view name) {
    const auto& tokens = parsed.tokens;
    auto text = [&](size_t i) { return HlslTokenText(source, tokens[i]); };
    size_t store = tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (text(i) != name) continue;
        if (store != tokens.size()) return 0;
        store = i;
    }
    if (store < 2 || store + 1 >= tokens.size() || text(store + 1) != "[") return 0;

    // The condition must bound the same index at the store, before any
    // intervening code can change it: for (...; i < count; ...) { out[...] = ...
    const size_t close = text(store - 1) == "{" ? store - 2 : store - 1;
    if (text(close) != ")") return 0;
    const size_t open = parsed.matching_delimiter[close];
    if (open == 0 || text(open - 1) != "for") return 0;
    size_t test = open + 1;
    while (test < close && text(test) != ";") ++test;
    if (test + 4 >= close || text(test + 2) != "<" || text(test + 4) != ";") return 0;

    const size_t end = parsed.matching_delimiter[store + 1];
    if (end + 1 >= tokens.size() || text(end + 1) != "=") return 0;
    auto operand = [&](size_t& pos) -> std::string_view {
        if (pos >= end) return {};
        if (pos + 3 < end && (text(pos) == "int" || text(pos) == "uint") &&
            text(pos + 1) == "(" && text(pos + 3) == ")") {
            pos += 4;
            return text(pos - 2);
        }
        return text(pos++);
    };
    size_t pos = store + 2;
    if (operand(pos) != text(test + 1) || pos >= end || text(pos++) != "/") return 0;
    const auto divisor = operand(pos);
    if (pos != end || divisor.empty()) return 0;

    const auto integer = [](std::string_view token) {
        size_t value {};
        const auto* end = token.data() + token.size();
        const auto [ptr, ec] = std::from_chars(token.data(), end, value);
        return ec == std::errc {} && ptr == end ? value : 0;
    };
    const size_t count = integer(text(test + 3));
    const size_t width = integer(divisor);
    return count && width ? 1 + (count - 1) / width : 0;
}

struct DxcSynthOutput {
    std::string pre;
    std::string post;
};

inline DxcSynthOutput SynthesizeDxcEntry(ShaderType stage, std::span<const IODecl> attrs,
                                         std::span<IODecl> varyings,
                                         const Map<std::string, size_t>& varying_counts) {
    DxcSynthOutput output;
    output.pre += "\n// === auto-generated WE stage globals ===\n";
    const auto emit_global = [&](const IODecl& decl) {
        output.pre.append("static ").append(ToHLSLType(decl.type)).append(" ")
            .append(decl.name).append(decl.array).append(";\n");
    };
    for (const auto& decl : attrs) emit_global(decl);
    for (auto& decl : varyings) {
        // Preserve the original globals and their zero-initialized tails.
        // Only the fields in the inter-stage interface use the shorter extent.
        emit_global(decl);
        if (decl.array.empty()) continue;
        const auto count = varying_counts.find(decl.name);
        if (count != varying_counts.end()) decl.array = "[" + std::to_string(count->second) + "]";
    }

    const auto transfer = [&](const std::string& element) {
        output.post.append(stage == ShaderType::VERTEX ? "    _ww_out." : "    ")
            .append(element).append(stage == ShaderType::VERTEX ? " = " : " = _ww_in.")
            .append(element).append(";\n");
    };
    const auto emit_transfers = [&] {
        for (const auto& decl : varyings) {
            const auto count = varying_counts.find(decl.name);
            if (count == varying_counts.end()) {
                transfer(decl.name);
                continue;
            }
            for (size_t i = 0; i < count->second; ++i)
                transfer(decl.name + "[" + std::to_string(i) + "]");
        }
    };

    output.post += "\n// === auto-generated WE HLSL entry point ===\n";
    if (stage == ShaderType::VERTEX) {
        EmitVSFSStruct(output.post, "WW_VSIn", attrs, false);
        EmitVSFSStruct(output.post, "WW_VSOut", varyings, true);
        output.post += "WW_VSOut main_vs(WW_VSIn _ww_in) {\n";
        for (const auto& attr : attrs) {
            output.post += "    " + attr.name + " = _ww_in." + attr.name + ";\n";
        }
        output.post += "    shader_main();\n";
        output.post += "    WW_VSOut _ww_out;\n";
        output.post += "    _ww_out._ww_sv_position = gl_Position;\n";
        emit_transfers();
        output.post += "    return _ww_out;\n";
        output.post += "}\n";
    } else if (stage == ShaderType::FRAGMENT) {
        EmitVSFSStruct(output.post, "WW_PSIn", varyings, true);
        output.post += "float4 main_ps(WW_PSIn _ww_in) : SV_Target0 {\n";
        output.post += "    gl_FragCoord = _ww_in._ww_sv_position;\n";
        emit_transfers();
        output.post += "    shader_main();\n";
        output.post += "    return glOutColor;\n";
        output.post += "}\n";
    }
    return output;
}

inline const char* HLSLSamplerType(std::string_view sampler_type) {
    if (sampler_type == "sampler3D") return "Texture3D<float4>";
    if (sampler_type == "samplerCube") return "TextureCube<float4>";
    if (sampler_type == "sampler2DComparison" || sampler_type == "sampler2DShadow") {
        return "Texture2D<float>";
    }
    return "Texture2D<float4>";
}

inline const char* HLSLSamplerStateType(std::string_view sampler_type) {
    if (sampler_type == "sampler2DComparison" || sampler_type == "sampler2DShadow") {
        return "SamplerComparisonState";
    }
    return "SamplerState";
}

inline std::string EmitSamplerBlock(const std::vector<SamplerDecl>& samplers,
                                    Map<std::string, size_t>& bindings) {
    std::string      out;
    Set<std::string> seen;
    for (const auto& sampler : samplers) {
        if (! seen.insert(sampler.name).second) continue;
        // Binding zero belongs to the program's uniform buffer. A vertex
        // displacement map and a fragment albedo can both be the first
        // sampler in their respective stages but share one Vulkan set.
        const auto binding = bindings.try_emplace(sampler.name, bindings.size() + 1).first->second;
        out += "[[vk::combinedImageSampler]][[vk::binding(" + std::to_string(binding) +
            ", 0)]] ";
        out += HLSLSamplerType(sampler.sampler_type);
        out += " " + sampler.name + ";\n";
        out += "[[vk::combinedImageSampler]][[vk::binding(" + std::to_string(binding) +
            ", 0)]] ";
        out += HLSLSamplerStateType(sampler.sampler_type);
        out += " " + sampler.name + "_ww_sampler;\n";
    }
    return out;
}

inline std::string StripDxcLineDirectives(std::string_view src) {
    std::string out;
    out.reserve(src.size());

    size_t pos { 0 };
    while (pos < src.size()) {
        const auto line_end = src.find('\n', pos);
        const auto line_len = line_end == std::string_view::npos ? src.size() - pos
                                                                 : line_end - pos;
        const auto line     = src.substr(pos, line_len);
        const auto trimmed  = TrimLeadingHorizontalWhitespace(line);
        if (! trimmed.empty() && trimmed.rfind("#line", 0) == 0) {
            out.append(line.substr(0, line.size() - trimmed.size()));
            out.append("// ");
            out.append(line);
        } else {
            out.append(line);
        }

        if (line_end == std::string_view::npos) break;
        out.push_back('\n');
        pos = line_end + 1;
    }
    return out;
}

inline bool IsPrecisionQualifier(std::string_view token) {
    return token == "highp" || token == "mediump" || token == "lowp";
}

inline bool LooksLikeTopLevelConstGlobal(std::string_view trimmed_line) {
    if (! StartsWithToken(trimmed_line, "const")) return false;

    auto pos = SkipWhitespace(trimmed_line, std::char_traits<char>::length("const"));
    while (pos < trimmed_line.size() && IsIdentifierStart(trimmed_line[pos])) {
        const auto token_end = SkipIdentifier(trimmed_line, pos);
        const auto token     = trimmed_line.substr(pos, token_end - pos);
        if (! IsPrecisionQualifier(token)) break;
        pos = SkipWhitespace(trimmed_line, token_end);
    }

    if (pos >= trimmed_line.size() || ! IsIdentifierStart(trimmed_line[pos])) return false;
    const auto type_end = SkipIdentifier(trimmed_line, pos);
    const auto type     = trimmed_line.substr(pos, type_end - pos);
    if (type == "struct" || type == "class") return false;

    pos = SkipWhitespace(trimmed_line, type_end);
    if (pos >= trimmed_line.size() || ! IsIdentifierStart(trimmed_line[pos])) return false;

    const auto name_end = SkipIdentifier(trimmed_line, pos);
    pos                 = SkipWhitespace(trimmed_line, name_end);
    if (pos < trimmed_line.size() && trimmed_line[pos] == '[') {
        pos = SkipBalanced(trimmed_line, pos, '[', ']');
        if (pos == std::string::npos) return false;
        pos = SkipWhitespace(trimmed_line, pos);
    }

    if (pos >= trimmed_line.size() || trimmed_line[pos] != '=') return false;
    return FindStatementTerminator(trimmed_line, 0) != std::string::npos;
}

inline std::string MakeTopLevelConstGlobalsStaticForDxc(std::string_view src,
                                                        size_t& updates) {
    std::string out;
    out.reserve(src.size() + 32);
    updates = 0;

    int  brace_depth { 0 };
    bool in_block_comment { false };

    size_t pos { 0 };
    while (pos < src.size()) {
        const auto line_end = src.find('\n', pos);
        const auto line_len = line_end == std::string_view::npos ? src.size() - pos
                                                                 : line_end - pos;
        const auto line = src.substr(pos, line_len);

        const bool can_update = brace_depth == 0 && ! in_block_comment;
        const auto trimmed    = TrimLeadingHorizontalWhitespace(line);
        if (can_update && LooksLikeTopLevelConstGlobal(trimmed)) {
            // DXC treats non-static HLSL globals as externally visible shader globals and lowers
            // them into a `$Globals` cbuffer. Wallpaper Engine's GLSL-style top-level `const`
            // declarations are compile-time constants instead, so marking only those top-level
            // declarations `static const` preserves the authored meaning and keeps binding 0
            // reserved for the generated `ww_Uniforms` block.
            out.append(line.substr(0, line.size() - trimmed.size()));
            out.append("static ");
            out.append(trimmed);
            updates++;
        } else {
            out.append(line);
        }

        UpdateBraceDepth(line, brace_depth, in_block_comment);

        if (line_end == std::string_view::npos) break;
        out.push_back('\n');
        pos = line_end + 1;
    }
    return out;
}

inline std::string BuildDxcWePrologue(const Combos& combos, ShaderType stage) {
    std::string out = R"(// auto-generated Wallpaper Engine to HLSL prologue
#pragma pack_matrix(column_major)
#define HLSL 1
#define GLSL 0
// HLSL_SM30 is a legacy Direct3D 9/SM3 shader path in Wallpaper Engine's stock sources.
// Those branches expect single-channel textures to be sampled from alpha, but DXC emits SPIR-V
// for Vulkan where VK_FORMAT_R8_UNORM samples expose coverage in red. Leave HLSL_SM30 undefined
// so R8 particle masks, font atlases, and other single-channel assets use the Vulkan/GL swizzle.
#define highp
#define mediump
#define lowp

#define vec2 float2
#define vec3 float3
#define vec4 float4
#define ivec2 int2
#define ivec3 int3
#define ivec4 int4
#define uvec2 uint2
#define uvec3 uint3
#define uvec4 uint4
#define bvec2 bool2
#define bvec3 bool3
#define bvec4 bool4
typedef float2x2 mat2;
typedef float3x3 mat3;
typedef float4x4 mat4;
typedef float2x2 mat2x2;
typedef float3x3 mat3x3;
typedef float4x4 mat4x4;
// GLSL `matCxR` declares C columns x R rows. HLSL `floatRxC` declares R rows x C columns, so
// rectangular aliases swap the type-name indices while the `_ww_mul` overloads below preserve
// WE's authored vector/matrix math against Hanabi's column-vector transform upload contract.
typedef float3x2 mat2x3;
typedef float4x2 mat2x4;
typedef float2x3 mat3x2;
typedef float4x3 mat3x4;
typedef float2x4 mat4x2;
typedef float3x4 mat4x3;

#define CASTF(x) ((float)(x))
#define CASTI(x) ((int)(x))
#define CASTU(x) ((uint)(x))
#define CAST2(x) ((float2)(x))
#define CAST3(x) ((float3)(x))
#define CAST4(x) ((float4)(x))
#define CAST3X3(x) ((float3x3)(x))

#define MORPH_BUFFER_REGISTER t31
float2 MapNDCToFrameBuffer(float2 ndc) {
    return ndc * float2(0.5, -0.5) + 0.5;
}
#define fract frac
#define dFdx ddx
#define dFdy(x) (-ddy(x))

float2 wpFlipSampleY(float2 uv) { return float2(uv.x, 1.0 - uv.y); }
float3 wpFlipSampleY(float3 uv) { return float3(uv.x, 1.0 - uv.y, uv.z); }
float4 wpFlipSampleY(float4 uv) { return float4(uv.x, 1.0 - uv.y, uv.zw); }

// HLSL fills matrix constructor arguments by rows, while GLSL and Wallpaper Engine's stock
// GLSL-style shaders fill them by columns. That difference is invisible for uniform matrices but
// fatal for locally-built bases such as `mat3(tangent, bitangent, normal)`: the existing `mul`
// bridge assumes those vectors are columns, so a raw HLSL constructor transposes tangent space and
// turns normal-mapped lighting almost black on receiver surfaces. Keep `matN` usable as a type
// through typedefs above, and route only constructor calls through function-like macros.
mat2 _ww_mat2(float s) {
    return float2x2(s, 0.0,
                    0.0, s);
}
mat2 _ww_mat2(float2 c0, float2 c1) {
    return transpose(float2x2(c0, c1));
}
mat2 _ww_mat2(float m00, float m01,
              float m10, float m11) {
    return transpose(float2x2(m00, m01,
                              m10, m11));
}
mat3 _ww_mat3(float s) {
    return float3x3(s, 0.0, 0.0,
                    0.0, s, 0.0,
                    0.0, 0.0, s);
}
mat3 _ww_mat3(float3 c0, float3 c1, float3 c2) {
    return transpose(float3x3(c0, c1, c2));
}
mat3 _ww_mat3(float m00, float m01, float m02,
              float m10, float m11, float m12,
              float m20, float m21, float m22) {
    return transpose(float3x3(m00, m01, m02,
                              m10, m11, m12,
                              m20, m21, m22));
}
mat4 _ww_mat4(float s) {
    return float4x4(s, 0.0, 0.0, 0.0,
                    0.0, s, 0.0, 0.0,
                    0.0, 0.0, s, 0.0,
                    0.0, 0.0, 0.0, s);
}
mat4 _ww_mat4(float4 c0, float4 c1, float4 c2, float4 c3) {
    return transpose(float4x4(c0, c1, c2, c3));
}
mat4 _ww_mat4(float m00, float m01, float m02, float m03,
              float m10, float m11, float m12, float m13,
              float m20, float m21, float m22, float m23,
              float m30, float m31, float m32, float m33) {
    return transpose(float4x4(m00, m01, m02, m03,
                              m10, m11, m12, m13,
                              m20, m21, m22, m23,
                              m30, m31, m32, m33));
}
#define mat2(...) _ww_mat2(__VA_ARGS__)
#define mat2x2(...) _ww_mat2(__VA_ARGS__)
#define mat3(...) _ww_mat3(__VA_ARGS__)
#define mat3x3(...) _ww_mat3(__VA_ARGS__)
#define mat4(...) _ww_mat4(__VA_ARGS__)
#define mat4x4(...) _ww_mat4(__VA_ARGS__)

#ifndef WW_USER_MOD
float  mod(float  a, float  b) { return a - b * floor(a / b); }
float2 mod(float2 a, float2 b) { return a - b * floor(a / b); }
float3 mod(float3 a, float3 b) { return a - b * floor(a / b); }
float4 mod(float4 a, float4 b) { return a - b * floor(a / b); }
float2 mod(float2 a, float  b) { return a - b * floor(a / b); }
float3 mod(float3 a, float  b) { return a - b * floor(a / b); }
float4 mod(float4 a, float  b) { return a - b * floor(a / b); }
#endif

// WE shaders commonly write HLSL-style `mul(vec, matrix)`, but the scene runtime owns transforms as
// GLSL-style column-vector matrices (`M * v`) and uploads Eigen's column-major memory directly.
// Native DXC would keep row-vector source semantics and lower `mul(vec, matrix)` to a transposed
// projection relative to that upload contract. These overloads are the renderer-side language
// bridge: they swap only well-typed multiply operations, avoiding the old regex/expression transform
// chain while keeping local projective matrices, particle rotations, MVP transforms, and bone
// matrices in one consistent WE semantic model.
float2   _ww_mul(float2   v, float2x2 M) { return mul(M, v); }
float3   _ww_mul(float3   v, float3x3 M) { return mul(M, v); }
)";
    // Apply each component in source order before interpolation. A vector
    // multiply lowered as independent dot products can choose a different
    // accumulation order for each corner of a rotated, translated layer.
    out += stage == ShaderType::VERTEX ? R"(
float4 _ww_mul(float4 v, float4x4 M) {
    float4x4 columns = transpose(M);
    precise float4 xy = mad(columns[1], v.y, columns[0] * v.x);
    precise float4 xyz = mad(columns[2], v.z, xy);
    precise float4 result = mad(columns[3], v.w, xyz);
    return result;
}
)" : R"(
float4   _ww_mul(float4   v, float4x4 M) { return mul(M, v); }
)";
    out += R"(
float2x2 _ww_mul(float2x2 A, float2x2 B) { return mul(B, A); }
float3x3 _ww_mul(float3x3 A, float3x3 B) { return mul(B, A); }
float4x4 _ww_mul(float4x4 A, float4x4 B) { return mul(B, A); }
float2   _ww_mul(float2x2 M, float2   v) { return mul(v, M); }
float3   _ww_mul(float3x3 M, float3   v) { return mul(v, M); }
float4   _ww_mul(float4x4 M, float4   v) { return mul(v, M); }
// Rectangular GLSL aliases become HLSL `floatRxC`. Route both authored operand orders through
// native `mul(M, v)`, which matches GLSL's `M * v` result shape and avoids DXC's truncating
// implicit-conversion candidates.
float3   _ww_mul(float2   v, float3x2 M) { return mul(M, v); }
float3   _ww_mul(float3x2 M, float2   v) { return mul(M, v); }
float4   _ww_mul(float2   v, float4x2 M) { return mul(M, v); }
float4   _ww_mul(float4x2 M, float2   v) { return mul(M, v); }
float2   _ww_mul(float3   v, float2x3 M) { return mul(M, v); }
float2   _ww_mul(float2x3 M, float3   v) { return mul(M, v); }
float4   _ww_mul(float3   v, float4x3 M) { return mul(M, v); }
float4   _ww_mul(float4x3 M, float3   v) { return mul(M, v); }
float2   _ww_mul(float4   v, float2x4 M) { return mul(M, v); }
float2   _ww_mul(float2x4 M, float4   v) { return mul(M, v); }
float3   _ww_mul(float4   v, float3x4 M) { return mul(M, v); }
float3   _ww_mul(float3x4 M, float4   v) { return mul(M, v); }
float    _ww_mul(float a, float b)   { return a * b; }
float2   _ww_mul(float a, float2 b)  { return a * b; }
float3   _ww_mul(float a, float3 b)  { return a * b; }
float4   _ww_mul(float a, float4 b)  { return a * b; }
float2   _ww_mul(float2 a, float b)  { return a * b; }
float3   _ww_mul(float3 a, float b)  { return a * b; }
float4   _ww_mul(float4 a, float b)  { return a * b; }
float    _ww_mul(float2 a, float2 b) { return dot(a, b); }
float    _ww_mul(float3 a, float3 b) { return dot(a, b); }
float    _ww_mul(float4 a, float4 b) { return dot(a, b); }
#define mul _ww_mul

// Texture aliases such as `g_NormalMapSampler` are emitted as preprocessor defines that point at
// the concrete `g_TextureN` binding. Macro arguments used with `##` are not expanded before token
// pasting, so build the sampler-state identifier through a second macro layer: first expand the WE
// alias to `g_TextureN`, then append Hanabi's `_ww_sampler` suffix.
#define _ww_sampler_name_expanded(t) t##_ww_sampler
#define _ww_sampler_name(t) _ww_sampler_name_expanded(t)
// A combined image sampler becomes two HLSL function parameters. Keep the same suffix
// on both sides of the call so aliased material slots and local sampler names work alike.
#define DECLARE_SAMPLER2D_PARAMETER(t) Texture2D<float4> t, SamplerState _ww_sampler_name(t)
#define MAKE_SAMPLER2D_ARGUMENT(t) t, _ww_sampler_name(t)
#define HINT_LOOP [loop]
// Preserve intermediate rounding when a displaced tap returns to its
// original position, including the center tap of a radial kernel.
float2 _ww_sample_uv(precise float2 uv) { return uv; }
#define texSample3D(t, uvw)        ((t).Sample(_ww_sampler_name(t), (uvw)))
#define texSample2D(t, uv)         ((t).Sample(_ww_sampler_name(t), _ww_sample_uv(uv)))
#define texSample2DLod(t, uv, lod) ((t).SampleLevel(_ww_sampler_name(t), _ww_sample_uv(uv), (lod)))
#define texSample2DCompare(t, uv, ref) ((t).SampleCmpLevelZero(_ww_sampler_name(t), (uv), (ref)))
// Official texLoad2D is Texture2D.Load(int3). Official 1x texSample2DBackBuffer
// is texSample2D(s, (u)); wrapping s as (s) makes `_ww_sampler_name` paste
// `)_ww_sampler` and volumetricsfront fails to preprocess. The Texture2DMS.Load
// form is only used with BACKBUFFER_MS.
float4 ww_texLoad2D(Texture2D<float4> s, float2 u, float2 r) {
    const int2 coord = int2(u * r);
    return s.Load(int3(coord.x, coord.y, 0));
}
#define texLoad2D(s, u, r) (ww_texLoad2D((s), (u), (r)))
#define texSample2DBackBuffer(s, u, r) texSample2D(s, (u))
#define texture(t, uv)             texSample2D(t, uv)
#define textureLod(t, uv, lod)     texSample2DLod(t, uv, lod)

)";

    if (stage == ShaderType::VERTEX) {
        out += "static float4 gl_Position;\n";
    } else if (stage == ShaderType::FRAGMENT) {
        out += "static float4 gl_FragCoord;\n";
        out += "static float4 glOutColor;\n";
        out += "#define gl_FragColor glOutColor\n";
    } else if (stage == ShaderType::GEOMETRY) {
        // Stock WE geometry sources address the position builtin through struct members. Alias
        // those authored names to the member shared by the generated VS/GS/FS interface.
        out += "#define gl_Position _ww_sv_position\n";
        out += "#define VS_OUTPUT WW_VSOut\n";
        out += "#define PS_INPUT WW_PSIn\n";
    }
    if (stage == ShaderType::VERTEX || stage == ShaderType::FRAGMENT) {
        out += "#define main shader_main\n";
    }

    for (const auto& combo : combos) {
        std::string name(combo.first);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) {
            return static_cast<char>(std::toupper(ch));
        });
        if (combo.second.empty()) {
            LOG_ERROR("combo '%s' can't be empty", name.c_str());
            continue;
        }
        out += "#define " + name + " " + combo.second + "\n";
    }
    // This marker intentionally survives DXC's preprocessor. After combo/#if expansion has made
    // the live WE declarations visible, the structured adapter replaces the marker with generated
    // HLSL declarations (stage globals, cbuffer, and Texture/SamplerState pairs) that must appear
    // before the renamed user shader_main().
    out += std::string(SHADER_PLACEHOLD) + "\n";
    out += "\n";
    return out;
}

// Evaluate each argument once and preserve the subtraction before scaling.
// An intrinsic blend can instead round two weighted endpoints independently.
// Match HLSL arithmetic on mixed vector widths, including RGBA and RGB
// samples in the same expression. Scalars broadcast to every active lane.
constexpr std::string_view kMixFunctions = R"(
#define _WW_VEC(N) vector<float, N>
#define _WW_MIN(A, B) ((A) < (B) ? (A) : (B))
float _ww_mix(float a, float b, float t) { return a + (b - a) * t; }
template<int N> _WW_VEC(N) _ww_mix(_WW_VEC(N) a, float b, float t) { return a + (b - a) * t; }
template<int N> _WW_VEC(N) _ww_mix(float a, _WW_VEC(N) b, float t) { return a + (b - a) * t; }
template<int N> _WW_VEC(N) _ww_mix(float a, float b, _WW_VEC(N) t) { return a + (b - a) * t; }
template<int N, int M>
_WW_VEC(_WW_MIN(N, M)) _ww_mix(_WW_VEC(N) a, _WW_VEC(M) b, float t) { return a + (b - a) * t; }
template<int N, int M>
_WW_VEC(_WW_MIN(N, M)) _ww_mix(_WW_VEC(N) a, float b, _WW_VEC(M) t) { return a + (b - a) * t; }
template<int N, int M>
_WW_VEC(_WW_MIN(N, M)) _ww_mix(float a, _WW_VEC(N) b, _WW_VEC(M) t) { return a + (b - a) * t; }
template<int N, int M, int K>
_WW_VEC(_WW_MIN(_WW_MIN(N, M), K)) _ww_mix(_WW_VEC(N) a, _WW_VEC(M) b, _WW_VEC(K) t) {
    return a + (b - a) * t;
}
#undef _WW_MIN
#undef _WW_VEC
#define mix(a,b,t) _ww_mix((a),(b),(t))
)";

// The polar projection affects texture coordinates, including which side of
// a texel boundary a sample lands on. Evaluate the odd arctangent polynomial
// on [0,1], then unfold the octants. Keep the individual rounding steps in
// the polynomial and its inputs even when the driver can contract mul/add.
constexpr std::string_view kPolarFunctions = R"(
float _ww_atan(precise float y, precise float x) {
    float2 sides = abs(float2(x, y));
    float longest = max(sides.x, sides.y);
    float ratio = longest > 0.0 ? min(sides.x, sides.y) * rcp(longest) : 0.0;
    float square = ratio * ratio;
    precise float q = 0.020835 * square - 0.085133;
    q = q * square + 0.180141;
    q = q * square - 0.330299;
    q = q * square + 0.999866;
    precise float complement = 1.570796 - 2.0 * (ratio * q);
    precise float polar = ratio * q + (sides.y > sides.x ? complement : 0.0);
    if (x < 0.0) polar -= 3.141592653589793;
    return (x < 0.0) != (y < 0.0) ? -polar : polar;
}
float2 _ww_atan(float2 y, float2 x) {
    return float2(_ww_atan(y.x, x.x), _ww_atan(y.y, x.y));
}
float3 _ww_atan(float3 y, float3 x) {
    return float3(_ww_atan(y.xy, x.xy), _ww_atan(y.z, x.z));
}
float4 _ww_atan(float4 y, float4 x) {
    return float4(_ww_atan(y.xy, x.xy), _ww_atan(y.zw, x.zw));
}
float2 _ww_atan(float2 y, float x) { return _ww_atan(y, x.xx); }
float3 _ww_atan(float3 y, float x) { return _ww_atan(y, x.xxx); }
float4 _ww_atan(float4 y, float x) { return _ww_atan(y, x.xxxx); }
float2 _ww_atan(float y, float2 x) { return _ww_atan(y.xx, x); }
float3 _ww_atan(float y, float3 x) { return _ww_atan(y.xxx, x); }
float4 _ww_atan(float y, float4 x) { return _ww_atan(y.xxxx, x); }
float  _ww_atan(float x)  { return atan(x); }
float2 _ww_atan(float2 x) { return atan(x); }
float3 _ww_atan(float3 x) { return atan(x); }
float4 _ww_atan(float4 x) { return atan(x); }
#define atan _ww_atan
#define atan2 _ww_atan
)";

// Keep the two-component dot product's accumulation order stable. A tiny
// error in the radius is amplified at the rim of a projected hemisphere.
constexpr std::string_view kLengthFunctions = R"(
float _ww_length(float x)  { return abs(x); }
float _ww_length(float2 v) { return sqrt(dot(v.yx, v.yx)); }
float _ww_length(float3 v) { return length(v); }
float _ww_length(float4 v) { return length(v); }
#define length(v) _ww_length(v)
)";

inline bool UserDefinesMod(std::string_view src) {
    static constexpr std::string_view needles[] = {
        "\nfloat mod(", "\nfloat2 mod(", "\nfloat3 mod(", "\nfloat4 mod(",
        "\nvec2 mod(",  "\nvec3 mod(",   "\nvec4 mod(",
    };
    for (auto needle : needles) {
        if (src.find(needle) != std::string_view::npos) return true;
        if (src.size() >= needle.size() - 1 && src.substr(0, needle.size() - 1) == needle.substr(1)) {
            return true;
        }
    }
    return false;
}

inline std::string CommentOutRequireDirectives(const std::string& src);
inline std::string SanitizeBrokenPreprocessorDirectives(const std::string& src,
                                                        ShaderType         type);
inline const char* DxcDebugNameForStage(ShaderType stage);
inline const char* DxcStageLogName(ShaderType stage);

constexpr std::string_view kMissingHeaderMessage = "Missing shader header ";

inline bool PreprocessDxcWeSource(fs::VFS& vfs, const std::string& src, ShaderType stage,
                                  const Combos& combos,
                                  WPPreprocessorInfo& process_info,
                                  std::string_view debug_name, std::string& preprocessed) {
    std::string source = SanitizeBrokenPreprocessorDirectives(src, stage);
    source             = CommentOutRequireDirectives(source);

    std::string with_prologue;
    if (UserDefinesMod(source)) with_prologue += "#define WW_USER_MOD 1\n";
    with_prologue += BuildDxcWePrologue(combos, stage);
    if (source.find("mix") != std::string::npos) with_prologue += kMixFunctions;
    if (source.find("atan") != std::string::npos) with_prologue += kPolarFunctions;
    if (source.find("length") != std::string::npos) with_prologue += kLengthFunctions;
    with_prologue += "#line 1 \"wallpaper-we-source\"\n";
    with_prologue += source;

    vulkan::ShaderCompOpt opt;
    opt.target_env = vulkan::ShaderTargetEnv::VULKAN_1_1;

    std::string failure;
    if (! vulkan::PreprocessShaderSourceWithDxc(
            with_prologue,
            opt,
            preprocessed,
            debug_name.empty() ? DxcDebugNameForStage(stage) : debug_name,
            &failure)) {
        // Only the preprocessor knows which include branches were active. Its
        // diagnostic retains the original header path even for nested includes.
        if (const auto marker = failure.find(kMissingHeaderMessage); marker != std::string::npos) {
            const auto start = marker + kMissingHeaderMessage.size();
            const auto end = failure.find_first_of("\r\n", start);
            vfs.Require("/assets/shaders/" + failure.substr(start, end - start));
        }
        LOG_ERROR("DXC preprocessing failed shader='%.*s' stage=%s",
                  static_cast<int>(debug_name.size()),
                  debug_name.data(),
                  DxcStageLogName(stage));
        return false;
    }
    if (! RenameHlslForLoopVariablesShadowedByTheLoopBody(preprocessed, debug_name, stage)) {
        return false;
    }

    RecordDxcPreprocessorInfo(preprocessed, stage, process_info);
    return true;
}

inline std::string CommentOutRequireDirectives(const std::string& src) {
    std::string out;
    out.reserve(src.size());

    size_t pos { 0 };
    while (pos < src.size()) {
        const auto line_end =
            src.find('\n', pos);
        const auto line_len =
            line_end == std::string::npos ? src.size() - pos : line_end - pos;
        const auto line = std::string_view(src).substr(pos, line_len);

        const auto first_non_ws = line.find_first_not_of(" \t\r");
        if (first_non_ws != std::string_view::npos &&
            line.substr(first_non_ws).compare(0, 8, "#require") == 0) {
            out.append(line.substr(0, first_non_ws));
            out.append("//");
            out.append(line.substr(first_non_ws));
        } else {
            out.append(line);
        }

        if (line_end == std::string::npos) break;
        out.push_back('\n');
        pos = line_end + 1;
    }
    return out;
}

inline std::string RepairMissingStringQuotes(std::string_view source) {
    std::string repaired(source);
    bool        changed { false };
    bool        in_string { false };
    bool        escaped { false };
    char        string_context { '\0' };

    for (size_t i = 0; i < repaired.size(); i++) {
        const char ch = repaired[i];

        if (! in_string) {
            if (ch == '"') {
                in_string      = true;
                escaped        = false;
                string_context = PrevNonWhitespace(repaired, i);
            }
            continue;
        }

        if (escaped) {
            escaped = false;
            continue;
        }
        if (ch == '\\') {
            escaped = true;
            continue;
        }
        if (ch == '"') {
            in_string = false;
            continue;
        }

        // Wallpaper Engine workshop shaders occasionally omit the closing quote
        // in inline metadata comments. Only attempt a conservative repair after
        // strict parsing fails, and only for string values that appear to run
        // into the next object key or the end of the object.
        if (string_context != ':') continue;

        if (ch == ',' && LooksLikeObjectKeyAfterComma(repaired, i + 1)) {
            repaired.insert(i, 1, '"');
            changed   = true;
            in_string = false;
            i++;
            continue;
        }

        if ((ch == '}' || ch == ']') && LooksLikeContainerClose(repaired, i)) {
            repaired.insert(i, 1, '"');
            changed   = true;
            in_string = false;
            i++;
        }
    }

    if (! changed) return {};
    return repaired;
}

inline bool TryParseShaderMetadataJson(std::string_view line, const char* kind,
                                       nlohmann::json& result) {
    const size_t json_start = line.find_first_of('{');
    if (json_start == std::string::npos) return false;

    const auto json_source = line.substr(json_start);
    result                 = nlohmann::json::parse(json_source, nullptr, false);
    if (! result.is_discarded()) return true;

    const auto repaired = RepairMissingStringQuotes(json_source);
    if (! repaired.empty()) {
        result = nlohmann::json::parse(repaired, nullptr, false);
        if (! result.is_discarded()) {
            LOG_INFO("ParseWPShader: applied quote-repair to malformed %s metadata: %s",
                     kind,
                     TruncateMetadataSnippet(json_source).c_str());
            return true;
        }
    }

    LOG_INFO("ParseWPShader: skipped malformed %s metadata after quote-repair failed: %s",
             kind,
             TruncateMetadataSnippet(json_source).c_str());
    return false;
}

inline bool TextureSlotCanEnableCombo(i32 index, idx texcount,
                                      const std::vector<WPShaderTexInfo>& texinfos) {
    if (index < 0) return false;

    const auto texture_index = static_cast<usize>(index);
    // Texture-driven combos guard shader branches that sample g_TextureN. Only an authored material
    // texture should enable those branches: shader metadata defaults are editor fallbacks, not proof
    // that the project opted into an optional mask/input. Treating a default such as `util/white` as
    // bound enables Pulse's MASK branch for 2120087071 even though the material has no mask slot,
    // which changes the alpha-pulse path that makes the wallpaper rotate between images.
    return index < texcount && texture_index < texinfos.size() && texinfos[texture_index].enabled;
}

ShaderValue ReadMaterialMetadataDefault(const nlohmann::json& metadata, size_t components) {
    // Shader defaults first become descriptor text, unlike the raw authored constant JSON.
    // A numeric default therefore supplies one string component: vec3 default 0.7 means
    // (0.7, 0, 0), not the broadcast (0.7, 0.7, 0.7) used by an authored numeric constant.
    // An omitted default leaves empty text, hence a zero value with the declared width.
    // Retain that width even when the project supplies no constant: live material proxies
    // must read/write a vector rather than infer a scalar from the default's token count.
    std::array<float, 4> values {};
    const auto value = metadata.find("default");
    if (value != metadata.end()) {
        if (value->is_string()) {
            ReadJsonFloatVectorValue(*value, std::span(values).first(components));
        } else if (value->is_number()) {
            values[0] = value->get<float>();
        }
    }
    return ShaderValue(std::span(values).first(components));
}

inline void ParseWPShader(const std::string& src, WPShaderInfo* pWPShaderInfo,
                          const std::vector<WPShaderTexInfo>& texinfos) {
    auto& combos       = pWPShaderInfo->combos;
    auto& wpAliasDict  = pWPShaderInfo->alias;
    auto& shadervalues = pWPShaderInfo->svs;
    auto& defTexs      = pWPShaderInfo->defTexs;
    idx   texcount     = std::ssize(texinfos);

    // pos start of line
    std::string::size_type pos = 0, lineEnd = std::string::npos;
    while ((lineEnd = src.find_first_of(('\n'), pos)), true) {
        const auto clineEnd = lineEnd;
        const auto line     = src.substr(pos, lineEnd - pos);

        /*
        if(line.find("attribute ") != std::string::npos || line.find("in ") != std::string::npos) {
            update_pos = true;
        }
        */
        if (line.find("// [COMBO]") != std::string::npos) {
            nlohmann::json combo_json;
            if (TryParseShaderMetadataJson(line, "combo", combo_json)) {
                if (combo_json.contains("combo")) {
                    std::string name;
                    int32_t     value = 0;
                    GET_JSON_NAME_VALUE(combo_json, "combo", name);
                    GET_JSON_NAME_VALUE(combo_json, "default", value);
                    combos[name] = std::to_string(value);
                }
            }
        } else if (line.find("uniform ") != std::string::npos) {
            if (line.find("// {") != std::string::npos) {
                nlohmann::json sv_json;
                if (TryParseShaderMetadataJson(line, "uniform", sv_json)) {
                    std::vector<std::string> defines =
                        utils::SpliteString(line.substr(0, line.find_first_of(';')), ' ');

                    std::string material;
                    GET_JSON_NAME_VALUE_NOWARN(sv_json, "material", material);
                    if (! material.empty()) wpAliasDict[material] = defines.back();
                    const auto declaration = TryParseDeclLine(line, 0, { "uniform" });
                    if (declaration.has_value() && ! IsSamplerType(declaration->type)) {
                        pWPShaderInfo->materialTypes[declaration->name] = declaration->type;
                        auto& conversion = pWPShaderInfo->materialConversions[declaration->name];
                        conversion.clear();
                        const auto authored_conversion = sv_json.find("conversion");
                        if (authored_conversion != sv_json.end() && authored_conversion->is_string()) {
                            // Material metadata uses terminated strings. Preserve exact spelling
                            // so only the declared unit conversion affects a selected descriptor.
                            conversion = authored_conversion->get_ref<const std::string&>().c_str();
                        }
                    }

                    ShaderValue sv;
                    std::string name  = defines.back();
                    bool        istex = name.compare(0, 9, "g_Texture") == 0;
                    if (istex) {
                        wpscene::WPUniformTex wput;
                        wput.FromJson(sv_json);
                        i32 index { 0 };
                        STRTONUM(name.substr(9), index);
                        if (! wput.default_.empty()) defTexs.push_back({ index, wput.default_ });
                        if (! wput.combo.empty()) {
                            const bool combo_enabled =
                                TextureSlotCanEnableCombo(index, texcount, texinfos);
                            combos[wput.combo] = combo_enabled ? "1" : "0";
                            if (! combo_enabled) {
                                LOG_INFO("ParseWPShader: texture combo '%s' disabled for "
                                         "g_Texture%d because the slot has no bound texture",
                                         wput.combo.c_str(),
                                         index);
                            }
                        }
                        if (index >= 0 && index < texcount && texinfos[(usize)index].enabled) {
                            auto& compos = texinfos[(usize)index].composEnabled;

                            usize num = std::min(std::size(compos), std::size(wput.components));
                            for (usize i = 0; i < num; i++) {
                                if (compos[i]) combos[wput.components[i].combo] = "1";
                            }
                        }

                    } else {
                        if (! material.empty() && declaration.has_value() &&
                            ! IsSamplerType(declaration->type)) {
                            const auto components =
                                pWPShaderInfo->MaterialValueComponents(declaration->name);
                            shadervalues[name] = ReadMaterialMetadataDefault(sv_json, components);
                            if (wallpaper::diagnostics::Options().trace_material_types) {
                                LOG_INFO("SceneMaterialDefaultType: material-value='%s' uniform='%s' "
                                         "components=%zu metadata=%s",
                                         material.c_str(), name.c_str(), components,
                                         sv_json.dump().c_str());
                            }
                        } else if (sv_json.contains("default")) {
                            auto        value = sv_json.at("default");
                            ShaderValue sv;
                            name = defines.back();
                            if (value.is_string()) {
                                std::vector<float> v;
                                GET_JSON_VALUE(value, v);
                                sv = std::span<const float>(v);
                            } else if (value.is_number()) {
                                sv.setSize(1);
                                GET_JSON_VALUE(value, sv[0]);
                            }
                            shadervalues[name] = sv;
                        }
                        if (sv_json.contains("combo")) {
                            std::string name;
                            GET_JSON_NAME_VALUE(sv_json, "combo", name);
                            combos[name] = "1";
                        }
                    }
                }
            }
        }

        // end
        if (line.find("void main()") != std::string::npos || clineEnd == std::string::npos) {
            break;
        }
        pos = lineEnd + 1;
    }
}

inline usize FindIncludeInsertPos(const std::string& src, usize startPos) {
    /* rule:
    after attribute/varying/uniform/struct
    befor any func
    not in {}
    not in #if #endif
    */
    const auto mainPos = src.find("void main(", startPos);
    if (mainPos == std::string::npos) return 0;
    if (src.find("void main(", mainPos + 1) != std::string::npos) return 0;

    usize candidate_pos { 0 };
    usize pos { startPos };
    int   brace_depth { 0 };
    int   if_depth { 0 };
    bool  in_block_comment { false };
    bool  pending_struct_close { false };

    while (pos < mainPos) {
        const auto raw_line_end = src.find('\n', pos);
        const auto line_end =
            raw_line_end == std::string::npos || raw_line_end > mainPos ? mainPos : raw_line_end;
        const auto next_pos = raw_line_end == std::string::npos || raw_line_end > mainPos
                                ? line_end
                                : raw_line_end + 1;
        const auto line = std::string_view(src).substr(pos, line_end - pos);
        const auto trimmed = TrimLeadingHorizontalWhitespace(line);
        const auto brace_depth_before = brace_depth;

        const bool starts_if    = trimmed.rfind("#if", 0) == 0;
        const bool starts_endif = trimmed.rfind("#endif", 0) == 0;
        const bool top_level    = brace_depth_before == 0 && if_depth == 0;
        const bool starts_decl =
            top_level &&
            (StartsWithToken(trimmed, "attribute") || StartsWithToken(trimmed, "varying") ||
             StartsWithToken(trimmed, "uniform"));
        const bool starts_struct = top_level && StartsWithToken(trimmed, "struct");

        UpdateBraceDepth(line, brace_depth, in_block_comment);

        if (starts_decl) {
            candidate_pos = next_pos;
        }

        if (starts_struct) {
            if (line.find('{') != std::string_view::npos && brace_depth > brace_depth_before) {
                pending_struct_close = true;
            } else {
                candidate_pos = next_pos;
            }
        } else if (pending_struct_close && brace_depth_before > 0 && brace_depth == 0) {
            candidate_pos         = next_pos;
            pending_struct_close = false;
        }

        if (starts_if) {
            if_depth++;
        } else if (starts_endif && if_depth > 0) {
            if_depth--;
        }

        pos = next_pos;
    }

    return candidate_pos;
}

inline bool TextureSlotNeedsScreenSpaceYFlip(uint slot,
                                             std::span<const WPShaderTexInfo> texinfos) {
    return slot < texinfos.size() && texinfos[slot].enabled &&
        texinfos[slot].screenSpaceSampleYFlip;
}

inline bool TryParseTextureUniformSlot(std::string_view source, size_t name_pos, uint& slot) {
    if (source.substr(name_pos, 9) != "g_Texture") return false;

    const auto slot_begin = name_pos + 9;
    auto       slot_end   = slot_begin;
    while (slot_end < source.size() &&
           std::isdigit(static_cast<unsigned char>(source[slot_end]))) {
        slot_end++;
    }
    if (slot_end == slot_begin) return false;

    auto [ptr, ec] =
        std::from_chars(source.data() + slot_begin, source.data() + slot_end, slot);
    return ec == std::errc() && ptr == source.data() + slot_end;
}

inline size_t FindTopLevelComma(std::string_view source, size_t begin, size_t end) {
    int  paren_depth { 0 };
    int  bracket_depth { 0 };
    bool in_block_comment { false };
    bool in_string { false };
    bool escaped { false };
    char quote { '\0' };

    for (size_t pos = begin; pos < end; pos++) {
        const char ch   = source[pos];
        const char next = pos + 1 < end ? source[pos + 1] : '\0';

        if (in_block_comment) {
            if (ch == '*' && next == '/') {
                in_block_comment = false;
                pos++;
            }
            continue;
        }
        if (in_string) {
            if (escaped) {
                escaped = false;
                continue;
            }
            if (ch == '\\') {
                escaped = true;
                continue;
            }
            if (ch == quote) in_string = false;
            continue;
        }
        if (ch == '/' && next == '/') {
            const auto line_end = source.find('\n', pos);
            if (line_end == std::string_view::npos || line_end >= end) break;
            pos = line_end;
            continue;
        }
        if (ch == '/' && next == '*') {
            in_block_comment = true;
            pos++;
            continue;
        }
        if (ch == '"' || ch == '\'') {
            in_string = true;
            quote     = ch;
            continue;
        }
        if (ch == '(') paren_depth++;
        else if (ch == ')' && paren_depth > 0) paren_depth--;
        else if (ch == '[') bracket_depth++;
        else if (ch == ']' && bracket_depth > 0) bracket_depth--;
        else if (ch == ',' && paren_depth == 0 && bracket_depth == 0) return pos;
    }
    return std::string_view::npos;
}

inline std::string ApplyScreenSpaceTextureSampleYFlipForFunction(
    const std::string& source,
    std::string_view   function_name,
    bool               has_lod_argument,
    std::span<const WPShaderTexInfo> texinfos) {
    std::string result;
    result.reserve(source.size());

    size_t cursor { 0 };
    size_t search_pos { 0 };
    while (true) {
        const auto function_pos = source.find(function_name, search_pos);
        if (function_pos == std::string::npos) break;

        const bool left_boundary =
            function_pos == 0 || !IsIdentifierContinue(source[function_pos - 1]);
        const auto after_name = function_pos + function_name.size();
        const bool right_boundary =
            after_name >= source.size() || !IsIdentifierContinue(source[after_name]);
        if (!left_boundary || !right_boundary) {
            search_pos = after_name;
            continue;
        }

        const auto open_pos = SkipWhitespace(source, after_name);
        if (open_pos >= source.size() || source[open_pos] != '(') {
            search_pos = after_name;
            continue;
        }
        const auto close_after_pos = SkipBalanced(source, open_pos, '(', ')');
        if (close_after_pos == std::string::npos || close_after_pos > source.size() ||
            close_after_pos <= open_pos + 1) {
            search_pos = after_name;
            continue;
        }
        const auto close_pos = close_after_pos - 1;

        const auto first_arg_begin = SkipWhitespace(source, open_pos + 1);
        uint       slot { 0 };
        if (!TryParseTextureUniformSlot(source, first_arg_begin, slot) ||
            !TextureSlotNeedsScreenSpaceYFlip(slot, texinfos)) {
            search_pos = close_after_pos;
            continue;
        }

        const auto first_arg_end = SkipIdentifier(source, first_arg_begin);
        auto       comma_pos     = SkipWhitespace(source, first_arg_end);
        if (comma_pos >= close_pos || source[comma_pos] != ',') {
            search_pos = close_after_pos;
            continue;
        }

        const auto second_arg_begin = comma_pos + 1;
        const auto second_arg_end =
            has_lod_argument ? FindTopLevelComma(source, second_arg_begin, close_pos) : close_pos;
        if (second_arg_end == std::string_view::npos || second_arg_end <= second_arg_begin) {
            search_pos = close_after_pos;
            continue;
        }

        auto value_begin = SkipWhitespace(source, second_arg_begin);
        auto value_end   = second_arg_end;
        while (value_end > value_begin &&
               std::isspace(static_cast<unsigned char>(source[value_end - 1]))) {
            value_end--;
        }
        if (value_begin >= value_end) {
            search_pos = close_after_pos;
            continue;
        }

        // This is a slot-aware shader preparation transform, not a shader-name workaround. Runtime
        // render-target metadata decides which g_TextureN bindings need screen-space Y correction,
        // while the producer pass and all unrelated 2D texture samples remain unchanged.
        result.append(source, cursor, value_begin - cursor);
        result.append("wpFlipSampleY(");
        result.append(source, value_begin, value_end - value_begin);
        result.push_back(')');
        cursor = value_end;
        search_pos = close_after_pos;
    }

    result.append(source, cursor, std::string::npos);
    return result;
}

inline std::string ApplyScreenSpaceTextureSampleYFlip(
    const std::string& source,
    std::span<const WPShaderTexInfo> texinfos) {
    auto result = ApplyScreenSpaceTextureSampleYFlipForFunction(
        source, "texSample2DLod", true, texinfos);
    result = ApplyScreenSpaceTextureSampleYFlipForFunction(
        result, "texSample2D", false, texinfos);
    return result;
}

inline bool StripTrailingConditionalDirectiveSemicolon(std::string& line,
                                                       size_t       first_non_ws) {
    const auto directive = std::string_view(line).substr(first_non_ws);

    size_t condition_begin { 0 };
    if (StartsWithToken(directive, "#if")) {
        condition_begin = first_non_ws + std::string_view("#if").size();
    } else if (StartsWithToken(directive, "#elif")) {
        condition_begin = first_non_ws + std::string_view("#elif").size();
    } else {
        return false;
    }

    // Some workshop shaders terminate a preprocessor condition like an ordinary statement, for
    // example `#elif AUDIOSAMPLES == 32;`. DXC correctly rejects the semicolon as an invalid token
    // in a preprocessor expression. Rewrite it only when it is the final non-whitespace token
    // before an optional line comment; replacing it with a space preserves source line and column
    // stability for subsequent diagnostics without touching semicolons inside shader code.
    auto condition_end = line.find("//", condition_begin);
    if (condition_end == std::string::npos) condition_end = line.size();
    while (condition_end > condition_begin &&
           std::isspace(static_cast<unsigned char>(line[condition_end - 1]))) {
        condition_end--;
    }
    if (condition_end <= condition_begin || line[condition_end - 1] != ';') return false;

    line[condition_end - 1] = ' ';
    return true;
}

inline std::string SanitizeBrokenPreprocessorDirectives(const std::string& src,
                                                        ShaderType         type) {
    std::string out;
    out.reserve(src.size());

    std::vector<std::string::size_type> if_stack;
    std::string::size_type              pos { 0 };
    usize                               removed_endifs { 0 };

    while (pos < src.size()) {
        auto line_end = src.find('\n', pos);
        auto line_len =
            line_end == std::string::npos ? src.size() - pos : line_end - pos;
        auto line = src.substr(pos, line_len);

        auto first_non_ws = line.find_first_not_of(" \t\r");
        bool handled      = false;
        if (first_non_ws != std::string::npos && line[first_non_ws] == '#') {
            StripTrailingConditionalDirectiveSemicolon(line, first_non_ws);

            auto directive = line.substr(first_non_ws);
            if (StartsWithToken(directive, "#if") ||
                StartsWithToken(directive, "#ifdef") ||
                StartsWithToken(directive, "#ifndef")) {
                if_stack.push_back(pos);
            } else if (StartsWithToken(directive, "#endif")) {
                if (if_stack.empty()) {
                    out.append(line.substr(0, first_non_ws));
                    out.append("// stripped unmatched #endif");
                    handled = true;
                    removed_endifs++;
                } else {
                    if_stack.pop_back();
                }
            }
        }

        if (!handled) out.append(line);
        if (line_end == std::string::npos) break;
        out.push_back('\n');
        pos = line_end + 1;
    }

    if (removed_endifs > 0) {
        LOG_INFO("SanitizeBrokenPreprocessorDirectives stripped %zu unmatched #endif line(s) "
                 "from %s shader",
                 removed_endifs,
                 type == ShaderType::VERTEX ? "vertex" : "fragment");
    }
    return out;
}

inline std::string GenSha1(std::span<const WPShaderUnit> units) {
    std::string shas;
    for (auto& unit : units) {
        shas += utils::genSha1(unit.src);
    }
    return utils::genSha1(shas);
}
inline std::string GetCachePath(std::string_view scene_id, std::string_view filename) {
    return std::string("/cache/") + std::string(scene_id) + "/" SHADER_DIR "/" +
           std::string(filename) + "." SHADER_SUFFIX;
}

inline std::string GetPreShaderCachePath(std::string_view filename) {
    return std::string("/cache/") + SHADER_META_DIR + "/" + std::string(filename) + "." +
           SHADER_META_SUFFIX;
}

inline std::string GetPreparedShaderCachePath(std::string_view scene_id, std::string_view filename) {
    return std::string("/cache/") + std::string(scene_id) + "/" SHADER_SRC_DIR "/" +
           std::string(filename) + "." SHADER_SRC_SUFFIX;
}

// Cache files can be interrupted at any field boundary. In particular a short
// count must not be interpreted as a valid empty map or an empty pipeline.
class ShaderCacheInput {
public:
    ShaderCacheInput(fs::IBinaryStream& file, std::string_view tag, int version)
        : m_file(file) {
        std::array<char, 9> expected {}, actual {};
        std::snprintf(expected.data(), expected.size(), "%.4s%.4d", tag.data(), version);
        const auto size = file.Size();
        if (size < static_cast<isize>(actual.size()) ||
            file.Read(actual.data(), actual.size()) != actual.size() || actual != expected) return;
        m_remaining = static_cast<usize>(size) - actual.size();
    }

    bool Read(void* data, usize size) {
        if (size > m_remaining || (size && m_file.Read(data, size) != size)) return false;
        m_remaining -= size;
        return true;
    }

    bool Word(u32& value) {
        if (!Read(&value, sizeof(value))) return false;
        if constexpr (fs::IBinaryStream::sys_byte_order == fs::IBinaryStream::ByteOrder::BigEndian)
            value = fs::bswap(value);
        return true;
    }

    bool Count(u32& count, usize min_bytes) {
        return Word(count) && count <= m_remaining / min_bytes;
    }

    bool String(std::string& value) {
        u32 size;
        if (!Count(size, 1)) return false;
        value.resize(size);
        return Read(value.data(), size);
    }

    bool Complete() const { return m_remaining == 0; }

private:
    fs::IBinaryStream& m_file;
    usize              m_remaining { 0 };
};

inline bool LoadShaderFromFile(std::vector<ShaderCode>& codes, usize stages, ShaderCacheInput& file) {
    u32 count;
    if (!file.Count(count, sizeof(u32)) || count == 0 || count != stages) return false;

    std::vector<ShaderCode> loaded(count);
    for (auto& code : loaded) {
        u32 size;
        if (!file.Count(size, 1) || size < 5 * sizeof(u32) || size % sizeof(u32)) return false;
        code.resize(size / sizeof(u32));
        if (!file.Read(code.data(), size) || code.front() != SpvMagicNumber) return false;
    }
    if (!file.Complete()) return false;
    codes = std::move(loaded);
    return true;
}

inline void SaveShaderToFile(std::span<const ShaderCode> codes, fs::IBinaryStreamW& file) {
    WriteSPVVesion(file, kShaderBinaryVersion);
    file.WriteUint32((u32)codes.size());
    for (const auto& c : codes) {
        u32 size = (u32)c.size() * 4;
        file.WriteUint32(size);
        file.Write((const char*)c.data(), size);
    }
}

inline std::string GenPreparedShaderSha1(std::span<const WPShaderUnit> units,
                                         const Combos& combos,
                                         std::span<const WPShaderTexInfo> texinfos) {
    std::ostringstream out;
    out << kPreparedShaderPipelineKey;
    for (const auto& unit : units) {
        out << static_cast<int>(unit.stage) << '\n';
        out << utils::genSha1(unit.src) << '\n';
    }
    for (const auto& [name, value] : combos) {
        out << name << '=' << value << '\n';
    }
    for (const auto& texinfo : texinfos) {
        out << static_cast<int>(texinfo.enabled)
            << static_cast<int>(texinfo.screenSpaceSampleYFlip) << '\n';
    }
    const auto data = out.str();
    return utils::genSha1(std::span<const char>(data.data(), data.size()));
}

inline std::string GenPreShaderSha1(std::string_view expanded_src,
                                    std::span<const WPShaderTexInfo> texinfos) {
    std::ostringstream out;
    out << "pre-shader-v10-sized-records\n";
    out << utils::genSha1(expanded_src) << '\n';
    for (const auto& texinfo : texinfos) {
        out << static_cast<int>(texinfo.enabled);
        out << static_cast<int>(texinfo.screenSpaceSampleYFlip);
        for (const auto component_enabled : texinfo.composEnabled) {
            out << static_cast<int>(component_enabled);
        }
        out << '\n';
    }

    const auto data = out.str();
    return utils::genSha1(std::span<const char>(data.data(), data.size()));
}

inline void WriteString(fs::IBinaryStreamW& file, std::string_view value) {
    file.WriteUint32(static_cast<u32>(value.size()));
    if (! value.empty()) file.Write(value.data(), value.size());
}

inline bool LoadStringMap(Map<std::string, std::string>& map, ShaderCacheInput& file) {
    u32 count;
    if (!file.Count(count, 2 * sizeof(u32))) return false;
    for (u32 i = 0; i < count; ++i) {
        std::string key, value;
        if (!file.String(key) || !file.String(value) ||
            !map.emplace(std::move(key), std::move(value)).second) return false;
    }
    return true;
}

inline void SaveStringMap(const Map<std::string, std::string>& map, fs::IBinaryStreamW& file) {
    file.WriteUint32(static_cast<u32>(map.size()));
    for (const auto& [key, value] : map) {
        WriteString(file, key);
        WriteString(file, value);
    }
}

inline bool LoadShaderValue(ShaderValue& value, ShaderCacheInput& file) {
    u32 count;
    if (!file.Count(count, sizeof(float))) return false;
    std::vector<float> values(count);
    if (!file.Read(values.data(), count * sizeof(float))) return false;
    value = ShaderValue(values);
    return true;
}

inline void SaveShaderValue(const ShaderValue& value, fs::IBinaryStreamW& file) {
    file.WriteUint32(static_cast<u32>(value.size()));
    for (size_t i = 0; i < value.size(); i++) {
        const float component = value[i];
        file.Write(&component, sizeof(component));
    }
}

inline bool LoadShaderValueMap(ShaderValueMap& map, ShaderCacheInput& file) {
    u32 count;
    if (!file.Count(count, 2 * sizeof(u32))) return false;
    for (u32 i = 0; i < count; ++i) {
        std::string key;
        ShaderValue value;
        if (!file.String(key) || !LoadShaderValue(value, file) ||
            !map.emplace(std::move(key), std::move(value)).second) return false;
    }
    return true;
}

inline void SaveShaderValueMap(const ShaderValueMap& map, fs::IBinaryStreamW& file) {
    file.WriteUint32(static_cast<u32>(map.size()));
    for (const auto& [key, value] : map) {
        WriteString(file, key);
        SaveShaderValue(value, file);
    }
}

inline bool LoadDefaultTexs(WPDefaultTexs& def_texs, ShaderCacheInput& file) {
    u32 count;
    if (!file.Count(count, 2 * sizeof(u32))) return false;
    def_texs.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        u32 slot;
        std::string default_tex;
        if (!file.Word(slot) || slot > std::numeric_limits<i32>::max() ||
            !file.String(default_tex)) return false;
        def_texs.emplace_back(static_cast<i32>(slot), std::move(default_tex));
    }
    return true;
}

inline void SaveDefaultTexs(const WPDefaultTexs& def_texs, fs::IBinaryStreamW& file) {
    file.WriteUint32(static_cast<u32>(def_texs.size()));
    for (const auto& [slot, default_tex] : def_texs) {
        file.WriteInt32(slot);
        WriteString(file, default_tex);
    }
}

inline bool LoadPreShaderInfo(WPShaderInfo& shader_info, ShaderCacheInput& file) {
    WPShaderInfo loaded;
    if (!LoadStringMap(loaded.combos, file) || !LoadStringMap(loaded.alias, file) ||
        !LoadStringMap(loaded.materialTypes, file) ||
        !LoadStringMap(loaded.materialConversions, file) ||
        !LoadShaderValueMap(loaded.svs, file) || !LoadDefaultTexs(loaded.defTexs, file) ||
        !file.Complete()) return false;
    shader_info = std::move(loaded);
    return true;
}

inline void SavePreShaderInfo(const WPShaderInfo& shader_info, fs::IBinaryStreamW& file) {
    WriteVersion("WSHM", file, kPreShaderMetadataVersion);
    SaveStringMap(shader_info.combos, file);
    SaveStringMap(shader_info.alias, file);
    SaveStringMap(shader_info.materialTypes, file);
    SaveStringMap(shader_info.materialConversions, file);
    SaveShaderValueMap(shader_info.svs, file);
    SaveDefaultTexs(shader_info.defTexs, file);
}

inline void MergeShaderInfo(WPShaderInfo& into, const WPShaderInfo& from) {
    for (const auto& [key, value] : from.combos) {
        into.combos[key] = value;
    }
    for (const auto& [key, value] : from.alias) {
        into.alias[key] = value;
    }
    for (const auto& [key, value] : from.materialTypes) {
        into.materialTypes[key] = value;
    }
    for (const auto& [key, value] : from.materialConversions) {
        into.materialConversions[key] = value;
    }
    for (const auto& [key, value] : from.svs) {
        into.svs[key] = value;
    }
    into.defTexs.insert(into.defTexs.end(), from.defTexs.begin(), from.defTexs.end());
}

struct ExpandedShaderSource {
    std::string expanded_src;
    std::string src_without_includes;
    std::string include_src;
};

// Keep shader metadata independent of combo values. Header defaults are read first, then
// the material's own declarations take precedence. DXC must see conditional includes in
// their original scope, including local aliases and the order of nested dependencies.
// Shaders containing only unconditional headers keep the legacy declaration-first layout.
inline ExpandedShaderSource ExpandShaderSource(fs::VFS& vfs, std::string_view src,
                                               unsigned depth = 0) {
    ExpandedShaderSource result;
    result.src_without_includes = src;
    if (src.find("#include") == std::string_view::npos) {
        result.expanded_src = src;
        return result;
    }

    bool keep_order = depth != 0;
    size_t last_definition = 0;
    size_t earliest = 0;
    size_t latest = std::string_view::npos;
    unsigned conditions = 0;
    int brace_depth = 0;
    bool block_comment = false;
    size_t copied = 0;
    for (size_t pos = 0; pos < src.size();) {
        const size_t begin = pos;
        const auto   end = src.find('\n', begin);
        const auto   line = src.substr(begin, end - begin);
        pos = end == std::string_view::npos ? src.size() : end + 1;
        const auto token = block_comment ? std::string_view{} : TrimLeadingHorizontalWhitespace(line);
        UpdateBraceDepth(line, brace_depth, block_comment);
        if (token.starts_with("#if")) ++conditions;
        if (token.starts_with("#endif") && conditions) --conditions;
        if (StartsWithToken(token, "#define") || StartsWithToken(token, "#undef")) {
            last_definition = pos;
            if (copied != 0) latest = std::min(latest, begin);
        }
        if (StartsWithToken(token, "#require")) latest = std::min(latest, begin);
        if (!StartsWithToken(token, "#include")) continue;

        const auto path = TrimLeadingHorizontalWhitespace(token.substr(8));
        if (!path.starts_with('"')) continue;
        const auto close = path.find('"', 1);
        if (close == std::string_view::npos) continue;
        const std::string name(path.substr(1, close - 1));
        const std::string file = "/assets/shaders/" + name;
        earliest = last_definition;
        keep_order |= conditions != 0;
        result.src_without_includes.replace(begin, line.size(), line.size(), ' ');
        result.expanded_src.append(src.substr(copied, begin - copied));
        const auto header_start = result.expanded_src.size();
        result.expanded_src += "\n//-----include " + name + "\n";
        // An absent dependency in a disabled branch must not produce a load error. Put the
        // diagnostic in the branch, so an active dependency still fails with its file name.
        if (depth >= 64) {
            result.expanded_src += "#error Shader include depth exceeded\n";
        } else if (const auto builtin = BuiltinShaderHeader(vfs, name, file);
                   !builtin.empty()) {
            result.expanded_src += ExpandShaderSource(vfs, builtin, depth + 1).expanded_src;
        } else if (!vfs.Contains(file)) {
            result.expanded_src += "#error ";
            result.expanded_src += kMissingHeaderMessage;
            result.expanded_src += name + "\n";
        } else {
            auto header = fs::GetFileContent(vfs, file);
            ApplyKnownIncludeSourceFixes(name, header);
            // A billboard and its model can both include the shared tangent
            // helpers. Put the guard in the shader so an inactive branch
            // cannot suppress the next active include.
            if (name == "common_vertex.h" && !vfs.ContainsBeforeMount(file, "assets")) {
                header = "#ifndef VIVID_SHARED_VERTEX_HELPERS\n"
                         "#define VIVID_SHARED_VERTEX_HELPERS\n" + header + "\n#endif\n";
            }
            result.expanded_src += ExpandShaderSource(vfs, header, depth + 1).expanded_src;
        }
        result.expanded_src += "\n//-----include end\n";
        if (depth == 0)
            result.include_src.append(result.expanded_src, header_start, std::string::npos);
        copied = begin + line.size();
    }

    const auto insertion = keep_order ? 0 : FindIncludeInsertPos(result.src_without_includes, 0);
    // Grouping helpers below the declarations is safe only inside the same
    // macro scope. Preserve sampler aliases in front of their includes and
    // keep the helpers in front of any generated light loop that uses them.
    if (keep_order || insertion < earliest || insertion > latest) {
        result.expanded_src.append(src.substr(copied));
    } else {
        result.expanded_src = result.src_without_includes;
        result.expanded_src.insert(insertion, result.include_src);
    }
    return result;
}

inline bool LoadPreparedShaderUnits(std::span<WPShaderUnit> units, ShaderCacheInput& file) {
    u32 count;
    if (!file.Count(count, sizeof(u32)) || count == 0 || count != units.size()) return false;

    // The original source is needed for a clean recompile when any later
    // stage is incomplete. Publish the whole set only after validation.
    std::vector<WPShaderUnit> loaded(count);
    for (usize i = 0; i < units.size(); ++i) {
        u32 stage;
        if (!file.Word(stage) || stage != static_cast<u32>(units[i].stage)) return false;
        if (!file.String(loaded[i].src) || loaded[i].src.empty()) return false;

        auto& info = loaded[i].preprocess_info;
        if (!LoadStringMap(info.input, file) || !LoadStringMap(info.output, file) ||
            !LoadStringMap(info.uniforms, file)) return false;
        u32 active_count;
        if (!file.Count(active_count, sizeof(u32))) return false;
        for (u32 j = 0; j < active_count; ++j) {
            u32 slot;
            if (!file.Word(slot) || !info.active_tex_slots.insert(slot).second) return false;
        }
    }
    if (!file.Complete()) return false;
    for (usize i = 0; i < units.size(); ++i) {
        units[i].src = std::move(loaded[i].src);
        units[i].preprocess_info = std::move(loaded[i].preprocess_info);
    }
    return true;
}

inline void SavePreparedShaderUnits(std::span<const WPShaderUnit> units, fs::IBinaryStreamW& file) {
    WriteVersion("WSRC", file, kPreparedShaderSourceVersion);
    file.WriteUint32(static_cast<u32>(units.size()));
    for (const auto& unit : units) {
        file.WriteInt32(static_cast<int32_t>(unit.stage));
        file.WriteUint32(static_cast<u32>(unit.src.size()));
        if (! unit.src.empty()) file.Write(unit.src.data(), unit.src.size());

        SaveStringMap(unit.preprocess_info.input, file);
        SaveStringMap(unit.preprocess_info.output, file);
        SaveStringMap(unit.preprocess_info.uniforms, file);

        file.WriteUint32(static_cast<u32>(unit.preprocess_info.active_tex_slots.size()));
        for (const auto slot : unit.preprocess_info.active_tex_slots) {
            file.WriteUint32(slot);
        }
    }
}

inline std::string FormatIODecl(const IODecl& decl) {
    const char* storage = "varying";
    if (decl.storage == 'a') storage = "attribute";
    if (decl.storage == 'i') storage = "in";
    if (decl.storage == 'o') storage = "out";
    return std::string(storage) + " " + decl.type + " " + decl.name + decl.array + ";";
}

inline std::string NormalizeIOArray(std::string_view array) {
    std::string normalized;
    normalized.reserve(array.size());
    for (const char ch : array) {
        if (! std::isspace(static_cast<unsigned char>(ch))) normalized.push_back(ch);
    }
    return normalized;
}

struct MergedIODecl {
    IODecl     decl;
    ShaderType stage;
    bool       producer;
};

inline bool MergeIODecl(std::vector<MergedIODecl>& merged, const IODecl& incoming,
                        ShaderType incoming_stage, bool incoming_is_producer,
                        bool allow_producer_type_coercion, std::string_view shader_name) {
    if (IsPositionIODecl(incoming)) return true;
    auto existing = std::find_if(merged.begin(), merged.end(), [&](const auto& candidate) {
        return candidate.decl.name == incoming.name;
    });
    if (existing == merged.end()) {
        merged.push_back(MergedIODecl { incoming, incoming_stage, incoming_is_producer });
        return true;
    }

    const bool same_type = ToHLSLType(existing->decl.type) == ToHLSLType(incoming.type);
    const bool same_array = NormalizeIOArray(existing->decl.array) ==
        NormalizeIOArray(incoming.array);
    if (same_type && same_array) {
        if (incoming_is_producer && ! existing->producer) {
            *existing = MergedIODecl { incoming, incoming_stage, true };
        }
        return true;
    }

    const MergedIODecl incoming_tagged { incoming, incoming_stage, incoming_is_producer };
    if (! same_array || ! allow_producer_type_coercion ||
        existing->producer == incoming_is_producer) {
        LOG_ERROR("DXC WE shader '%.*s' has incompatible I/O '%s' first_stage=%s "
                  "second_stage=%s first='%s' second='%s'",
                  static_cast<int>(shader_name.size()),
                  shader_name.data(),
                  incoming.name.c_str(),
                  DxcStageLogName(existing->stage),
                  DxcStageLogName(incoming_stage),
                  FormatIODecl(existing->decl).c_str(),
                  FormatIODecl(incoming).c_str());
        return false;
    }

    const MergedIODecl& producer = existing->producer ? *existing : incoming_tagged;
    const MergedIODecl& consumer = existing->producer ? incoming_tagged : *existing;
    LOG_INFO("DXC WE shader '%.*s' applies producer-owned I/O coercion '%s' producer_stage=%s "
             "consumer_stage=%s producer='%s' consumer='%s'",
             static_cast<int>(shader_name.size()),
             shader_name.data(),
             incoming.name.c_str(),
             DxcStageLogName(producer.stage),
             DxcStageLogName(consumer.stage),
             FormatIODecl(producer.decl).c_str(),
             FormatIODecl(consumer.decl).c_str());
    if (incoming_is_producer) {
        *existing = MergedIODecl { incoming, incoming_stage, true };
    }
    return true;
}

inline bool BuildStageInterface(std::span<const IODecl> producer_decls,
                                ShaderType producer_stage,
                                std::span<const IODecl> consumer_decls,
                                ShaderType consumer_stage,
                                bool allow_producer_type_coercion,
                                std::string_view shader_name,
                                std::vector<IODecl>& result) {
    std::vector<MergedIODecl> merged;
    merged.reserve(producer_decls.size() + consumer_decls.size());
    const auto merge_decls = [&](std::span<const IODecl> declarations, ShaderType stage,
                                 bool producer) {
        for (const auto& decl : declarations) {
            if (! MergeIODecl(merged,
                              decl,
                              stage,
                              producer,
                              allow_producer_type_coercion,
                              shader_name)) {
                return false;
            }
        }
        return true;
    };
    if (! merge_decls(producer_decls, producer_stage, true) ||
        ! merge_decls(consumer_decls, consumer_stage, false)) {
        return false;
    }
    result.clear();
    result.reserve(merged.size());
    for (auto& decl : merged) result.push_back(std::move(decl.decl));
    // Both adjacent stages must assign locations in the same semantic order.
    std::sort(result.begin(), result.end(), [](const IODecl& a, const IODecl& b) {
        return a.name < b.name;
    });
    return true;
}

inline bool CollectIODecls(const Map<std::string, std::string>* declarations,
                           std::string_view shader_name, ShaderType stage,
                           std::vector<IODecl>& result) {
    result.clear();
    if (declarations == nullptr) return true;
    result.reserve(declarations->size());
    for (const auto& [name, line] : *declarations) {
        auto decl = ParseIODecl(line);
        if (! decl.has_value()) {
            LOG_ERROR("DXC WE shader '%.*s' could not parse recorded %s I/O '%s': '%s'",
                      static_cast<int>(shader_name.size()),
                      shader_name.data(),
                      DxcStageLogName(stage),
                      name.c_str(),
                      line.c_str());
            return false;
        }
        result.push_back(std::move(*decl));
    }
    return true;
}

inline std::string_view ShaderUnitDebugName(const WPShaderUnit& unit) {
    return unit.debug_name.empty() ? std::string_view(DxcDebugNameForStage(unit.stage))
                                   : std::string_view(unit.debug_name);
}

inline bool FinalprocessDxcWeSource(const WPShaderUnit& unit,
                                    const WPShaderUnit* pre,
                                    const WPShaderUnit* next,
                                    const Map<std::string, std::string>& uniforms_union,
                                    Map<std::string, size_t>& sampler_bindings,
                                    Map<std::string, size_t>& varying_counts,
                                    std::string& finalized) {
    const auto shader_name = ShaderUnitDebugName(unit);
    auto [io_decls, without_io]      = ScanAndStripIO(unit.src);
    auto [samplers, without_samplers] = ScanAndStripSamplers(without_io);
    auto body                        = StripUniforms(without_samplers);
    body                             = StripDxcLineDirectives(body);
    size_t top_level_const_updates { 0 };
    body = MakeTopLevelConstGlobalsStaticForDxc(body, top_level_const_updates);
    if (top_level_const_updates > 0) {
        LOG_INFO("DXC WE finalization made %zu top-level const globals static for %s shader",
                 top_level_const_updates,
                 DxcStageLogName(unit.stage));
    }

    std::vector<IODecl> attrs;
    std::vector<IODecl> own_inputs;
    std::vector<IODecl> own_outputs;
    for (const auto& decl : io_decls) {
        if (unit.stage == ShaderType::VERTEX) {
            // Vertex `in` declarations are inputs just like `attribute`; routing a system
            // vertex ID through varyings would emit an invalid vertex-output semantic.
            if (decl.storage == 'a' || decl.storage == 'i') attrs.push_back(decl);
            else own_outputs.push_back(decl);
        } else if (unit.stage == ShaderType::FRAGMENT) {
            own_inputs.push_back(decl);
        } else if (decl.storage == 'i') {
            own_inputs.push_back(decl);
        } else if (decl.storage == 'o') {
            own_outputs.push_back(decl);
        }
    }

    std::vector<IODecl> previous_outputs;
    std::vector<IODecl> next_inputs;
    if (! CollectIODecls(pre != nullptr ? &pre->preprocess_info.output : nullptr,
                         shader_name,
                         pre != nullptr ? pre->stage : unit.stage,
                         previous_outputs) ||
        ! CollectIODecls(next != nullptr ? &next->preprocess_info.input : nullptr,
                         shader_name,
                         next != nullptr ? next->stage : unit.stage,
                         next_inputs)) {
        return false;
    }

    std::string generated;
    DxcSynthOutput synth;
    if (unit.stage == ShaderType::GEOMETRY) {
        std::vector<IODecl> geometry_inputs;
        std::vector<IODecl> geometry_outputs;
        if (! BuildStageInterface(previous_outputs,
                                  pre != nullptr ? pre->stage : ShaderType::VERTEX,
                                  own_inputs,
                                  ShaderType::GEOMETRY,
                                  true,
                                  shader_name,
                                  geometry_inputs) ||
            ! BuildStageInterface(own_outputs,
                                  ShaderType::GEOMETRY,
                                  next_inputs,
                                  next != nullptr ? next->stage : ShaderType::FRAGMENT,
                                  true,
                                  shader_name,
                                  geometry_outputs)) {
            return false;
        }
        generated += "\n// === auto-generated WE geometry interfaces ===\n";
        EmitVSFSStruct(generated, "WW_VSOut", geometry_inputs, true);
        EmitVSFSStruct(generated, "WW_PSIn", geometry_outputs, true);
        if (! RewriteGSMain(body, shader_name, unit.stage)) return false;
    } else {
        std::vector<IODecl> canonical_attrs;
        std::vector<IODecl> varyings;
        if (! BuildStageInterface(attrs,
                                  unit.stage,
                                  {},
                                  unit.stage,
                                  false,
                                  shader_name,
                                  canonical_attrs)) {
            return false;
        }
        const bool interface_ok = unit.stage == ShaderType::VERTEX
            ? BuildStageInterface(own_outputs,
                                  ShaderType::VERTEX,
                                  next_inputs,
                                  next != nullptr ? next->stage : ShaderType::FRAGMENT,
                                  true,
                                  shader_name,
                                  varyings)
            : BuildStageInterface(previous_outputs,
                                  pre != nullptr ? pre->stage : ShaderType::VERTEX,
                                  own_inputs,
                                  ShaderType::FRAGMENT,
                                  true,
                                  shader_name,
                                  varyings);
        if (! interface_ok) return false;
        if (unit.stage == ShaderType::VERTEX && next && next->stage == ShaderType::FRAGMENT) {
            HlslTokens tokens;
            for (const auto& decl : varyings) {
                const size_t declared = ParseArrayCount(decl.array);
                if (declared <= 1) continue;
                if (tokens.tokens.empty() &&
                    ! TokenizeHlslForRewrite(body, shader_name, unit.stage, tokens)) return false;
                const size_t count = PackedVaryingCount(body, tokens, decl.name);
                if (count && count < declared) varying_counts.emplace(decl.name, count);
            }
        }
        synth = SynthesizeDxcEntry(unit.stage, canonical_attrs, varyings, varying_counts);
        generated += synth.pre;
    }

    if (! uniforms_union.empty()) {
        generated += "\n// === auto-generated WE uniform block ===\n";
        generated += EmitCBufferStd140(uniforms_union);
    }
    if (! samplers.empty()) {
        generated += "\n// === auto-generated WE samplers ===\n";
        generated += EmitSamplerBlock(samplers, sampler_bindings);
    }

    // DXC has already preprocessed the WE source, so the placeholder is now just a stable splice
    // point for declarations that must precede the renamed user shader_main(). Appending the
    // wrapper after the body keeps the call target visible without forcing source-order hacks into
    // authored shaders.
    const bool inserted_generated_block = ReplaceAll(body, SHADER_PLACEHOLD, generated);
    if (! inserted_generated_block) {
        LOG_ERROR("DXC WE finalization could not find shader splice marker shader='%.*s' stage=%s",
                  static_cast<int>(shader_name.size()),
                  shader_name.data(),
                  DxcStageLogName(unit.stage));
        return false;
    }
    finalized = unit.stage == ShaderType::GEOMETRY ? std::move(body) : body + synth.post;
    return true;
}

inline bool PrepareShaderUnitsForDxc(fs::VFS& vfs, std::span<WPShaderUnit> units,
                                     WPShaderInfo* shader_info,
                                     std::span<const WPShaderTexInfo> texinfos) {
    for (auto& unit : units) {
        unit.src = ApplyScreenSpaceTextureSampleYFlip(unit.src, texinfos);
        std::string preprocessed;
        if (! PreprocessDxcWeSource(vfs,
                                    unit.src,
                                    unit.stage,
                                    shader_info->combos,
                                    unit.preprocess_info,
                                    ShaderUnitDebugName(unit),
                                    preprocessed)) {
            return false;
        }
        unit.src = std::move(preprocessed);
    }

    Map<std::string, std::string> uniforms_union;
    for (const auto& unit : units) {
        for (const auto& [name, type] : unit.preprocess_info.uniforms) {
            uniforms_union.try_emplace(name, type);
        }
    }

    Map<std::string, size_t> sampler_bindings;
    Map<std::string, size_t> varying_counts;
    for (usize i = 0; i < units.size(); i++) {
        auto&               unit      = units[i];
        const WPShaderUnit* pre_info  = i >= 1 ? &units[i - 1] : nullptr;
        const WPShaderUnit* post_info = i + 1 < units.size() ? &units[i + 1] : nullptr;
        std::string finalized;
        if (! FinalprocessDxcWeSource(
                unit, pre_info, post_info, uniforms_union, sampler_bindings, varying_counts, finalized)) {
            return false;
        }
        unit.src = std::move(finalized);
    }
    return true;
}

inline bool ShouldPackVaryings(std::span<const WPShaderUnit> units) {
    // Vulkan guarantees 64 fragment input components. DXC normally assigns
    // a separate four-component location to every scalar or vector varying.
    constexpr size_t guaranteed_locations = 64 / 4;
    const bool wide = std::any_of(units.begin(), units.end(), [](const auto& unit) {
        return unit.stage == ShaderType::FRAGMENT &&
               unit.preprocess_info.input.size() > guaranteed_locations;
    });
    if (! wide) return false;

    // DXC's signature packing splits arrays into distinct SPIR-V variables.
    // Keep dynamically indexed arrays intact across the entire stage chain.
    const auto has_array = [](const auto& declarations) {
        return std::any_of(declarations.begin(), declarations.end(), [](const auto& entry) {
            return entry.second.find('[') != std::string::npos;
        });
    };
    for (const auto& unit : units) {
        if (unit.stage != ShaderType::VERTEX && has_array(unit.preprocess_info.input)) return false;
        if (unit.stage != ShaderType::FRAGMENT && has_array(unit.preprocess_info.output)) return false;
    }
    return true;
}

inline const char* DxcEntryPointForStage(ShaderType stage) {
    switch (stage) {
    case ShaderType::VERTEX: return "main_vs";
    case ShaderType::GEOMETRY: return "main_gs";
    case ShaderType::FRAGMENT: return "main_ps";
    }
    return "main";
}

inline const char* DxcDebugNameForStage(ShaderType stage) {
    switch (stage) {
    case ShaderType::VERTEX: return "wallpaper-we.vert";
    case ShaderType::GEOMETRY: return "wallpaper-we.geom";
    case ShaderType::FRAGMENT: return "wallpaper-we.frag";
    }
    return "wallpaper-we.shader";
}

inline const char* DxcStageLogName(ShaderType stage) {
    switch (stage) {
    case ShaderType::VERTEX: return "vertex";
    case ShaderType::GEOMETRY: return "geometry";
    case ShaderType::FRAGMENT: return "fragment";
    }
    return "unknown";
}

} // namespace

size_t WPShaderInfo::MaterialValueComponents(std::string_view uniform_name) const {
    const auto declaration = materialTypes.find(std::string(uniform_name));
    if (declaration == materialTypes.end()) return 0;

    // Defaults and authored bindings consume the same declaration. Neither may choose a
    // property width from the current JSON/default value or from its populated components.
    const auto& type = declaration->second;
    if (type.find("vec2") != std::string::npos || type == "float2") return 2;
    if (type.find("vec3") != std::string::npos || type == "float3") return 3;
    if (type.find("vec4") != std::string::npos || type == "float4") return 4;
    return 1;
}

std::string WPShaderParser::PreShaderSrc(fs::VFS& vfs, const std::string& src,
                                         WPShaderInfo*                       pWPShaderInfo,
                                         const std::vector<WPShaderTexInfo>& texinfos,
                                         WPShaderLoadCache* cache) {
    // The metadata record is independent of the receiving material's
    // overrides. Merge it anew at each stage, even for identical sources.
    WPShaderLoadCache::PreShader* record = nullptr;
    if (cache && vfs.IsMounted("cache")) {
        auto [it, inserted] = cache->preShaders.try_emplace(
            std::pair { cache->sourceId(src), texinfos });
        record = &it->second;
        if (!inserted) {
            MergeShaderInfo(*pWPShaderInfo, record->info);
            return record->expanded;
        }
    }
    auto expanded = ExpandShaderSource(vfs, src);

    if (! vfs.IsMounted("cache")) {
        ParseWPShader(expanded.include_src, pWPShaderInfo, texinfos);
        ParseWPShader(expanded.src_without_includes, pWPShaderInfo, texinfos);
        return expanded.expanded_src;
    }

    const auto cache_key  = GenPreShaderSha1(expanded.expanded_src, texinfos);
    const auto cache_path = GetPreShaderCachePath(cache_key);

    WPShaderInfo cached_info;
    bool         cache_hit { false };
    if (auto cache_file = vfs.TryOpen(cache_path)) {
        ShaderCacheInput input(*cache_file, "WSHM", kPreShaderMetadataVersion);
        cache_hit = LoadPreShaderInfo(cached_info, input);
    }
    if (! cache_hit) {
        ParseWPShader(expanded.include_src, &cached_info, texinfos);
        ParseWPShader(expanded.src_without_includes, &cached_info, texinfos);

        if (auto cache_file = vfs.OpenW(cache_path); cache_file) {
            SavePreShaderInfo(cached_info, *cache_file);
        }
    }

    MergeShaderInfo(*pWPShaderInfo, cached_info);
    if (record) {
        record->info = std::move(cached_info);
        record->expanded = expanded.expanded_src;
    }
    return expanded.expanded_src;
}

static void CollectSampledSlots(const vulkan::ShaderReflected& reflected, Set<uint>& slots) {
    slots.clear();
    for (uint slot = 0; slot < WE_GLTEX_NAMES.size(); ++slot) {
        if (reflected.binding_map.contains(WE_GLTEX_NAMES[slot])) slots.insert(slot);
    }
}

std::shared_ptr<const vulkan::ShaderProgram> WPShaderParser::LoadProgram(
    Scene& scene, std::span<const WPShaderUnit> input, fs::VFS& vfs, WPShaderInfo* info,
    const std::vector<WPShaderTexInfo>& texinfos) {
    auto* cache = scene.shaderLoadCache.get();
    WPShaderLoadCache::ProgramKey key;
    if (cache) {
        // Resolve the full input after lighting, texture formats and material
        // overrides. Shader names alone do not identify compiled variants.
        info->combos["REVERSEDEPTH"] = "1";
        auto& [combos, textures, stages] = key;
        combos = info->combos;
        textures = texinfos;
        for (const auto& unit : input)
            stages.emplace_back(unit.stage, unit.debug_name, cache->sourceId(unit.src));
        if (const auto it = cache->programs.find(key); it != cache->programs.end())
            return it->second;
    }

    // Compilation rewrites its stages. A deferred texture may still need
    // the original sources for another combination of format defines.
    std::vector<WPShaderUnit> units(input.begin(), input.end());
    std::vector<ShaderCode> codes;
    if (!CompileToSpv(scene.scene_id, units, codes, vfs, info, texinfos)) return {};
    auto program = std::make_shared<vulkan::ShaderProgram>();
    std::vector<vulkan::Uni_ShaderSpv> stages;
    if (!vulkan::GenReflect(codes, stages, program->reflection)) return {};
    for (auto& stage : stages) program->stages.emplace_back(std::move(stage));
    CollectSampledSlots(program->reflection, program->sampled_tex_slots);
    for (auto& unit : units)
        program->active_tex_slots.merge(unit.preprocess_info.active_tex_slots);
    if (cache) cache->programs.emplace(std::move(key), program);
    return program;
}

bool WPShaderParser::ReflectTextureSlots(std::span<const ShaderCode> codes, Set<uint>& slots) {
    Set<std::string> uniforms;
    return ReflectUniforms(codes, uniforms, &slots);
}

bool WPShaderParser::ReflectUniforms(std::span<const ShaderCode> codes,
                                    Set<std::string>& uniforms, Set<uint>* texture_slots) {
    // Membership comes from the returned executable on both compilation and cache-hit paths.
    // This derived query never changes the raw metadata or persisted shader records.
    vulkan::ShaderReflected reflected;
    std::vector<vulkan::Uni_ShaderSpv> stages;
    if (!vulkan::GenReflect(codes, stages, reflected)) return false;

    if (texture_slots) CollectSampledSlots(reflected, *texture_slots);
    uniforms = std::move(reflected.accessed_uniforms);
    return true;
}

bool WPShaderParser::CompileToSpv(std::string_view scene_id, std::span<WPShaderUnit> units,
                                  std::vector<ShaderCode>& codes, fs::VFS& vfs,
                                  WPShaderInfo* shader_info, std::span<const WPShaderTexInfo> texs) {
    auto compile = [](std::span<WPShaderUnit> units, std::vector<ShaderCode>& codes,
                      bool pack_varyings) {
        std::vector<vulkan::ShaderCompUnit> vunits(units.size());
        for (usize i = 0; i < units.size(); i++) {
            auto&               unit     = units[i];
            auto&               vunit    = vunits[i];

            vunit.src             = unit.src;
            vunit.stage           = unit.stage;
            vunit.source_language = vulkan::ShaderSourceLanguage::HLSL;
            vunit.debug_name      = std::string(ShaderUnitDebugName(unit));
            vunit.entry_point     = DxcEntryPointForStage(unit.stage);
        }

        vulkan::ShaderCompOpt opt;
        opt.target_env        = vulkan::ShaderTargetEnv::VULKAN_1_1;
        opt.auto_map_bindings = true;
        opt.pack_varyings     = pack_varyings;
        opt.preserve_fragment_rounding = true;

        std::vector<vulkan::Uni_ShaderSpv> spvs(units.size());

        if (! vulkan::CompileAndLinkShaderUnits(vunits, opt, spvs)) {
            return false;
        }

        codes.clear();
        for (auto& spv : spvs) {
            codes.emplace_back(std::move(spv->spirv));
        }
        return true;
    };

    // Scene depth runs reversed (near plane at clip depth 1, far at 0, GREATER test). Stock
    // shaders branch on this combo for their depth-dependent code (volumetric ray clipping,
    // occlusion-test placement, cascade bounds), so every compile carries it. It also feeds the
    // prepared-shader cache key through the combo list.
    shader_info->combos["REVERSEDEPTH"] = "1";

    const bool has_cache_dir = vfs.IsMounted("cache");

    if (has_cache_dir) {
        const std::string prepared_sha1 = GenPreparedShaderSha1(units, shader_info->combos, texs);
        const std::string prepared_cache_file_path = GetPreparedShaderCachePath(scene_id, prepared_sha1);

        bool cache_hit = false;
        if (auto cache_file = vfs.TryOpen(prepared_cache_file_path)) {
            ShaderCacheInput input(*cache_file, "WSRC", kPreparedShaderSourceVersion);
            cache_hit = LoadPreparedShaderUnits(units, input);
        }
        if (! cache_hit) {
            if (! PrepareShaderUnitsForDxc(vfs, units, shader_info, texs)) return false;
            if (auto cache_file = vfs.OpenW(prepared_cache_file_path); cache_file) {
                ::SavePreparedShaderUnits(units, *cache_file);
            }
        }
    } else if (! PrepareShaderUnitsForDxc(vfs, units, shader_info, texs)) {
        return false;
    }

    const bool pack_varyings = ShouldPackVaryings(units);
    if (! has_cache_dir) return compile(units, codes, pack_varyings);

    std::string cache_key_input =
        "spv-backend=dxc\n"
        "we-pipeline=dxc-checked-modules-v4\n";
    if (pack_varyings) cache_key_input += "signature=packed-v1\n";
    cache_key_input += GenSha1(units);
    const std::string sha1 = utils::genSha1(
        std::span<const char>(cache_key_input.data(), cache_key_input.size()));
    const std::string cache_file_path = GetCachePath(scene_id, sha1);

    if (auto cache_file = vfs.TryOpen(cache_file_path)) {
        ShaderCacheInput input(*cache_file, "SPVS", kShaderBinaryVersion);
        if (LoadShaderFromFile(codes, units.size(), input)) return true;
    }

    if (! compile(units, codes, pack_varyings)) return false;
    if (auto cache_file = vfs.OpenW(cache_file_path); cache_file) {
        ::SaveShaderToFile(codes, *cache_file);
    }
    return true;
}
