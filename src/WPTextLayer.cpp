#include "WPTextLayer.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <span>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cairo/cairo.h>
#include <fontconfig/fontconfig.h>
#include <glib.h>
#include <pango/pangocairo.h>
#include <pango/pangofc-font.h>
#include <pango/pangofc-fontmap.h>

#include <Eigen/Geometry>

#include <ft2build.h>
#include FT_FREETYPE_H

#include "Fs/VFS.h"
#include "Scene/include/Scene/SceneCamera.h"
#include "Scene/include/Scene/SceneDestinationTarget.h"
#include "Scene/include/Scene/SceneImageEffectLayer.h"
#include "Scene/include/Scene/SceneNode.h"
#include "Scene/include/Scene/Scene.h"
#include "SpecTexs.hpp"
#include "Utils/Logging.h"
#include "Utils/Sha.hpp"
#include "WPJson.hpp"
#include "WPSceneScriptMedia.hpp"

using namespace wallpaper;

namespace
{

constexpr std::string_view kFontCacheDir { "/tmp/hanabi-scene-font-cache" };
constexpr double kBaseTextResolutionDpi { 96.0 };
constexpr double kTextPointSizeToAuthoringUnits { 4.0 };
constexpr float  kMinTextVisualScaleFactor { 0.0625f };
constexpr int    kTextGlyphAtlasMaxExtent { 1024 };
constexpr int    kTextGlyphAtlasPadding { 1 };
constexpr float  kScreenAnchoredTextStackGap { 1.0f };
constexpr float  kTextPlacementEpsilon { 0.000001f };

uint16_t ResolveTextMeshExtent(float value) {
    return static_cast<uint16_t>(std::max(1, static_cast<int>(std::lround(value))));
}

void GenCardMesh(SceneMesh&                    mesh,
                 const std::array<uint16_t, 2> size) {
    const float left = -(size[0] / 2.0f);
    const float right = size[0] / 2.0f;
    const float bottom = -(size[1] / 2.0f);
    const float top = size[1] / 2.0f;
    const float z = 0.0f;

    // Background and bridge cards use forward-facing triangles with the bottom-left/top-right
    // diagonal. Pair UVs with these positions so a one-sided material affects visibility, not
    // texture orientation. RebuildTextMesh below retains this winding when live text is resized.
    const std::array<float, 12> positions {
        left, top, z,
        left, bottom, z,
        right, top, z,
        right, bottom, z,
    };
    const std::array<float, 8> texcoords { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f };

    SceneVertexArray vertex(
        {
            { WE_IN_POSITION.data(), VertexType::FLOAT3 },
            { WE_IN_TEXCOORD.data(), VertexType::FLOAT2 },
        },
        4);
    vertex.SetVertex(WE_IN_POSITION, positions);
    vertex.SetVertex(WE_IN_TEXCOORD, texcoords);
    mesh.AddVertexArray(std::move(vertex));
}

const nlohmann::json* ResolveTextPropertyValueNode(const nlohmann::json& json) {
    if (! json.is_object()) return &json;
    if (json.contains("value") && ! json.at("value").is_null()) return &json.at("value");

    if (json.contains("animation") && json.at("animation").is_object()) {
        const auto& animation    = json.at("animation");
        bool        start_paused = false;
        if (animation.contains("options") && animation.at("options").is_object() &&
            animation.at("options").contains("startpaused") &&
            animation.at("options").at("startpaused").is_boolean()) {
            start_paused = animation.at("options").at("startpaused").get<bool>();
        }

        if (start_paused && animation.contains("c0") && animation.at("c0").is_array() &&
            ! animation.at("c0").empty() && animation.at("c0").front().is_object() &&
            animation.at("c0").front().contains("value") &&
            ! animation.at("c0").front().at("value").is_null()) {
            return &animation.at("c0").front().at("value");
        }
    }

    return nullptr;
}

template<typename T>
void ReadLiteralOrDynamicValue(const nlohmann::json& json, const char* name, T* out_value) {
    if (out_value == nullptr || ! json.contains(name) || json.at(name).is_null()) return;

    const auto* value_node = ResolveTextPropertyValueNode(json.at(name));
    if (value_node == nullptr) return;

    GET_JSON_VALUE_NOWARN(*value_node, *out_value);
}

std::array<int32_t, 4> UniformTextPadding(int32_t value) {
    return { value, value, value, value };
}

int32_t MaxTextPaddingEdge(const std::array<int32_t, 4>& padding) {
    return std::max({ padding[0], padding[1], padding[2], padding[3] });
}

int TextPaddingHorizontal(const std::array<int32_t, 4>& padding) {
    return padding[3] + padding[1];
}

int TextPaddingVertical(const std::array<int32_t, 4>& padding) {
    return padding[0] + padding[2];
}

void ReadTextPaddingValue(const nlohmann::json& json,
                          int32_t              object_id,
                          std::array<float, 2>* out_padding) {
    if (!json.contains("padding") || json.at("padding").is_null()) {
        return;
    }

    const auto* value_node = ResolveTextPropertyValueNode(json.at("padding"));
    if (value_node == nullptr) return;

    if (ReadJsonFloatVectorValue(*value_node, *out_padding)) return;
    const std::string raw = value_node->dump();
    LOG_ERROR("TextPaddingParse: layer=%d unsupported padding=%s", object_id, raw.c_str());
}

std::string NormalizeAssetPath(fs::VFS& vfs, std::string_view path) {
    if (path.empty()) return {};
    if (path.starts_with('/')) return std::string(path);

    const std::string asset_path = std::string("/assets/") + std::string(path);
    if (vfs.Contains(asset_path)) return asset_path;
    if (vfs.Contains(path)) return std::string(path);
    return asset_path;
}

std::string NormalizeSystemFontAlias(std::string font) {
    if (! font.starts_with("systemfont_")) return font;

    font.erase(0, std::string("systemfont_").size());
    std::replace(font.begin(), font.end(), '_', ' ');
    if (font == "default") return "Sans";
    return font.empty() ? std::string("Sans") : font;
}

std::string LowercaseAscii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

struct AssetFontCacheEntry {
    std::string request_path;
    std::string asset_path;
    std::string family;
    std::string temp_font_path;
    std::string content_hash;
    size_t      byte_count { 0 };
};

struct AssetFontCacheState {
    std::mutex mutex;
    std::unordered_map<std::string, AssetFontCacheEntry> entries;
    std::unordered_map<std::string, std::string> scene_asset_content_keys;
    std::unordered_set<std::string> missing_scene_asset_keys;
};

AssetFontCacheState& GetAssetFontCacheState() {
    static AssetFontCacheState state;
    return state;
}

std::string MakeAssetFontCacheKey(std::string_view request_path,
                                  std::string_view asset_path,
                                  std::string_view content_hash,
                                  size_t           byte_count) {
    // Different wallpapers can reuse the same authored request path and the same virtual VFS asset
    // path for different font bytes. Include the content identity in the lookup key so a scene reuse
    // never returns a family/temp file that belongs to the previous wallpaper.
    std::string key;
    key.reserve(request_path.size() + asset_path.size() + content_hash.size() + 32);
    key.append(request_path);
    key.push_back('\n');
    key.append(asset_path);
    key.push_back('\n');
    key.append(content_hash);
    key.push_back('\n');
    key.append(std::to_string(byte_count));
    return key;
}

std::string MakeSceneAssetFontCacheKey(uint64_t         vfs_identity,
                                       std::string_view request_path,
                                       std::string_view asset_path) {
    // Scene reuse keeps the renderer object alive, but every load builds a new VFS. Keying the fast
    // path by that VFS identity plus the authored and normalized font paths lets runtime text ticks
    // reuse the already resolved family without collapsing two different wallpapers that both use
    // "fonts/foo.ttf" into the same cache entry.
    std::string key;
    key.reserve(request_path.size() + asset_path.size() + 48);
    key.append(std::to_string(vfs_identity));
    key.push_back('\n');
    key.append(request_path);
    key.push_back('\n');
    key.append(asset_path);
    return key;
}

bool WriteAssetFontTempFile(const AssetFontCacheEntry& entry, std::string_view bytes) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(kFontCacheDir.data()), ec);
    if (ec) {
        LOG_ERROR("failed to create text font temp directory: request=%s asset=%s dir=%s error=%s",
                  entry.request_path.c_str(),
                  entry.asset_path.c_str(),
                  kFontCacheDir.data(),
                  ec.message().c_str());
        return false;
    }

    bool should_write = true;
    const auto existing_size = std::filesystem::file_size(entry.temp_font_path, ec);
    if (!ec && existing_size == entry.byte_count) {
        std::ifstream cached(entry.temp_font_path, std::ios::binary);
        std::string existing(entry.byte_count, '\0');
        if (cached.read(existing.data(), static_cast<std::streamsize>(existing.size())))
            should_write = existing != bytes;
    }

    if (should_write) {
        // Separate workers can request the same font on a cold start. Publish
        // the complete file by rename so a concurrent reader or an active
        // Fontconfig mapping never observes a truncated collection.
        g_autoptr(GError) error = nullptr;
        if (!g_file_set_contents_full(entry.temp_font_path.c_str(), bytes.data(),
                                      static_cast<gssize>(bytes.size()),
                                      G_FILE_SET_CONTENTS_CONSISTENT, 0600, &error)) {
            LOG_ERROR("failed to publish text font: request=%s asset=%s bytes=%zu error=%s",
                      entry.request_path.c_str(),
                      entry.asset_path.c_str(),
                      bytes.size(),
                      error->message);
            return false;
        }
    }

    const auto temp_size = std::filesystem::file_size(entry.temp_font_path, ec);
    if (ec || temp_size != entry.byte_count) {
        LOG_ERROR("text font temp file validation failed: request=%s asset=%s temp=%s expected=%zu",
                  entry.request_path.c_str(),
                  entry.asset_path.c_str(),
                  entry.temp_font_path.c_str(),
                  entry.byte_count);
        return false;
    }

    return true;
}

// Asset fonts must not enter the process-wide application font set. A
// hidden layer would otherwise change both explicit system-font selection
// and the fallback glyphs of later layers. Each view includes the normal
// system configuration plus exactly one content-addressed asset font.
PangoFontMap* AssetFontMap(uint64_t scene, const AssetFontCacheEntry& entry) {
    using Map = std::unique_ptr<PangoFontMap, decltype(&g_object_unref)>;
    // Pango caches its layout state per thread. The main and render loopers
    // each create their own map once per face, never once per clock update.
    thread_local uint64_t active_scene {};
    thread_local std::unordered_map<std::string, Map> maps;
    if (active_scene != scene) {
        maps.clear();
        active_scene = scene;
    }
    const auto& file = entry.temp_font_path;
    if (const auto found = maps.find(file); found != maps.end()) return found->second.get();

    std::error_code error;
    if (std::filesystem::file_size(file, error) != entry.byte_count || error) return nullptr;
    std::unique_ptr<FcConfig, decltype(&FcConfigDestroy)> config(FcInitLoadConfigAndFonts(),
                                                               &FcConfigDestroy);
    Map map(pango_cairo_font_map_new(), &g_object_unref);
    if (!config || !map || !PANGO_IS_FC_FONT_MAP(map.get())) return nullptr;
    // A file alias keeps system faces with the same family and style from
    // taking precedence over the asset in this map.
    const std::string rule =
        "<fontconfig><match target=\"scan\"><test name=\"file\" compare=\"contains\">"
        "<string>" + std::string(kFontCacheDir) + "/</string></test>"
        "<edit name=\"family\" mode=\"assign_replace\"><name>file</name></edit></match></fontconfig>";
    if (!FcConfigParseAndLoadFromMemory(config.get(),
                                        reinterpret_cast<const FcChar8*>(rule.c_str()), FcTrue) ||
        !FcConfigAppFontAddFile(config.get(), reinterpret_cast<const FcChar8*>(file.c_str()))) {
        LOG_ERROR("cannot register text asset %s", entry.asset_path.c_str());
        return nullptr;
    }
    pango_fc_font_map_set_config(PANGO_FC_FONT_MAP(map.get()), config.get());
    return maps.emplace(file, std::move(map)).first->second.get();
}

PangoLayout* CreateTextLayout(cairo_t* cr, PangoFontMap* map) {
    if (!map) return pango_cairo_create_layout(cr);
    auto* context = pango_font_map_create_context(map);
    pango_cairo_update_context(cr, context);
    auto* layout = pango_layout_new(context);
    g_object_unref(context);
    return layout;
}

void ApplyTextCairoRenderOptions(cairo_t* cr) {
    if (cr == nullptr) return;
    auto* options = cairo_font_options_create();
    // Text is rendered into transparent textures and later composited by the scene.
    // Gray antialiasing avoids the colored fringes that LCD/subpixel AA produces
    // on transparent surfaces, while slight hinting keeps edges softer.
    cairo_font_options_set_antialias(options, CAIRO_ANTIALIAS_GRAY);
    cairo_font_options_set_subpixel_order(options, CAIRO_SUBPIXEL_ORDER_DEFAULT);
    cairo_font_options_set_hint_style(options, CAIRO_HINT_STYLE_SLIGHT);
    cairo_font_options_set_hint_metrics(options, CAIRO_HINT_METRICS_OFF);

    cairo_set_antialias(cr, CAIRO_ANTIALIAS_BEST);
    cairo_set_font_options(cr, options);
    cairo_font_options_destroy(options);
}

void ApplyTextFontRenderOptions(cairo_t* cr, PangoLayout* layout) {
    if (cr == nullptr || layout == nullptr) return;

    ApplyTextCairoRenderOptions(cr);
    auto* options = cairo_font_options_create();
    cairo_get_font_options(cr, options);
    pango_cairo_context_set_font_options(pango_layout_get_context(layout), options);
    pango_cairo_update_layout(cr, layout);

    cairo_font_options_destroy(options);
}

void ApplyTextResolution(PangoLayout* layout) {
    if (layout == nullptr) return;

    auto* context = pango_layout_get_context(layout);
    if (context == nullptr) return;

    // Keep Pango metrics in logical project units. The cairo surface device scale
    // below is what changes backing-texture density for HiDPI and world scaling.
    pango_cairo_context_set_resolution(context, kBaseTextResolutionDpi);
}

void ApplyWallpaperEngineTextSize(PangoFontDescription* desc, double point_size) {
    if (desc == nullptr) return;

    // Wallpaper Engine stores text `pointsize` in authored canvas pixels, while Pango's regular
    // point-size API converts through the 96/72 DPI ratio. Use an absolute Pango size so the glyph
    // metrics stay in the same pixel-space contract as the scene JSON and the Windows renderer.
    pango_font_description_set_absolute_size(desc, std::max(1.0, point_size) * PANGO_SCALE);
}

void ReadVisibleBinding(const nlohmann::json& json, VisibleBinding* binding) {
    if (binding == nullptr || ! json.is_object()) return;

    GET_JSON_NAME_VALUE_NOWARN(json, "value", binding->value);
    if (! json.contains("user") || json.at("user").is_null()) return;

    const auto& user = json.at("user");
    if (user.is_string()) {
        GET_JSON_VALUE(user, binding->user.name);
        return;
    }
    if (! user.is_object()) return;

    GET_JSON_NAME_VALUE_NOWARN(user, "name", binding->user.name);
    GET_JSON_NAME_VALUE_NOWARN(user, "condition", binding->user.condition);
}

PangoAlignment ToPangoAlignment(std::string_view alignment) {
    if (alignment == "center") return PANGO_ALIGN_CENTER;
    if (alignment == "right") return PANGO_ALIGN_RIGHT;
    return PANGO_ALIGN_LEFT;
}

Eigen::Vector3f AlignmentOffset(std::string_view alignment, std::array<float, 2> size);

bool TextLayerUsesMaterialTint(const wpscene::WPTextObject& object) {
    (void)object;
    // Owner colors are applied at draw time: coverage glyphs consume the foreground RGB,
    // palette glyphs consume only its alpha, and the background uses its own quad.
    return true;
}

bool TextLayerUsesTightTransparentGlyphBounds(
    const wpscene::WPTextObject& object,
    const TextLayerRenderContract& render_contract) {
    return !object.opaquebackground && !render_contract.RequiresBridge();
}

// Each padding edge contributes at most this many layout pixels to the text box.
constexpr int32_t kMaxTextPaddingEdge = 512;

std::array<int32_t, 4> ResolveTextLayoutPadding(
    const wpscene::WPTextObject& object,
    const TextLayerRenderContract& render_contract) {
    // The opaque-background property sets the layout flag that preserves padding independently of
    // visible effects or publication. Only transparent text can drop padding when its entire
    // effect chain becomes hidden; the background quad must continue covering the padded AABB in
    // that same transition.
    if (!object.opaquebackground && !render_contract.UsesEffectPadding())
        return UniformTextPadding(0);
    const auto raster_edge = [](float value) {
        return static_cast<int32_t>(
            std::lround(std::min(value, static_cast<float>(kMaxTextPaddingEdge))));
    };
    const int32_t horizontal = raster_edge(object.padding[0]);
    const int32_t vertical = raster_edge(object.padding[1]);
    return { vertical, horizontal, vertical, horizontal };
}

bool TextObjectUsesImplicitSceneAlignment(const wpscene::WPTextObject& object) {
    return object.anchor.empty() || object.anchor == "none";
}

bool TextObjectUsesParagraphCenterPivot(const wpscene::WPTextObject& object) {
    return TextObjectUsesImplicitSceneAlignment(object) &&
           object.horizontalalign == "center" && object.verticalalign == "center";
}

bool TextObjectUsesAutoSizedParagraphBox(const wpscene::WPTextObject& object) {
    return !object.limitwidth && !object.limitrows;
}

enum class TextCropCenterProjection
{
    LocalLayoutBox,
    ParentCrossAxis,
};

TextCropCenterProjection ResolveTextCropCenterProjection(
    const wpscene::WPTextObject& object,
    const TextLayerRenderContract& render_contract) {
    if (TextLayerUsesTightTransparentGlyphBounds(object, render_contract) &&
        TextObjectUsesParagraphCenterPivot(object) && TextObjectUsesAutoSizedParagraphBox(object)) {
        return TextCropCenterProjection::ParentCrossAxis;
    }
    return TextCropCenterProjection::LocalLayoutBox;
}

Eigen::Matrix3f BuildTextPlacementRotation(const wpscene::WPTextObject& object) {
    Eigen::Affine3f transform = Eigen::Affine3f::Identity();
    transform.prerotate(Eigen::AngleAxisf(object.angles[0], Eigen::Vector3f::UnitX()));
    transform.prerotate(Eigen::AngleAxisf(object.angles[1], Eigen::Vector3f::UnitY()));
    transform.prerotate(Eigen::AngleAxisf(object.angles[2], Eigen::Vector3f::UnitZ()));
    return transform.linear();
}

Eigen::Matrix3f BuildTextPlacementLinearTransform(const wpscene::WPTextObject& object) {
    Eigen::Affine3f transform = Eigen::Affine3f::Identity();
    transform.prescale(Eigen::Vector3f { object.scale[0], object.scale[1], object.scale[2] });
    transform.prerotate(Eigen::AngleAxisf(object.angles[0], Eigen::Vector3f::UnitX()));
    transform.prerotate(Eigen::AngleAxisf(object.angles[1], Eigen::Vector3f::UnitY()));
    transform.prerotate(Eigen::AngleAxisf(object.angles[2], Eigen::Vector3f::UnitZ()));
    return transform.linear();
}

std::optional<Eigen::Vector3f> ResolveTextLocalOffsetForParentOffset(
    const wpscene::WPTextObject& object,
    const Eigen::Vector3f&       parent_offset) {
    const auto linear = BuildTextPlacementLinearTransform(object);
    if (std::abs(linear.determinant()) <= kTextPlacementEpsilon) return std::nullopt;
    return linear.inverse() * parent_offset;
}

Eigen::Vector3f OriginVector(std::array<float, 3> origin) {
    return Eigen::Vector3f { origin[0], origin[1], origin[2] };
}

float SignedScaleUnit(float value) {
    return value < 0.0f ? -1.0f : 1.0f;
}

std::array<float, 2> ResolveTextCropLocalCenter(
    const wpscene::WPTextObject& object,
    const TextLayerRenderContract& render_contract,
    std::array<float, 3>         origin,
    std::array<float, 2>         crop_center) {
    if (ResolveTextCropCenterProjection(object, render_contract) !=
            TextCropCenterProjection::ParentCrossAxis ||
        std::abs(crop_center[0]) <= kTextPlacementEpsilon) {
        return crop_center;
    }

    Eigen::Vector3f parent_cross_direction =
        BuildTextPlacementRotation(object) * Eigen::Vector3f::UnitY();
    const float direction_length = parent_cross_direction.norm();
    if (direction_length <= kTextPlacementEpsilon) return crop_center;
    parent_cross_direction /= direction_length;

    const float origin_cross = OriginVector(origin).dot(parent_cross_direction);
    if (std::abs(origin_cross) <= kTextPlacementEpsilon) return crop_center;

    // Auto-sized transparent text can expose a tight cropped glyph rectangle while the scene node
    // still places the authored paragraph box. For an implicit paragraph-center pivot, inline crop
    // bias and the matching cross-axis correction must be projected through the same scale/rotation
    // transform that SceneNode consumes. This keeps the rule data-driven: character shape only
    // contributes measured crop metrics, while placement is determined by paragraph alignment,
    // origin, scale, and angles.
    Eigen::Vector3f resolved_center {
        crop_center[0] * SignedScaleUnit(object.scale[0]),
        0.0f,
        0.0f,
    };
    const Eigen::Vector3f parent_cross_offset =
        parent_cross_direction * -std::copysign(std::abs(crop_center[0]), origin_cross);
    const auto local_cross_offset =
        ResolveTextLocalOffsetForParentOffset(object, parent_cross_offset);
    if (!local_cross_offset.has_value()) return crop_center;

    resolved_center += *local_cross_offset;
    return {
        resolved_center.x(),
        resolved_center.y(),
    };
}

std::array<float, 2> ComputeCroppedDisplayOffset(std::string_view     alignment,
                                                 std::array<float, 2> full_display_size,
                                                 float crop_x, float crop_y, float crop_width,
                                                 float crop_height) {
    const std::array<float, 2> cropped_display_size {
        crop_width,
        crop_height,
    };
    const Eigen::Vector3f content_center_offset {
        -full_display_size[0] * 0.5f + crop_x + crop_width * 0.5f,
        full_display_size[1] * 0.5f - crop_y - crop_height * 0.5f,
        0.0f,
    };
    // Materialize the Eigen expression immediately. Using `auto` here stores an
    // unevaluated expression tree that can outlive the temporary vectors above
    // and produce garbage offsets nondeterministically.
    const Eigen::Vector3f applied_offset = AlignmentOffset(alignment, full_display_size) -
                                           AlignmentOffset(alignment, cropped_display_size) +
                                           content_center_offset;
    return {
        applied_offset.x(),
        applied_offset.y(),
    };
}

std::array<float, 2> ComputeCroppedContentCenter(std::array<float, 2> full_display_size,
                                                 float                crop_x,
                                                 float                crop_y,
                                                 float                crop_width,
                                                 float                crop_height) {
    // Glyph quads live inside one canonical text primitive. Their local translation only needs the
    // cropped bitmap center relative to the logical text box because anchor/alignment stay on the
    // owning scene node instead of being split across helper layers.
    return {
        -full_display_size[0] * 0.5f + crop_x + crop_width * 0.5f,
        full_display_size[1] * 0.5f - crop_y - crop_height * 0.5f,
    };
}

std::array<float, 2> ResolveVisibleTextDisplaySize(const TextLayerRuntimeState& state) {
    // The live scene primitive is the authoritative source of visible geometry. A null primitive can
    // only occur while a failed or incomplete runtime text object is being rejected by its caller.
    if (state.primitive != nullptr) {
        return state.object.opaquebackground || state.render_contract.RequiresBridge()
            ? state.primitive->layout.logical_size
            : state.primitive->layout.glyph_display_size;
    }
    return state.object.size;
}

std::array<float, 2> ResolveVisibleTextSourceSize(const TextLayerRuntimeState& state) {
    if (state.primitive != nullptr) {
        return state.object.opaquebackground || state.render_contract.RequiresBridge()
            ? state.primitive->layout.logical_source_size
            : state.primitive->layout.glyph_source_size;
    }
    // There is no shaped source rectangle for an incomplete runtime text object.
    return state.object.size;
}

std::array<float, 2> ResolveFullTextDisplaySize(const TextLayerRuntimeState& state) {
    if (state.primitive == nullptr) {
        return state.object.size;
    }

    const auto& layout = state.primitive->layout;
    if (layout.logical_source_size[0] <= 0.0f || layout.logical_source_size[1] <= 0.0f ||
        layout.glyph_source_size[0] <= 0.0f || layout.glyph_source_size[1] <= 0.0f ||
        layout.glyph_display_size[0] <= 0.0f || layout.glyph_display_size[1] <= 0.0f) {
        return state.object.size;
    }

    const float display_scale_x = layout.glyph_display_size[0] / layout.glyph_source_size[0];
    const float display_scale_y = layout.glyph_display_size[1] / layout.glyph_source_size[1];
    return {
        layout.logical_source_size[0] * display_scale_x,
        layout.logical_source_size[1] * display_scale_y,
    };
}

std::array<float, 2> ResolveDerivedTextDisplayOffset(const TextLayerRuntimeState& state,
                                                     std::string_view             alignment) {
    if (state.object.opaquebackground || state.primitive == nullptr) {
        return { 0.0f, 0.0f };
    }

    const auto& layout = state.primitive->layout;
    if (layout.glyph_display_size[0] <= 0.0f || layout.glyph_display_size[1] <= 0.0f) {
        return { 0.0f, 0.0f };
    }

    const auto full_display_size = ResolveFullTextDisplaySize(state);
    const auto cropped_display_size = layout.glyph_display_size;
    const float crop_x = layout.glyph_offset[0] + full_display_size[0] * 0.5f -
                         cropped_display_size[0] * 0.5f;
    const float crop_y = full_display_size[1] * 0.5f - cropped_display_size[1] * 0.5f -
                         layout.glyph_offset[1];
    return ComputeCroppedDisplayOffset(alignment,
                                       full_display_size,
                                       crop_x,
                                       crop_y,
                                       cropped_display_size[0],
                                       cropped_display_size[1]);
}

std::array<float, 2> ResolveVisibleTextDisplayOffset(const TextLayerRuntimeState& state,
                                                     std::string_view             alignment) {
    if (state.object.opaquebackground || state.render_contract.RequiresBridge()) {
        return { 0.0f, 0.0f };
    }
    return ResolveDerivedTextDisplayOffset(state, alignment);
}

float ResolveTextRasterDensityFactor(const wpscene::WPTextObject& object,
                                     const TextLayerRenderContract& render_contract) {
    (void)object;
    (void)render_contract;
    // Object scale is applied when the text is composited onto the scene. The atlas and
    // effect ping-pong stay at the authored letter box.
    return 1.0f;
}

bool HasExplicitTextScreenAnchor(const wpscene::WPTextObject& object) {
    return ! object.anchor.empty() && object.anchor != "none";
}

bool TextAnchorContains(std::string_view anchor, std::string_view token) {
    return anchor.find(token) != std::string_view::npos;
}

bool HasDirectionalTextScreenAnchor(const wpscene::WPTextObject& object) {
    if (! HasExplicitTextScreenAnchor(object)) return false;
    return TextAnchorContains(object.anchor, "left") || TextAnchorContains(object.anchor, "right") ||
           TextAnchorContains(object.anchor, "top") || TextAnchorContains(object.anchor, "bottom");
}

bool PropertyHasScriptOrAnimation(const nlohmann::json& json, const char* name) {
    if (! json.contains(name)) return false;
    const auto& value = json.at(name);
    return value.is_object() &&
           ((value.contains("script") && ! value.at("script").is_null()) ||
            (value.contains("animation") && ! value.at("animation").is_null()));
}

std::optional<std::string> ResolveFontFamily(fs::VFS& vfs, const std::string& font,
                                             PangoFontMap*& font_map) {
    if (font.empty()) {
        return std::string("Sans");
    }
    if (! IsSupportedFontAssetPath(font)) {
        return NormalizeSystemFontAlias(font);
    }

    const auto asset_path      = NormalizeAssetPath(vfs, font);
    const auto vfs_identity    = vfs.Identity();
    const auto scene_cache_key = MakeSceneAssetFontCacheKey(vfs_identity, font, asset_path);
    auto&      cache_state     = GetAssetFontCacheState();

    {
        std::scoped_lock lock(cache_state.mutex);
        if (cache_state.missing_scene_asset_keys.count(scene_cache_key) != 0) {
            return std::nullopt;
        }
        if (const auto scene_it = cache_state.scene_asset_content_keys.find(scene_cache_key);
            scene_it != cache_state.scene_asset_content_keys.end()) {
            if (const auto entry_it = cache_state.entries.find(scene_it->second);
                entry_it != cache_state.entries.end()) {
                font_map = AssetFontMap(vfs_identity, entry_it->second);
                if (font_map) {
                    return entry_it->second.temp_font_path;
                }

                LOG_ERROR("rebuilding scene text font entry after visibility failure: request=%s asset=%s temp=%s hash=%s bytes=%zu",
                          entry_it->second.request_path.c_str(),
                          entry_it->second.asset_path.c_str(),
                          entry_it->second.temp_font_path.c_str(),
                          entry_it->second.content_hash.c_str(),
                          entry_it->second.byte_count);
                cache_state.entries.erase(entry_it);
            }
            cache_state.scene_asset_content_keys.erase(scene_it);
        }
    }

    // A file reference must resolve in this project or its selected library.
    // Family names, including systemfont_ aliases, were handled above.
    auto stream = vfs.Open(asset_path);
    if (!stream) {
        std::scoped_lock lock(cache_state.mutex);
        cache_state.missing_scene_asset_keys.insert(scene_cache_key);
        LOG_ERROR("text layer font asset not found: %s", font.c_str());
        return std::nullopt;
    }
    const auto bytes = stream->ReadAllStr();
    if (bytes.empty()) {
        vfs.ReportInvalidFile(asset_path);
        LOG_ERROR("text layer font asset is empty: %s", font.c_str());
        return std::nullopt;
    }

    const auto content_hash = utils::genSha1(std::span<const char>(bytes.data(), bytes.size()));
    const auto byte_count   = bytes.size();
    const auto cache_key    = MakeAssetFontCacheKey(font, asset_path, content_hash, byte_count);

    {
        std::scoped_lock lock(cache_state.mutex);
        if (const auto it = cache_state.entries.find(cache_key); it != cache_state.entries.end()) {
            cache_state.scene_asset_content_keys[scene_cache_key] = cache_key;
            font_map = AssetFontMap(vfs_identity, it->second);
            if (font_map) {
                return it->second.temp_font_path;
            }

            LOG_ERROR("rebuilding cached text font entry after visibility failure: request=%s asset=%s temp=%s hash=%s bytes=%zu",
                      it->second.request_path.c_str(),
                      it->second.asset_path.c_str(),
                      it->second.temp_font_path.c_str(),
                      it->second.content_hash.c_str(),
                      it->second.byte_count);
            cache_state.entries.erase(it);
            cache_state.scene_asset_content_keys.erase(scene_cache_key);
        }
    }

    FT_Library library { nullptr };
    if (FT_Init_FreeType(&library) != 0) {
        LOG_ERROR("FreeType init failed while loading text font: %s", font.c_str());
        return std::nullopt;
    }

    FT_Face face { nullptr };
    if (FT_New_Memory_Face(library,
                           reinterpret_cast<const FT_Byte*>(bytes.data()),
                           static_cast<FT_Long>(bytes.size()),
                           0,
                           &face) != 0) {
        FT_Done_FreeType(library);
        vfs.ReportInvalidFile(asset_path);
        std::scoped_lock lock(cache_state.mutex);
        cache_state.missing_scene_asset_keys.insert(scene_cache_key);
        LOG_ERROR("FreeType failed to load text font: %s", font.c_str());
        return std::nullopt;
    }

    std::string family = face->family_name != nullptr ? face->family_name : "";
    if (family.empty()) {
        family = std::filesystem::path(font).stem().string();
    }

    FT_Done_Face(face);
    FT_Done_FreeType(library);

    const auto ext = std::filesystem::path(font).extension().string();
    AssetFontCacheEntry entry {
        .request_path = font,
        .asset_path = asset_path,
        .family = family,
        .temp_font_path =
            (std::filesystem::path(kFontCacheDir.data()) / (content_hash + ext)).string(),
        .content_hash = content_hash,
        .byte_count = byte_count,
    };

    // Asset fonts become regular temporary files once parsed because Fontconfig/Pango can only make
    // file-backed app fonts visible to layout engines. The cache stores the authored request, the VFS
    // asset path, and the content identity so later scene reuse can hit the cache without inventing a
    // separate per-wallpaper font namespace.
    std::scoped_lock lock(cache_state.mutex);
    if (WriteAssetFontTempFile(entry, bytes)) font_map = AssetFontMap(vfs_identity, entry);
    if (!font_map) {
        vfs.ReportInvalidFile(asset_path);
        return std::nullopt;
    }

    cache_state.entries.emplace(cache_key, entry);
    cache_state.scene_asset_content_keys[scene_cache_key] = cache_key;
    return entry.temp_font_path;
}

void ApplyAssetColorFontSelection(PangoLayout* layout,
                                 const wpscene::WPTextObject& object,
                                 const std::string& layout_text) {
    pango_layout_set_attributes(layout, nullptr);
    if (! IsSupportedFontAssetPath(object.font) || layout_text.empty()) return;

    auto* context = pango_layout_get_context(layout);
    auto* font = pango_context_load_font(context, pango_layout_get_font_description(layout));
    if (font == nullptr) {
        LOG_ERROR("failed to select text asset font: %s", object.font.c_str());
        return;
    }
    FcBool color_font = FcFalse;
    FcPatternGetBool(pango_fc_font_get_pattern(PANGO_FC_FONT(font)), FC_COLOR, 0, &color_font);
    if (! color_font) {
        g_object_unref(font);
        return;
    }

    // Emoji itemization can replace an explicitly requested family with the platform's generic
    // emoji family. A color font supplied by the scene owns the glyphs it contains. Keep that
    // selected face for fully covered grapheme clusters, while other clusters retain normal
    // font selection. Cluster boundaries prevent splitting combining characters or sequences
    // between font policies just because their individual code points have different coverage.
    const auto* text = layout_text.c_str();
    const int character_count = static_cast<int>(g_utf8_strlen(text, -1));
    std::vector<PangoLogAttr> boundaries(static_cast<size_t>(character_count) + 1);
    pango_get_log_attrs(text, static_cast<int>(layout_text.size()), -1,
                        pango_context_get_language(context), boundaries.data(),
                        static_cast<int>(boundaries.size()));
    auto* attributes = pango_attr_list_new();
    std::optional<guint> selected_start;
    guint cluster_start = 0;
    bool cluster_covered = true;
    auto flush_selected = [&](guint end) {
        if (! selected_start.has_value()) return;
        auto* attribute = pango_attr_fallback_new(FALSE);
        attribute->start_index = *selected_start;
        attribute->end_index = end;
        pango_attr_list_insert(attributes, attribute);
        selected_start.reset();
    };
    const auto* cursor = text;
    for (int index = 0; index < character_count; index++) {
        cluster_covered = cluster_covered && pango_font_has_char(font, g_utf8_get_char(cursor));
        cursor = g_utf8_next_char(cursor);
        if (! boundaries[static_cast<size_t>(index) + 1].is_cursor_position) continue;
        const auto cluster_end = static_cast<guint>(cursor - text);
        if (cluster_covered) {
            if (! selected_start.has_value()) selected_start = cluster_start;
        } else {
            flush_selected(cluster_start);
        }
        cluster_start = cluster_end;
        cluster_covered = true;
    }
    flush_selected(static_cast<guint>(layout_text.size()));
    pango_layout_set_attributes(layout, attributes);
    pango_attr_list_unref(attributes);
    g_object_unref(font);
}

void ConfigureLayout(PangoLayout* layout, const wpscene::WPTextObject& object, int content_width) {
    if (layout == nullptr) return;

    pango_layout_set_text(layout, object.text.c_str(), -1);
    ApplyAssetColorFontSelection(layout, object, object.text);
    pango_layout_set_alignment(layout, ToPangoAlignment(object.horizontalalign));
    pango_layout_set_justify(layout, object.blockalign ? TRUE : FALSE);
    pango_layout_set_wrap(layout, PANGO_WRAP_WORD_CHAR);

    if (content_width > 0) {
        pango_layout_set_width(layout, content_width * PANGO_SCALE);
    } else {
        pango_layout_set_width(layout, -1);
    }

    // Shape the complete text before applying the global row budget. Pango's negative
    // height limits each paragraph separately, and even a positive height keeps at least
    // one line per paragraph. Neither can discard later explicit newline paragraphs.
    // Width controls wrapping independently; it must not implicitly enable ellipsization.
    pango_layout_set_height(layout, -1);
    pango_layout_set_ellipsize(layout, PANGO_ELLIPSIZE_NONE);
    if (! object.limitrows || object.maxrows <= 0 ||
        pango_layout_get_line_count(layout) <= object.maxrows) return;

    auto* iterator = pango_layout_get_iter(layout);
    for (int row = 1; row < object.maxrows; ++row) pango_layout_iter_next_line(iterator);
    const auto* last_line = pango_layout_iter_get_line_readonly(iterator);
    PangoRectangle last_bounds {};
    pango_layout_iter_get_line_extents(iterator, nullptr, &last_bounds);
    std::string retained = object.text.substr(
        0, static_cast<size_t>(last_line->start_index + last_line->length));
    pango_layout_iter_free(iterator);
    while (! retained.empty() &&
           (retained.back() == ' ' || retained.back() == '\t' || retained.back() == '\r')) {
        retained.pop_back();
    }
    if (object.limituseellipsis && ! retained.ends_with("\u2026")) retained += "\u2026";

    // Line boundaries are UTF-8 shaping boundaries. Keep the authored text unchanged so
    // a later row/width update can restore it, and rebuild color-font attributes against
    // the retained text: the appended marker may select a different face. Measurement
    // and glyph generation use this same path and therefore share the final layout.
    pango_layout_set_text(layout, retained.c_str(), static_cast<int>(retained.size()));
    ApplyAssetColorFontSelection(layout, object, retained);
    if (object.limituseellipsis) {
        // Appending the marker can wrap the retained final line once more. The original
        // line's logical bottom supplies the global height budget in Pango units; later
        // paragraphs are already removed, so END can fit the marker inside that budget.
        pango_layout_set_height(layout, last_bounds.y + last_bounds.height);
        pango_layout_set_ellipsize(layout, PANGO_ELLIPSIZE_END);
    }
}

struct TextSurfaceCrop {
    int  x { 0 };
    int  y { 0 };
    int  width { 0 };
    int  height { 0 };
    int  margin { 0 };
    bool applied { false };
};

TextSurfaceCrop ResolveTextSurfaceCrop(
    const wpscene::WPTextObject& object,
    const TextLayerRenderContract& render_contract,
    int raster_width,
    int raster_height,
    double raster_scale,
    int draw_x,
    int draw_y,
    const PangoRectangle& ink_rect,
    int crop_padding) {
    TextSurfaceCrop crop {
        .x       = 0,
        .y       = 0,
        .width   = raster_width,
        .height  = raster_height,
        .margin  = 0,
        .applied = false,
    };
    if (raster_width <= 0 || raster_height <= 0) {
        return crop;
    }
    if (object.has_dynamic_layout_script && !render_contract.RequiresBridge()) {
        return crop;
    }

    if (ink_rect.width <= 0 || ink_rect.height <= 0) return crop;

    const double logical_min_x = static_cast<double>(draw_x + ink_rect.x);
    const double logical_min_y = static_cast<double>(draw_y + ink_rect.y);
    const double logical_max_x = static_cast<double>(draw_x + ink_rect.x + ink_rect.width);
    const double logical_max_y = static_cast<double>(draw_y + ink_rect.y + ink_rect.height);

    int min_x = static_cast<int>(std::floor(logical_min_x * raster_scale));
    int min_y = static_cast<int>(std::floor(logical_min_y * raster_scale));
    int max_x = static_cast<int>(std::ceil(logical_max_x * raster_scale)) - 1;
    int max_y = static_cast<int>(std::ceil(logical_max_y * raster_scale)) - 1;

    const int effect_margin = render_contract.RequiresBridge()
        ? std::max(1, static_cast<int>(std::ceil(raster_scale)))
        : 0;
    crop.margin = std::max({ static_cast<int>(std::lround(std::max(crop_padding, 0) * raster_scale)),
                             effect_margin,
                             std::max(1, static_cast<int>(std::ceil(raster_scale))) });

    min_x = std::max(0, min_x - crop.margin);
    min_y = std::max(0, min_y - crop.margin);
    max_x = std::min(raster_width - 1, max_x + crop.margin);
    max_y = std::min(raster_height - 1, max_y + crop.margin);

    crop.x       = min_x;
    crop.y       = min_y;
    crop.width   = std::max(1, max_x - min_x + 1);
    crop.height  = std::max(1, max_y - min_y + 1);
    crop.applied = crop.width < raster_width || crop.height < raster_height;
    return crop;
}

struct TextGlyphSourceBounds {
    float min_x { 0.0f };
    float min_y { 0.0f };
    float max_x { 0.0f };
    float max_y { 0.0f };
    bool  valid { false };
};

TextGlyphSourceBounds ResolveGlyphQuadSourceBounds(
    const std::vector<TextRasterLayoutResult::GlyphQuad>& quads) {
    TextGlyphSourceBounds bounds;
    bounds.min_x = std::numeric_limits<float>::max();
    bounds.min_y = std::numeric_limits<float>::max();
    bounds.max_x = std::numeric_limits<float>::lowest();
    bounds.max_y = std::numeric_limits<float>::lowest();

    for (const auto& quad : quads) {
        const float x = quad.source_rect[0];
        const float y = quad.source_rect[1];
        const float width = quad.source_rect[2];
        const float height = quad.source_rect[3];
        if (width <= 0.0f || height <= 0.0f) continue;
        if (!std::isfinite(x) || !std::isfinite(y) ||
            !std::isfinite(width) || !std::isfinite(height)) {
            continue;
        }

        bounds.min_x = std::min(bounds.min_x, x);
        bounds.min_y = std::min(bounds.min_y, y);
        bounds.max_x = std::max(bounds.max_x, x + width);
        bounds.max_y = std::max(bounds.max_y, y + height);
        bounds.valid = true;
    }

    if (!bounds.valid) {
        bounds.min_x = bounds.min_y = bounds.max_x = bounds.max_y = 0.0f;
    }
    return bounds;
}

void NormalizeGlyphQuadSourceBounds(std::vector<TextRasterLayoutResult::GlyphQuad>& quads,
                                    const TextGlyphSourceBounds& bounds) {
    if (!bounds.valid) return;
    for (auto& quad : quads) {
        quad.source_rect[0] -= bounds.min_x;
        quad.source_rect[1] -= bounds.min_y;
    }
}

std::shared_ptr<Image> BuildImageFromGlyphPixels(
    const std::string& texture_key,
    int                width,
    int                height,
    std::unique_ptr<uint8_t[]> pixels,
    bool                      color_glyph) {
    if (width <= 0 || height <= 0 || pixels == nullptr) return nullptr;

    auto image                     = std::make_shared<Image>();
    image->key                     = texture_key;
    image->header.width            = width;
    image->header.height           = height;
    image->header.mapWidth         = width;
    image->header.mapHeight        = height;
    image->header.count            = 1;
    image->header.format           = color_glyph ? TextureFormat::RGBA8 : TextureFormat::R8;
    image->header.type             = ImageType::PNG;
    image->header.sample.wrapS     = TextureWrap::CLAMP_TO_EDGE;
    image->header.sample.wrapT     = TextureWrap::CLAMP_TO_EDGE;
    image->header.sample.magFilter = TextureFilter::LINEAR;
    image->header.sample.minFilter = TextureFilter::LINEAR;

    image->slots.resize(1);
    image->slots[0].width  = width;
    image->slots[0].height = height;
    ImageData mipmap;
    mipmap.width  = width;
    mipmap.height = height;
    mipmap.size = static_cast<isize>(
        static_cast<size_t>(width) * static_cast<size_t>(height) * (color_glyph ? 4u : 1u));
    mipmap.data = ImageDataPtr(pixels.release(), [](uint8_t* ptr) {
        delete[] ptr;
    });
    image->slots[0].mipmaps.push_back(std::move(mipmap));
    return image;
}

struct TextGlyphBitmap {
    int                       width { 0 };
    int                       height { 0 };
    int                       origin_x_px { 0 };
    int                       origin_y_px { 0 };
    bool                      color_glyph { false };
    std::unique_ptr<uint8_t[]> pixels;
};

struct TextGlyphOccurrence {
    std::string cache_key;
    uint32_t    glyph_index { 0 };
    bool        cache_hit { false };
    int         origin_x_px { 0 };
    int         origin_y_px { 0 };
    float       x { 0.0f };
    float       y { 0.0f };
    int         width { 0 };
    int         height { 0 };
};

struct PackedTextGlyphEntry {
    uint32_t page_index { 0 };
    int      x { 0 };
    int      y { 0 };
    int      width { 0 };
    int      height { 0 };
};

struct TextGlyphAtlasBuildResult {
    std::vector<TextRasterLayoutResult::GlyphPage> pages;
    std::vector<TextRasterLayoutResult::GlyphQuad> quads;
    size_t                                          unique_glyph_count { 0 };
    size_t                                          glyph_instance_count { 0 };
    size_t                                          cache_hit_count { 0 };
    size_t                                          cache_miss_count { 0 };
};

std::string MakeTextGlyphCacheKey(PangoFont* font, PangoGlyph glyph, double raster_scale,
                                bool color_glyph) {
    std::string description = "<unknown>";
    if (font != nullptr) {
        if (auto* desc = pango_font_describe(font); desc != nullptr) {
            // pango_font_description_to_string() returns a newly allocated GLib string. Dynamic
            // text rebuilds call this path for every glyph occurrence, so copying the result into
            // std::string without releasing the transfer-full buffer leaked thousands of small
            // allocations per frame and produced linear renderer heap growth.
            gchar* serialized_desc = pango_font_description_to_string(desc);
            if (serialized_desc != nullptr) {
                description = serialized_desc;
                g_free(serialized_desc);
            }
            pango_font_description_free(desc);
        }
    }

    std::ostringstream out;
    // Glyph rasters are cached by the concrete resolved font description, glyph index, and raster
    // scale so that repeated clock/script updates can reuse the same glyph raster without
    // re-rasterizing the whole text layout or even the same glyph more than once. The explicit
    // atlas-raster version keeps long-lived renderer processes from reusing glyph bitmaps that
    // were generated under an older bounds contract or the pre-absolute-size font metric contract.
    // Palette rasters have their own version; the unchanged coverage encoding keeps its identity.
    out << description;
    // Pango describes two files with the same original family identically,
    // even when Fontconfig selected them by distinct file aliases.
    if (font && PANGO_IS_FC_FONT(font)) {
        auto* pattern = pango_fc_font_get_pattern(PANGO_FC_FONT(font));
        FcChar8* file = nullptr;
        int index = 0;
        if (pattern && FcPatternGetString(pattern, FC_FILE, 0, &file) == FcResultMatch) {
            FcPatternGetInteger(pattern, FC_INDEX, 0, &index);
            out << "|face=" << file << '#' << index;
        }
    }
    out << "|glyph=" << glyph << "|scaleMilli="
        << static_cast<int>(std::lround(raster_scale * 1000.0))
        << (color_glyph ? "|atlasRasterV=6|color=1" : "|atlasRasterV=4");
    return out.str();
}

struct TextGlyphRasterBounds {
    double min_x { 0.0 };
    double min_y { 0.0 };
    double max_x { 0.0 };
    double max_y { 0.0 };
    int    min_x_px { 0 };
    int    min_y_px { 0 };
    int    max_x_px { 0 };
    int    max_y_px { 0 };
    int    width { 0 };
    int    height { 0 };
};

void DrawSingleTextGlyph(cairo_t* cr, PangoFont* font, PangoGlyph glyph, bool color_glyph) {
    auto* glyphs = pango_glyph_string_new();
    pango_glyph_string_set_size(glyphs, 1);
    glyphs->glyphs[0].glyph = glyph;
    glyphs->glyphs[0].geometry.width = 0;
    glyphs->glyphs[0].geometry.x_offset = 0;
    glyphs->glyphs[0].geometry.y_offset = 0;
    glyphs->glyphs[0].attr.is_cluster_start = 1;
    // Retain the shaped raster mode for both painted bounds and atlas pixels. The glyph's
    // color layers must be drawn even when its base outline contains no contours.
    glyphs->glyphs[0].attr.is_color = color_glyph;
    pango_cairo_show_glyph_string(cr, font, glyphs);
    pango_glyph_string_free(glyphs);
}

std::optional<TextGlyphRasterBounds> ResolveTextGlyphRasterBounds(PangoFont* font,
                                                                  PangoGlyph glyph,
                                                                  double     raster_scale,
                                                                  bool       color_glyph) {
    if (font == nullptr || glyph == 0) return std::nullopt;

    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = 0.0;
    double max_y = 0.0;
    bool   have_bounds = false;

    if (color_glyph) {
        // Color-layer fonts can report an empty base-glyph ink rectangle while painting visible
        // contours. Record the same draw used by the atlas on an unbounded surface and measure
        // its painted extent; a guessed em box can clip layers extending beyond the base glyph.
        auto* recording = cairo_recording_surface_create(CAIRO_CONTENT_COLOR_ALPHA, nullptr);
        auto* cr = cairo_create(recording);
        ApplyTextCairoRenderOptions(cr);
        cairo_set_source_rgba(cr, 1.0, 1.0, 1.0, 1.0);
        cairo_move_to(cr, 0.0, 0.0);
        DrawSingleTextGlyph(cr, font, glyph, true);
        double width = 0.0;
        double height = 0.0;
        cairo_recording_surface_ink_extents(recording, &min_x, &min_y, &width, &height);
        cairo_destroy(cr);
        cairo_surface_destroy(recording);
        if (width <= 0.0 || height <= 0.0) return std::nullopt;
        max_x = min_x + width;
        max_y = min_y + height;
        have_bounds = true;
    }

    // Coverage glyphs retain their scaled-font metric path and Pango ink measurement.
    if (!color_glyph && PANGO_IS_CAIRO_FONT(font)) {
        if (auto* scaled_font = pango_cairo_font_get_scaled_font(PANGO_CAIRO_FONT(font));
            scaled_font != nullptr) {
            cairo_glyph_t cairo_glyph {};
            cairo_glyph.index = glyph;
            cairo_text_extents_t extents {};
            cairo_scaled_font_glyph_extents(scaled_font, &cairo_glyph, 1, &extents);
            if (extents.width > 0.0 && extents.height > 0.0) {
                min_x = extents.x_bearing;
                min_y = extents.y_bearing;
                max_x = extents.x_bearing + extents.width;
                max_y = extents.y_bearing + extents.height;
                have_bounds = true;
            }
        }
    }

    if (!have_bounds) {
        PangoRectangle ink_rect {};
        pango_font_get_glyph_extents(font, glyph, &ink_rect, nullptr);
        if (ink_rect.width <= 0 || ink_rect.height <= 0) return std::nullopt;

        min_x = static_cast<double>(ink_rect.x) / static_cast<double>(PANGO_SCALE);
        min_y = static_cast<double>(ink_rect.y) / static_cast<double>(PANGO_SCALE);
        max_x =
            static_cast<double>(ink_rect.x + ink_rect.width) / static_cast<double>(PANGO_SCALE);
        max_y =
            static_cast<double>(ink_rect.y + ink_rect.height) / static_cast<double>(PANGO_SCALE);
    }

    // The full-layout renderer always left a little raster-space slack around visible content.
    // Keeping the same gutter here prevents atlas glyphs from shaving off hinted edges or blur
    // fringes even when the text later expands into the larger runtime display geometry.
    const int glyph_margin = std::max(1, static_cast<int>(std::ceil(raster_scale)));
    TextGlyphRasterBounds bounds;
    bounds.min_x = min_x;
    bounds.min_y = min_y;
    bounds.max_x = max_x;
    bounds.max_y = max_y;
    bounds.min_x_px = static_cast<int>(std::floor(min_x * raster_scale)) - glyph_margin;
    bounds.min_y_px = static_cast<int>(std::floor(min_y * raster_scale)) - glyph_margin;
    bounds.max_x_px = static_cast<int>(std::ceil(max_x * raster_scale)) - 1 + glyph_margin;
    bounds.max_y_px = static_cast<int>(std::ceil(max_y * raster_scale)) - 1 + glyph_margin;
    bounds.width = std::max(1, bounds.max_x_px - bounds.min_x_px + 1);
    bounds.height = std::max(1, bounds.max_y_px - bounds.min_y_px + 1);
    return bounds;
}

struct TextGlyphCoverageBounds {
    int min_x { 0 };
    int min_y { 0 };
    int max_x { 0 };
    int max_y { 0 };
    bool has_coverage { false };
};

TextGlyphCoverageBounds ResolveTextGlyphCoverageBounds(const uint8_t* data,
                                                       int            width,
                                                       int            height,
                                                       int            stride) {
    TextGlyphCoverageBounds bounds;
    if (data == nullptr || width <= 0 || height <= 0 || stride <= 0) return bounds;

    for (int y = 0; y < height; y++) {
        const auto* row = data + stride * y;
        for (int x = 0; x < width; x++) {
            if (row[x * 4 + 3] == 0) continue;
            if (!bounds.has_coverage) {
                bounds.min_x = bounds.max_x = x;
                bounds.min_y = bounds.max_y = y;
                bounds.has_coverage = true;
                continue;
            }
            bounds.min_x = std::min(bounds.min_x, x);
            bounds.min_y = std::min(bounds.min_y, y);
            bounds.max_x = std::max(bounds.max_x, x);
            bounds.max_y = std::max(bounds.max_y, y);
        }
    }
    return bounds;
}

std::shared_ptr<TextGlyphBitmap> BuildTextGlyphBitmap(PangoFont*   font,
                                                      PangoGlyph   glyph,
                                                      double       raster_scale,
                                                      bool         color_glyph,
                                                      std::string* out_error) {
    if (font == nullptr || glyph == 0) return nullptr;

    const auto bounds = ResolveTextGlyphRasterBounds(font, glyph, raster_scale, color_glyph);
    if (!bounds.has_value()) return nullptr;

    // The atlas now derives its final bitmap bounds from actual rendered coverage instead of
    // trusting font-reported ink extents as the final truth. We first raster onto a scratch
    // surface with extra slack, then crop to the alpha bounds that Cairo really produced. This
    // makes the cached glyph bitmap and the scene-space placement use the same raster contract.
    const int scratch_slack = std::max(2, static_cast<int>(std::ceil(raster_scale)) * 2);
    const int scratch_min_x_px = bounds->min_x_px - scratch_slack;
    const int scratch_min_y_px = bounds->min_y_px - scratch_slack;
    const int scratch_max_x_px = bounds->max_x_px + scratch_slack;
    const int scratch_max_y_px = bounds->max_y_px + scratch_slack;
    const int scratch_width = std::max(1, scratch_max_x_px - scratch_min_x_px + 1);
    const int scratch_height = std::max(1, scratch_max_y_px - scratch_min_y_px + 1);

    auto* surface = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, scratch_width, scratch_height);
    cairo_surface_set_device_scale(surface, raster_scale, raster_scale);
    auto* cr = cairo_create(surface);
    ApplyTextCairoRenderOptions(cr);

    cairo_set_operator(cr, CAIRO_OPERATOR_SOURCE);
    cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, 0.0);
    cairo_paint(cr);

    cairo_set_operator(cr, CAIRO_OPERATOR_OVER);
    cairo_set_source_rgba(cr, 1.0, 1.0, 1.0, 1.0);
    // Raster each cached glyph into its own local origin. The atlas builder later places that
    // bitmap onto shared pages while the page mesh positions the glyph in scene space.
    cairo_move_to(cr,
                  -static_cast<double>(scratch_min_x_px) / raster_scale,
                  -static_cast<double>(scratch_min_y_px) / raster_scale);
    DrawSingleTextGlyph(cr, font, glyph, color_glyph);

    cairo_surface_flush(surface);
    auto* data   = cairo_image_surface_get_data(surface);
    const int stride = cairo_image_surface_get_stride(surface);
    const auto coverage = ResolveTextGlyphCoverageBounds(data, scratch_width, scratch_height, stride);
    if (!coverage.has_coverage) {
        cairo_destroy(cr);
        cairo_surface_destroy(surface);
        return nullptr;
    }

    // Keep one raster pixel of slack around the actual coverage so linear sampling and blur passes
    // do not immediately sample outside the cached glyph image.
    const int coverage_gutter = 1;
    const int crop_min_x = std::max(0, coverage.min_x - coverage_gutter);
    const int crop_min_y = std::max(0, coverage.min_y - coverage_gutter);
    const int crop_max_x = std::min(scratch_width - 1, coverage.max_x + coverage_gutter);
    const int crop_max_y = std::min(scratch_height - 1, coverage.max_y + coverage_gutter);
    const int width = std::max(1, crop_max_x - crop_min_x + 1);
    const int height = std::max(1, crop_max_y - crop_min_y + 1);

    // Ordinary glyphs only need coverage; color glyphs must retain their own palette. Cairo
    // supplies premultiplied native ARGB, while the text pipeline uses straight-alpha blending.
    // Unpremultiply before packing RGBA so edge coverage is applied exactly once on the GPU.
    const size_t pixel_stride = color_glyph ? 4u : 1u;
    auto pixels = std::unique_ptr<uint8_t[]>(
        new uint8_t[static_cast<size_t>(width) * static_cast<size_t>(height) * pixel_stride]);
    for (int y = 0; y < height; y++) {
        const auto* src_row = data + stride * (crop_min_y + y);
        auto* dst_row = pixels.get() + static_cast<size_t>(y) *
                                           static_cast<size_t>(width) * pixel_stride;
        for (int x = 0; x < width; x++) {
            const auto* src = src_row + (crop_min_x + x) * 4;
            if (!color_glyph) {
                dst_row[x] = src[3];
                continue;
            }
            uint32_t argb;
            std::memcpy(&argb, src, sizeof(argb));
            const uint32_t alpha = argb >> 24;
            auto* dst = dst_row + static_cast<size_t>(x) * pixel_stride;
            for (uint32_t channel = 0; channel < 3; channel++) {
                const uint32_t premultiplied = (argb >> (16 - channel * 8)) & 0xffu;
                dst[channel] = alpha == 0 ? 0 : static_cast<uint8_t>(
                    std::min(255u, (premultiplied * 255u + alpha / 2u) / alpha));
            }
            dst[3] = static_cast<uint8_t>(alpha);
        }
    }

    cairo_destroy(cr);
    cairo_surface_destroy(surface);

    auto bitmap = std::make_shared<TextGlyphBitmap>();
    bitmap->width = width;
    bitmap->height = height;
    bitmap->origin_x_px = scratch_min_x_px + crop_min_x;
    bitmap->origin_y_px = scratch_min_y_px + crop_min_y;
    bitmap->color_glyph = color_glyph;
    bitmap->pixels = std::move(pixels);
    (void)out_error;
    return bitmap;
}

std::shared_ptr<TextGlyphBitmap> GetOrCreateTextGlyphBitmap(PangoFont*   font,
                                                            PangoGlyph   glyph,
                                                            double       raster_scale,
                                                            bool         color_glyph,
                                                            bool*        out_cache_hit,
                                                            std::string* out_error) {
    static std::mutex                                                  cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<TextGlyphBitmap>> glyph_cache;

    const auto key = MakeTextGlyphCacheKey(font, glyph, raster_scale, color_glyph);
    if (wallpaper::diagnostics::Options().trace_text_glyph) {
        LOG_INFO("SceneTextGlyphFont: key='%s' color=%s", key.c_str(),
                 color_glyph ? "true" : "false");
    }
    {
        std::scoped_lock lock(cache_mutex);
        if (const auto it = glyph_cache.find(key); it != glyph_cache.end()) {
            if (out_cache_hit != nullptr) *out_cache_hit = true;
            return it->second;
        }
    }

    auto bitmap = BuildTextGlyphBitmap(font, glyph, raster_scale, color_glyph, out_error);
    if (bitmap == nullptr) return nullptr;

    std::scoped_lock lock(cache_mutex);
    auto [it, inserted] = glyph_cache.emplace(key, bitmap);
    if (out_cache_hit != nullptr) *out_cache_hit = !inserted;
    return it->second;
}

void CopyGlyphBitmapIntoAtlas(uint8_t*                 dst_pixels,
                              int                      dst_width,
                              int                      dst_height,
                              int                      dst_x,
                              int                      dst_y,
                              const TextGlyphBitmap& source) {
    if (dst_pixels == nullptr || source.pixels == nullptr) return;
    if (source.width <= 0 || source.height <= 0) return;
    const size_t pixel_stride = source.color_glyph ? 4u : 1u;

    auto copy_pixel = [&](int dst_px, int dst_py, int src_px, int src_py) {
        if (dst_px < 0 || dst_py < 0 || dst_px >= dst_width || dst_py >= dst_height) return;
        const auto src_index =
            static_cast<size_t>(src_py) * static_cast<size_t>(source.width) +
            static_cast<size_t>(src_px);
        const auto dst_index =
            static_cast<size_t>(dst_py) * static_cast<size_t>(dst_width) +
            static_cast<size_t>(dst_px);
        std::copy_n(source.pixels.get() + src_index * pixel_stride, pixel_stride,
                    dst_pixels + dst_index * pixel_stride);
    };

    // Coverage and palette glyph interiors are contiguous rows. Clip the span once and
    // copy each row as a block instead of repeating bounds and stride work for every
    // texel. The separate gutter copies below preserve the same linear-sampling edges.
    const int source_x_begin = std::max(0, -dst_x);
    const int source_x_end = std::min(source.width, dst_width - dst_x);
    const int source_y_begin = std::max(0, -dst_y);
    const int source_y_end = std::min(source.height, dst_height - dst_y);
    if (source_x_begin < source_x_end) {
        const size_t row_bytes = static_cast<size_t>(source_x_end - source_x_begin) * pixel_stride;
        for (int y = source_y_begin; y < source_y_end; y++) {
            const size_t src_index = static_cast<size_t>(y) * source.width + source_x_begin;
            const size_t dst_index = static_cast<size_t>(dst_y + y) * dst_width +
                                     static_cast<size_t>(dst_x + source_x_begin);
            std::copy_n(source.pixels.get() + src_index * pixel_stride, row_bytes,
                        dst_pixels + dst_index * pixel_stride);
        }
    }

    // Duplicate the edge pixels around each packed glyph. The atlas still uses linear sampling via
    // `genericimage4`, so this one-pixel gutter prevents neighboring transparent texels from
    // bleeding into glyph edges when the text is scaled or blurred by image effects.
    for (int x = 0; x < source.width; x++) {
        copy_pixel(dst_x + x, dst_y - 1, x, 0);
        copy_pixel(dst_x + x, dst_y + source.height, x, source.height - 1);
    }
    for (int y = 0; y < source.height; y++) {
        copy_pixel(dst_x - 1, dst_y + y, 0, y);
        copy_pixel(dst_x + source.width, dst_y + y, source.width - 1, y);
    }
    copy_pixel(dst_x - 1, dst_y - 1, 0, 0);
    copy_pixel(dst_x + source.width, dst_y - 1, source.width - 1, 0);
    copy_pixel(dst_x - 1, dst_y + source.height, 0, source.height - 1);
    copy_pixel(dst_x + source.width,
               dst_y + source.height,
               source.width - 1,
               source.height - 1);
}

std::optional<TextGlyphAtlasBuildResult> BuildTextGlyphAtlas(
    PangoLayout*          layout,
    const std::string&    texture_key,
    double                raster_scale,
    const TextSurfaceCrop& crop,
    int                   draw_x,
    int                   draw_y,
    std::string*          out_error) {
    if (layout == nullptr) return TextGlyphAtlasBuildResult {};

    std::vector<TextGlyphOccurrence> occurrences;
    std::unordered_map<std::string, std::shared_ptr<TextGlyphBitmap>> unique_bitmaps;
    size_t cache_hits = 0;
    size_t cache_misses = 0;

    auto* iter = pango_layout_get_iter(layout);
    if (iter == nullptr) return TextGlyphAtlasBuildResult {};

    do {
        PangoLayoutRun* run = pango_layout_iter_get_run_readonly(iter);
        if (run == nullptr || run->glyphs == nullptr || run->glyphs->num_glyphs <= 0 ||
            run->item == nullptr || run->item->analysis.font == nullptr) {
            continue;
        }

        PangoRectangle run_logical_rect {};
        pango_layout_iter_get_run_extents(iter, nullptr, &run_logical_rect);
        const double run_x =
            static_cast<double>(run_logical_rect.x) / static_cast<double>(PANGO_SCALE);
        const double baseline =
            static_cast<double>(pango_layout_iter_get_baseline(iter)) /
            static_cast<double>(PANGO_SCALE);

        int glyph_advance_units = 0;
        for (int glyph_index = 0; glyph_index < run->glyphs->num_glyphs; glyph_index++) {
            const auto& glyph_info = run->glyphs->glyphs[glyph_index];
            const auto glyph = glyph_info.glyph;
            if (glyph == 0) {
                glyph_advance_units += glyph_info.geometry.width;
                continue;
            }

            bool cache_hit = false;
            const auto bitmap = GetOrCreateTextGlyphBitmap(
                run->item->analysis.font, glyph, raster_scale, glyph_info.attr.is_color,
                &cache_hit, out_error);
            if (bitmap == nullptr) {
                glyph_advance_units += glyph_info.geometry.width;
                continue;
            }

            const double glyph_origin_x =
                static_cast<double>(draw_x) + run_x +
                static_cast<double>(glyph_advance_units + glyph_info.geometry.x_offset) /
                    static_cast<double>(PANGO_SCALE);
            const double glyph_origin_y =
                static_cast<double>(draw_y) + baseline -
                static_cast<double>(glyph_info.geometry.y_offset) /
                    static_cast<double>(PANGO_SCALE);
            // Preserve the layout engine's subpixel glyph origins all the way into the generated
            // source quads. The first atlas implementation rounded every glyph occurrence to an
            // integer source pixel independently, which let tiny spacing errors accumulate across
            // long strings such as `T U E S D A Y` and `21 APR 2026`. Those per-glyph rounding
            // losses do not show up as a dramatic total-size mismatch in the log, but they do make
            // certain fonts and spaced-out workshop layouts look visibly narrower than Wallpaper
            // Engine's original one-shot raster path. Keeping floating-point source positions here
            // matches the original layout contract much more closely while the atlas bitmaps
            // themselves remain integer-aligned inside their pages.
            const float rect_x =
                static_cast<float>(glyph_origin_x * raster_scale +
                                   static_cast<double>(bitmap->origin_x_px - crop.x));
            const float rect_y =
                static_cast<float>(glyph_origin_y * raster_scale +
                                   static_cast<double>(bitmap->origin_y_px - crop.y));

            if (cache_hit) {
                cache_hits++;
            } else {
                cache_misses++;
            }
            const auto cache_key = MakeTextGlyphCacheKey(
                run->item->analysis.font, glyph, raster_scale, glyph_info.attr.is_color);
            unique_bitmaps.emplace(cache_key, bitmap);
            occurrences.push_back(TextGlyphOccurrence {
                .cache_key = cache_key,
                .glyph_index = glyph,
                .cache_hit = cache_hit,
                .origin_x_px = bitmap->origin_x_px,
                .origin_y_px = bitmap->origin_y_px,
                .x = rect_x,
                .y = rect_y,
                .width = bitmap->width,
                .height = bitmap->height,
            });
            glyph_advance_units += glyph_info.geometry.width;
        }
    } while (pango_layout_iter_next_run(iter));
    pango_layout_iter_free(iter);

    TextGlyphAtlasBuildResult result;
    result.unique_glyph_count = unique_bitmaps.size();
    result.glyph_instance_count = occurrences.size();
    result.cache_hit_count = cache_hits;
    result.cache_miss_count = cache_misses;

    if (unique_bitmaps.empty()) {
        auto placeholder = CreateSceneScriptSolidImage(texture_key + "__glyph_page_0",
                                                       { 0, 0, 0, 0 });
        result.pages.push_back(TextRasterLayoutResult::GlyphPage {
            .image = placeholder,
            .source_size = { 1.0f, 1.0f },
        });
        return result;
    }

    struct AtlasPageBuffer {
        int                        width { 0 };
        int                        height { 0 };
        int                        cursor_x { kTextGlyphAtlasPadding };
        int                        cursor_y { kTextGlyphAtlasPadding };
        int                        row_height { 0 };
        int                        used_width { 0 };
        int                        used_height { 0 };
        bool                       color_glyph { false };
        std::unique_ptr<uint8_t[]> pixels;
    };

    const int max_bitmap_width =
        std::max_element(unique_bitmaps.begin(),
                         unique_bitmaps.end(),
                         [](const auto& lhs, const auto& rhs) {
                             return lhs.second->width < rhs.second->width;
                         })
            ->second->width +
        kTextGlyphAtlasPadding * 2;
    const int target_page_width = std::clamp(max_bitmap_width, 64, kTextGlyphAtlasMaxExtent);

    std::unordered_map<std::string, PackedTextGlyphEntry> packed_entries;
    std::vector<AtlasPageBuffer> atlas_pages;

    auto begin_page = [&](bool color_glyph) -> size_t {
        AtlasPageBuffer page;
        page.width = target_page_width;
        page.height = kTextGlyphAtlasMaxExtent;
        page.color_glyph = color_glyph;
        const size_t bytes = static_cast<size_t>(page.width) *
                             static_cast<size_t>(page.height) * (color_glyph ? 4u : 1u);
        page.pixels = std::make_unique<uint8_t[]>(bytes);
        atlas_pages.push_back(std::move(page));
        return atlas_pages.size() - 1;
    };

    // Keep coverage and palette pages separate within the same layout. Each draw can then
    // select one sampling contract without inflating ordinary text's R8 storage or tinting
    // color glyphs. Store indices because growing the page vector invalidates pointers.
    std::array<std::optional<size_t>, 2> current_pages;
    for (const auto& [cache_key, bitmap] : unique_bitmaps) {
        const int padded_width = bitmap->width + kTextGlyphAtlasPadding * 2;
        const int padded_height = bitmap->height + kTextGlyphAtlasPadding * 2;
        if (padded_width > kTextGlyphAtlasMaxExtent || padded_height > kTextGlyphAtlasMaxExtent) {
            if (out_error != nullptr) {
                *out_error = "text glyph atlas entry exceeds maximum extent";
            }
            return std::nullopt;
        }

        auto& page_index = current_pages[bitmap->color_glyph ? 1u : 0u];
        if (!page_index.has_value()) page_index = begin_page(bitmap->color_glyph);
        auto* current_page = &atlas_pages[*page_index];
        if (current_page->cursor_x + padded_width > current_page->width) {
            current_page->cursor_x = kTextGlyphAtlasPadding;
            current_page->cursor_y += current_page->row_height;
            current_page->row_height = 0;
        }
        if (current_page->cursor_y + padded_height > current_page->height) {
            page_index = begin_page(bitmap->color_glyph);
            current_page = &atlas_pages[*page_index];
        }

        const int atlas_x = current_page->cursor_x + kTextGlyphAtlasPadding;
        const int atlas_y = current_page->cursor_y + kTextGlyphAtlasPadding;
        CopyGlyphBitmapIntoAtlas(current_page->pixels.get(),
                                 current_page->width,
                                 current_page->height,
                                 atlas_x,
                                 atlas_y,
                                 *bitmap);

        packed_entries.emplace(cache_key,
                               PackedTextGlyphEntry {
                                   .page_index =
                                       static_cast<uint32_t>(*page_index),
                                   .x = atlas_x,
                                   .y = atlas_y,
                                   .width = bitmap->width,
                                   .height = bitmap->height,
                               });

        current_page->cursor_x += padded_width;
        current_page->row_height = std::max(current_page->row_height, padded_height);
        current_page->used_width =
            std::max(current_page->used_width, atlas_x + bitmap->width + kTextGlyphAtlasPadding);
        current_page->used_height =
            std::max(current_page->used_height, atlas_y + bitmap->height + kTextGlyphAtlasPadding);
    }

    for (size_t page_index = 0; page_index < atlas_pages.size(); page_index++) {
        auto& page = atlas_pages[page_index];
        const int image_width = std::max(1, page.used_width);
        const int image_height = std::max(1, page.used_height);
        const size_t pixel_stride = page.color_glyph ? 4u : 1u;
        auto trimmed_pixels = std::unique_ptr<uint8_t[]>(
            new uint8_t[static_cast<size_t>(image_width) * static_cast<size_t>(image_height) *
                        pixel_stride]);
        for (int y = 0; y < image_height; y++) {
            std::copy_n(page.pixels.get() +
                            static_cast<size_t>(y) * static_cast<size_t>(page.width) * pixel_stride,
                        static_cast<size_t>(image_width) * pixel_stride,
                        trimmed_pixels.get() +
                            static_cast<size_t>(y) * static_cast<size_t>(image_width) * pixel_stride);
        }
        result.pages.push_back(TextRasterLayoutResult::GlyphPage {
            .image = BuildImageFromGlyphPixels(texture_key + "__glyph_page_" +
                                                      std::to_string(page_index),
                                                  image_width,
                                                  image_height,
                                                  std::move(trimmed_pixels), page.color_glyph),
            .source_size = {
                static_cast<float>(image_width),
                static_cast<float>(image_height),
            },
        });
    }

    for (const auto& occurrence : occurrences) {
        const auto packed_it = packed_entries.find(occurrence.cache_key);
        if (packed_it == packed_entries.end()) continue;

        result.quads.push_back(TextRasterLayoutResult::GlyphQuad {
            .page_index = packed_it->second.page_index,
            .source_rect = {
                static_cast<float>(occurrence.x),
                static_cast<float>(occurrence.y),
                static_cast<float>(occurrence.width),
                static_cast<float>(occurrence.height),
            },
            .atlas_rect = {
                static_cast<float>(packed_it->second.x),
                static_cast<float>(packed_it->second.y),
                static_cast<float>(packed_it->second.width),
                static_cast<float>(packed_it->second.height),
            },
        });
    }

    return result;
}

bool GenerateTextLayoutImage(fs::VFS& vfs, wpscene::WPTextObject& object,
                             const TextLayerRenderContract& render_contract,
                             const std::string& texture_key, double render_scale,
                             TextRasterLayoutResult* out_image, std::string* out_error) {
    if (out_image == nullptr) return false;

    PangoFontMap* font_map = nullptr;
    const auto  font_family      = ResolveFontFamily(vfs, object.font, font_map).value_or("Sans");
    const auto  authored_padding = ResolveTextLayoutPadding(object, render_contract);
    (void)render_scale;
    const float raster_density = ResolveTextRasterDensityFactor(object, render_contract);
    const double backing_density =
        std::max(static_cast<double>(kMinTextVisualScaleFactor),
                 static_cast<double>(raster_density));
    const double raster_scale = backing_density;
    const double display_scale = 1.0 / backing_density;

    // pointsize is converted once, linearly, into authored text geometry. Object scale remains
    // on SceneNode and scene projection remains on SceneCamera. Neither desktop density nor
    // object scale may feed back into the point-size conversion or the letter box.
    auto scale_display_metric_to_layout_pixels = [&](double value, int minimum) {
        if (value <= 0.0) return minimum;
        return std::max(minimum, static_cast<int>(std::lround(value)));
    };
    std::array<int32_t, 4> padding {
        scale_display_metric_to_layout_pixels(static_cast<double>(authored_padding[0]),
                                              authored_padding[0] > 0 ? 1 : 0),
        scale_display_metric_to_layout_pixels(static_cast<double>(authored_padding[1]),
                                              authored_padding[1] > 0 ? 1 : 0),
        scale_display_metric_to_layout_pixels(static_cast<double>(authored_padding[2]),
                                              authored_padding[2] > 0 ? 1 : 0),
        scale_display_metric_to_layout_pixels(static_cast<double>(authored_padding[3]),
                                              authored_padding[3] > 0 ? 1 : 0),
    };
    const int padding_horizontal = TextPaddingHorizontal(padding);
    const int padding_vertical   = TextPaddingVertical(padding);

    auto* measure_surface = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 4, 4);
    auto* measure_cr      = cairo_create(measure_surface);
    auto* measure_layout  = CreateTextLayout(measure_cr, font_map);
    auto* desc            = pango_font_description_new();
    ApplyTextFontRenderOptions(measure_cr, measure_layout);
    ApplyTextResolution(measure_layout);

    pango_font_description_set_family(desc, font_family.c_str());
    const double effective_point_size =
        std::max(1.0, static_cast<double>(object.pointsize) * kTextPointSizeToAuthoringUnits);
    ApplyWallpaperEngineTextSize(desc, effective_point_size);
    pango_layout_set_font_description(measure_layout, desc);

    const int requested_max_width =
        scale_display_metric_to_layout_pixels(static_cast<double>(object.maxwidth), 0);
    const int measure_width =
        object.limitwidth ? std::max(0, requested_max_width - padding_horizontal) : -1;
    ConfigureLayout(measure_layout, object, measure_width);

    int            layout_width  = 0;
    int            layout_height = 0;
    PangoRectangle ink_rect {};
    PangoRectangle logical_rect {};
    pango_layout_get_pixel_size(measure_layout, &layout_width, &layout_height);
    pango_layout_get_pixel_extents(measure_layout, &ink_rect, &logical_rect);
    const int            ink_overhang_left     = std::max(-ink_rect.x, 0);
    const int            ink_overhang_top      = std::max(-ink_rect.y, 0);
    const int ink_overhang_right  = std::max((ink_rect.x + ink_rect.width) - layout_width, 0);
    const int ink_overhang_bottom = std::max((ink_rect.y + ink_rect.height) - layout_height, 0);
    const int bounds_width  = std::max(layout_width + ink_overhang_left + ink_overhang_right, 1);
    const int bounds_height = std::max(layout_height + ink_overhang_top + ink_overhang_bottom, 1);
    // The text card is derived from the completed layout bounds plus effect padding. Authored
    // `size` is not a minimum card extent, and `maxwidth` constrains line breaking rather than
    // allocating unused space around a short paragraph. Recompute both dimensions on every
    // layout so shortening scripted text also shrinks its card and destination render target.
    const int width  = std::max(bounds_width + padding_horizontal, 1);
    const int height = std::max(bounds_height + padding_vertical, 1);
    object.size = { static_cast<float>(width), static_cast<float>(height) };
    const int raster_width =
        std::max(1, static_cast<int>(std::lround(static_cast<double>(width) * raster_scale)));
    const int raster_height =
        std::max(1, static_cast<int>(std::lround(static_cast<double>(height) * raster_scale)));

    g_object_unref(measure_layout);
    pango_font_description_free(desc);
    cairo_destroy(measure_cr);
    cairo_surface_destroy(measure_surface);

    auto* surface = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, 4, 4);
    auto* cr        = cairo_create(surface);
    auto* layout    = CreateTextLayout(cr, font_map);
    auto* draw_desc = pango_font_description_new();
    ApplyTextFontRenderOptions(cr, layout);
    ApplyTextResolution(layout);
    pango_font_description_set_family(draw_desc, font_family.c_str());
    ApplyWallpaperEngineTextSize(draw_desc, effective_point_size);
    pango_layout_set_font_description(layout, draw_desc);

    // Reuse the shaping constraint, not the resulting card width: ink overhang and padding
    // belong to the card and must not trigger a second, different set of line breaks.
    ConfigureLayout(layout, object, measure_width);
    pango_layout_get_pixel_size(layout, &layout_width, &layout_height);
    pango_layout_get_pixel_extents(layout, &ink_rect, &logical_rect);
    const int            draw_overhang_left = std::max(-ink_rect.x, 0);
    const int            draw_overhang_top  = std::max(-ink_rect.y, 0);
    const int draw_overhang_right  = std::max((ink_rect.x + ink_rect.width) - layout_width, 0);
    const int draw_overhang_bottom = std::max((ink_rect.y + ink_rect.height) - layout_height, 0);
    const int draw_bounds_width =
        std::max(layout_width + draw_overhang_left + draw_overhang_right, 1);
    const int draw_bounds_height =
        std::max(layout_height + draw_overhang_top + draw_overhang_bottom, 1);

    auto clamp_int = [](int value, int low, int high) {
        return std::min(std::max(value, low), high);
    };

    int draw_x = padding[3] + draw_overhang_left;
    int draw_y = padding[0] + draw_overhang_top;
    if (! object.limitwidth) {
        const int min_draw_x = draw_overhang_left;
        const int max_draw_x = std::max(min_draw_x, width - draw_bounds_width + draw_overhang_left);
        int       preferred_draw_x = padding[3] + draw_overhang_left;
        if (object.horizontalalign == "center") {
            preferred_draw_x = (width - draw_bounds_width) / 2 + draw_overhang_left;
        } else if (object.horizontalalign == "right") {
            preferred_draw_x = width - padding[1] - draw_bounds_width + draw_overhang_left;
        }
        draw_x = clamp_int(preferred_draw_x, min_draw_x, max_draw_x);
    }
    {
        const int min_draw_y = draw_overhang_top;
        const int max_draw_y =
            std::max(min_draw_y, height - draw_bounds_height + draw_overhang_top);
        int preferred_draw_y = padding[0] + draw_overhang_top;
        if (object.verticalalign == "center") {
            preferred_draw_y = (height - draw_bounds_height) / 2 + draw_overhang_top;
        } else if (object.verticalalign == "bottom") {
            preferred_draw_y = height - padding[2] - draw_bounds_height + draw_overhang_top;
        }
        draw_y = clamp_int(preferred_draw_y, min_draw_y, max_draw_y);
    }

    const auto crop = ResolveTextSurfaceCrop(
        object,
        render_contract,
        raster_width,
        raster_height,
        raster_scale,
        draw_x,
        draw_y,
        ink_rect,
        MaxTextPaddingEdge(padding));
    const std::array<float, 2> full_display_size {
        static_cast<float>(static_cast<double>(raster_width) * static_cast<double>(display_scale)),
        static_cast<float>(static_cast<double>(raster_height) * static_cast<double>(display_scale)),
    };

    auto atlas_result = BuildTextGlyphAtlas(
        layout, texture_key, raster_scale, crop, draw_x, draw_y, out_error);
    if (!atlas_result.has_value()) {
        if (out_error != nullptr && out_error->empty()) {
            *out_error = "failed to build glyph atlas pages";
        }
        g_object_unref(layout);
        pango_font_description_free(draw_desc);
        cairo_destroy(cr);
        cairo_surface_destroy(surface);
        return false;
    }

    float visible_source_x = static_cast<float>(crop.x);
    float visible_source_y = static_cast<float>(crop.y);
    float visible_source_width = static_cast<float>(crop.width);
    float visible_source_height = static_cast<float>(crop.height);
    const bool normalized_direct_text =
        TextLayerUsesTightTransparentGlyphBounds(object, render_contract);
    if (normalized_direct_text) {
        const auto glyph_bounds = ResolveGlyphQuadSourceBounds(atlas_result->quads);
        if (glyph_bounds.valid) {
            NormalizeGlyphQuadSourceBounds(atlas_result->quads, glyph_bounds);
            visible_source_x += glyph_bounds.min_x;
            visible_source_y += glyph_bounds.min_y;
            visible_source_width = std::max(1.0f, glyph_bounds.max_x - glyph_bounds.min_x);
            visible_source_height = std::max(1.0f, glyph_bounds.max_y - glyph_bounds.min_y);
        }
    }

    const std::array<float, 2> cropped_display_size {
        static_cast<float>(static_cast<double>(visible_source_width) *
                           static_cast<double>(display_scale)),
        static_cast<float>(static_cast<double>(visible_source_height) *
                           static_cast<double>(display_scale)),
    };
    const auto scene_alignment = ResolveTextLayerSceneAlignment(object);
    const auto display_offset =
        ComputeCroppedDisplayOffset(scene_alignment,
                                    full_display_size,
                                    visible_source_x * static_cast<float>(display_scale),
                                    visible_source_y * static_cast<float>(display_scale),
                                    cropped_display_size[0],
                                    cropped_display_size[1]);
    const auto glyph_offset =
        ComputeCroppedContentCenter(full_display_size,
                                    visible_source_x * static_cast<float>(display_scale),
                                    visible_source_y * static_cast<float>(display_scale),
                                    cropped_display_size[0],
                                    cropped_display_size[1]);
    out_image->logical_size = full_display_size;
    out_image->alignment_width = static_cast<float>(bounds_width);
    out_image->logical_source_size = {
        static_cast<float>(raster_width),
        static_cast<float>(raster_height),
    };
    out_image->glyph_display_size = cropped_display_size;
    out_image->glyph_source_size  = {
        visible_source_width,
        visible_source_height,
    };
    out_image->glyph_source_crop = {
        visible_source_x,
        visible_source_y,
        visible_source_width,
        visible_source_height,
    };
    out_image->glyph_offset   = glyph_offset;
    out_image->display_offset = display_offset;
    out_image->point_size_authoring_units = static_cast<float>(effective_point_size);
    out_image->backing_density = static_cast<float>(backing_density);
    out_image->glyph_pages = atlas_result->pages;
    out_image->glyph_quads = atlas_result->quads;

    g_object_unref(layout);
    pango_font_description_free(draw_desc);
    cairo_destroy(cr);
    cairo_surface_destroy(surface);
    return true;
}

Eigen::Vector3f AlignmentOffset(std::string_view alignment, std::array<float, 2> size) {
    const float half_width  = size[0] * 0.5f;
    const float half_height = size[1] * 0.5f;
    const auto  contains    = [&](std::string_view value) {
        return alignment.find(value) != std::string_view::npos;
    };

    Eigen::Vector3f offset { 0.0f, 0.0f, 0.0f };
    if (contains("top")) offset.y() -= half_height;
    if (contains("left")) offset.x() += half_width;
    if (contains("right")) offset.x() -= half_width;
    if (contains("bottom")) offset.y() += half_height;
    return offset;
}

std::array<float, 2> ResolveTextPlacementDisplaySize(const TextLayerRuntimeState& state) {
    if (state.primitive != nullptr) {
        const auto& layout = state.primitive->layout;
        // Horizontal placement follows the shaped width rather than the padded background or
        // effect card. Keeping that metric in the canonical layout also makes a relayout update
        // the node anchor when its shaped width changes without changing its padded card size.
        // Vertical placement is a separate layout metric and does not consume this width.
        return { layout.alignment_width, layout.logical_size[1] };
    }
    return state.object.size;
}

std::array<float, 2> ResolveTextLayerVisibleLocalCenter(const TextLayerRuntimeState& state) {
    if (state.primitive == nullptr || state.object.opaquebackground ||
        state.render_contract.RequiresBridge()) {
        return { 0.0f, 0.0f };
    }
    return ResolveTextCropLocalCenter(state.object,
                                      state.render_contract,
                                      state.object.origin,
                                      state.primitive->layout.glyph_offset);
}

Eigen::Vector3f ResolveTextPlacementLocalOffset(std::string_view     alignment,
                                                std::array<float, 2> placement_size) {
    // Text placement is anchored to the authored logical text box. Cropping can shrink the glyph
    // texture and move the visible quad inside that box, but it must not change the meaning of
    // `origin`, `anchor`, or top/left/right/bottom alignment.
    return AlignmentOffset(alignment, placement_size);
}

Eigen::Vector3f ResolveTextLayerPlacementLocalOffset(const TextLayerRuntimeState& state,
                                                     std::string_view             alignment) {
    // Text alignment is already applied within the private glyph surface. The
    // path places that surface in scene units, independent of its pixel width.
    if (state.render_contract.uses_path_deformation_bridge) return Eigen::Vector3f::Zero();
    return ResolveTextPlacementLocalOffset(alignment, ResolveTextPlacementDisplaySize(state));
}

Eigen::Affine3f BuildTextPlacementLocalTransform(const wpscene::WPTextObject& object,
                                                 const Eigen::Vector3f&       origin,
                                                 const Eigen::Vector3f&       local_offset) {
    // Mirror SceneNode::GetLocalTrans() exactly for candidate screen-anchor bounds. Using the same
    // transform order here keeps collision/snapping math aligned with the actual draw transform while
    // avoiding temporary SceneNode mutation during the placement solve.
    Eigen::Affine3f transform = Eigen::Affine3f::Identity();
    transform.prescale(Eigen::Vector3f { object.scale[0], object.scale[1], object.scale[2] });
    transform.prerotate(Eigen::AngleAxisf(object.angles[0], Eigen::Vector3f::UnitX()));
    transform.prerotate(Eigen::AngleAxisf(object.angles[1], Eigen::Vector3f::UnitY()));
    transform.prerotate(Eigen::AngleAxisf(object.angles[2], Eigen::Vector3f::UnitZ()));
    transform.pretranslate(origin);
    transform.translate(local_offset);
    return transform;
}

bool NearlyEqual(const Eigen::Vector3f& lhs, const Eigen::Vector3f& rhs) {
    return (lhs - rhs).squaredNorm() <= 0.000001f;
}

bool TextMetricChanged(std::array<float, 2> lhs, std::array<float, 2> rhs) {
    return std::abs(lhs[0] - rhs[0]) > 0.001f || std::abs(lhs[1] - rhs[1]) > 0.001f;
}

void ApplyTextLayerNodeAlignmentOffset(SceneNode* node, const TextLayerRuntimeState& state) {
    if (node == nullptr) return;
    node->SetAlignmentOffset(
        ResolveTextLayerPlacementLocalOffset(state, ResolveTextLayerSceneAlignment(state.object)));
}

void RebuildTextMesh(SceneMesh* mesh, std::array<float, 2> size,
                     std::array<float, 2> local_center = { 0.0f, 0.0f }) {
    if (mesh == nullptr) return;

    SceneMesh   rebuilt(mesh->Dynamic());
    const float left   = local_center[0] - (size[0] / 2.0f);
    const float right  = local_center[0] + (size[0] / 2.0f);
    const float bottom = local_center[1] - (size[1] / 2.0f);
    const float top    = local_center[1] + (size[1] / 2.0f);

    const std::array pos = {
        left, top, 0.0f, left, bottom, 0.0f, right, top, 0.0f, right, bottom, 0.0f,
    };
    const std::array texcoord { 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 1.0f };

    SceneVertexArray vertex(
        std::vector<SceneVertexArray::SceneVertexAttribute> {
            { std::string(WE_IN_POSITION), VertexType::FLOAT3 },
            { std::string(WE_IN_TEXCOORD), VertexType::FLOAT2 },
        },
        4);
    vertex.SetVertex(WE_IN_POSITION, pos);
    vertex.SetVertex(WE_IN_TEXCOORD, texcoord);
    rebuilt.AddVertexArray(std::move(vertex));
    mesh->ChangeMeshDataFrom(rebuilt);
    mesh->SetDirty();
}

std::array<float, 2> ResolveTextVisibleLocalCenter(const SceneTextPrimitive& primitive) {
    if (primitive.object.opaquebackground || primitive.render_contract.RequiresBridge()) {
        return { 0.0f, 0.0f };
    }
    return ResolveTextCropLocalCenter(primitive.object,
                                      primitive.render_contract,
                                      primitive.object.origin,
                                      primitive.layout.glyph_offset);
}

std::array<float, 2> ResolveTextGlyphPageLocalOffset(const SceneTextPrimitive& primitive) {
    if (primitive.object.opaquebackground || primitive.render_contract.RequiresBridge()) {
        // Bridge cameras retain the logical text box. Glyph atlas quads therefore keep the measured
        // crop-center offset inside that box instead of being recentered as though the crop were the
        // complete source image.
        return primitive.layout.glyph_offset;
    }
    return ResolveTextVisibleLocalCenter(primitive);
}

bool IsCameraLinkedFromScene(const Scene& scene, std::string_view camera_name) {
    return std::any_of(
        scene.linkedCameras.begin(), scene.linkedCameras.end(), [camera_name](const auto& entry) {
            const auto& linked = entry.second;
            return std::find(linked.begin(), linked.end(), camera_name) != linked.end();
        });
}

bool TextLayerNeedsBridgeResidency(const Scene& scene, int32_t layer_id) {
    return scene.IsLayerVisible(layer_id) ||
           scene.IsLayerOffscreenDependencySource(layer_id);
}

// Resource setup runs after reshaping or a first/last-child callback. Per-frame and
// transform-only callers pass false and only enter when the shaped pixel extent changed.
bool UpdateTextLayerBridgeBackingInternal(Scene& scene,
                                          int32_t layer_id,
                                          TextLayerRuntimeState& state,
                                          bool resource_setup) {
    if (state.primitive == nullptr || !state.render_contract.RequiresBridge()) {
        return false;
    }

    auto& bridge = state.primitive->bridge;
    const auto display_size = ResolveVisibleTextDisplaySize(state);
    if (!std::isfinite(display_size[0]) || !std::isfinite(display_size[1])) return false;

    // A setup callback uses the existing layout, including for a hidden owner. Visibility gates
    // the per-frame maintenance caller, not this CPU resource operation. The scene camera and
    // output resolution do not determine this extent.
    const auto pixel_extent = ResolveTextDestinationExtent(display_size);
    const std::array<uint32_t, 2> next_backing_extent {
        static_cast<uint32_t>(pixel_extent[0]),
        static_cast<uint32_t>(pixel_extent[1]),
    };
    const bool extent_changed = next_backing_extent != bridge.bridge_backing_extent;
    if (!resource_setup && !extent_changed) return false;
    const std::array<uint32_t, 2> previous_extent = bridge.bridge_backing_extent;
    bridge.bridge_backing_extent                  = next_backing_extent;

    auto& effect_layer = *scene.FindImageEffectLayer(layer_id);
    // Setup reselects destinations even when reshaping preserves their extent. An earlier
    // reparent may have changed the selected ancestor, so use the current owner rather than the
    // text object's parsed parent snapshot. A private slot zero is recreated under its stable
    // owner name at this same boundary.
    const std::array<std::string, 2> previous_names { bridge.pingpong_a, bridge.pingpong_b };
    auto target = scene.renderTargets.at(previous_names[0]);
    target.width = target.mapWidth = static_cast<int32_t>(next_backing_extent[0]);
    target.height = target.mapHeight = static_cast<int32_t>(next_backing_extent[1]);
    target.reference_extent = { target.width, target.height };
    const auto& render_contract = state.render_contract;
    const auto next_names = ResolveSceneDestinationRenderTargets(
        scene, layer_id, effect_layer.Owner().ParentId(),
        render_contract.uses_private_dependency_bridge ||
            render_contract.uses_shader_color_blend_bridge,
        target);
    effect_layer.SetDestinationTargets(next_names[0], next_names[1]);
    bridge.pingpong_a = next_names[0];
    bridge.pingpong_b = next_names[1];
    // Shared named FBOs also rerun setup when this text's own extent is unchanged: another owner
    // may have resized the same resource in between.
    const bool any_target_resized = effect_layer.ResizeEffectRenderTargets(
        scene, { static_cast<float>(next_backing_extent[0]),
                 static_cast<float>(next_backing_extent[1]) });
    const bool destination_changed = extent_changed || previous_names != next_names;
    // A private text source with no effect steps writes and publishes slot zero.
    // Its unused scratch slot is named by extent, so it can change on each clock
    // tick without changing a single pass input or output. Still retire both old
    // allocations and refresh every reader of the new private image.
    const bool stable_private_source = render_contract.uses_private_dependency_bridge &&
        !render_contract.uses_shader_color_blend_bridge && effect_layer.EffectCount() == 0 &&
        previous_names[0] == next_names[0];
    if (destination_changed && !stable_private_source) scene.MarkRenderGraphTopologyDirty();
    LOG_INFO("SceneTextDestinationIntern: layer=%d name='%s' destination='%s' partner='%s' "
                 "previous-target='%s' previous=[%u %u] extent=[%u %u] parent=%d setup=%s",
                 layer_id,
                 state.object.name.c_str(),
                 bridge.pingpong_a.c_str(),
                 bridge.pingpong_b.c_str(),
                 previous_names[0].c_str(),
                 previous_extent[0],
                 previous_extent[1],
                 next_backing_extent[0],
                 next_backing_extent[1],
                 effect_layer.Owner().ParentId(),
                 resource_setup ? "true" : "false");
    return destination_changed || any_target_resized;
}

std::string ResolveTextContentAlignment(const wpscene::WPTextObject& object) {
    std::string alignment;
    if (object.verticalalign == "top") alignment += "top";
    if (object.verticalalign == "bottom") alignment += "bottom";
    if (object.horizontalalign == "left") alignment += "left";
    if (object.horizontalalign == "right") alignment += "right";
    return alignment;
}

struct ScreenAnchorFrame {
    double view_left { 0.0 };
    double view_right { 0.0 };
    double view_bottom { 0.0 };
    double view_top { 0.0 };
    double scene_left { 0.0 };
    double scene_right { 0.0 };
    double scene_bottom { 0.0 };
    double scene_top { 0.0 };
    double scene_center_x { 0.0 };
    double scene_center_y { 0.0 };
    double view_center_x { 0.0 };
    double view_center_y { 0.0 };
};

std::optional<ScreenAnchorFrame> ResolveScreenAnchorFrame(const Scene& scene) {
    const auto* camera = scene.activeCamera;
    if (camera == nullptr || camera->IsPerspective() || scene.ortho[0] <= 0 || scene.ortho[1] <= 0) {
        return std::nullopt;
    }

    const auto camera_position = camera->GetPosition();
    ScreenAnchorFrame frame;
    frame.view_left = camera_position.x() - camera->Width() * 0.5;
    frame.view_right = camera_position.x() + camera->Width() * 0.5;
    frame.view_bottom = camera_position.y() - camera->Height() * 0.5;
    frame.view_top = camera_position.y() + camera->Height() * 0.5;
    frame.scene_left = 0.0;
    frame.scene_right = static_cast<double>(scene.ortho[0]);
    frame.scene_bottom = 0.0;
    frame.scene_top = static_cast<double>(scene.ortho[1]);
    frame.scene_center_x = frame.scene_right * 0.5;
    frame.scene_center_y = frame.scene_top * 0.5;
    frame.view_center_x = (frame.view_left + frame.view_right) * 0.5;
    frame.view_center_y = (frame.view_bottom + frame.view_top) * 0.5;
    return frame;
}

std::array<float, 3> ResolveScreenAnchoredTextOrigin(const ScreenAnchorFrame& frame,
                                                     const wpscene::WPTextObject& object) {
    std::array<float, 3> origin = object.origin;
    const std::string_view anchor = object.anchor;
    // Wallpaper Engine's text `anchor` is a screen-anchor contract, not just a local glyph-box
    // alignment hint. When fill mode narrows or widens the active orthographic camera, authored
    // edge coordinates must follow the visible camera edge; otherwise right/top anchored UI text
    // can be clipped even though the scene.json coordinates are valid.
    if (TextAnchorContains(anchor, "left")) {
        origin[0] += static_cast<float>(frame.view_left - frame.scene_left);
    } else if (TextAnchorContains(anchor, "right")) {
        origin[0] += static_cast<float>(frame.view_right - frame.scene_right);
    } else {
        origin[0] += static_cast<float>(frame.view_center_x - frame.scene_center_x);
    }

    if (TextAnchorContains(anchor, "bottom")) {
        origin[1] += static_cast<float>(frame.view_bottom - frame.scene_bottom);
    } else if (TextAnchorContains(anchor, "top")) {
        origin[1] += static_cast<float>(frame.view_top - frame.scene_top);
    } else {
        origin[1] += static_cast<float>(frame.view_center_y - frame.scene_center_y);
    }

    return origin;
}

struct ScreenAnchoredTextBounds {
    float left { 0.0f };
    float right { 0.0f };
    float bottom { 0.0f };
    float top { 0.0f };
};

struct ScreenAnchoredTextPlacement {
    int32_t                layer_id { 0 };
    TextLayerRuntimeState* state { nullptr };
    SceneNode*             node { nullptr };
    Eigen::Vector3f        translation { 0.0f, 0.0f, 0.0f };
    ScreenAnchoredTextBounds bounds;
};

ScreenAnchoredTextBounds ResolveScreenAnchoredTextBounds(const TextLayerRuntimeState& state,
                                                         const Eigen::Vector3f& translation) {
    const auto visible_display_size = ResolveVisibleTextDisplaySize(state);
    const auto visible_local_center = ResolveTextLayerVisibleLocalCenter(state);
    const auto alignment = ResolveTextLayerSceneAlignment(state.object);
    const auto local_offset = ResolveTextLayerPlacementLocalOffset(state, alignment);
    const auto transform = BuildTextPlacementLocalTransform(state.object, translation, local_offset);
    const float half_width = visible_display_size[0] * 0.5f;
    const float half_height = visible_display_size[1] * 0.5f;
    const std::array<Eigen::Vector3f, 4> corners {
        Eigen::Vector3f { visible_local_center[0] - half_width,
                          visible_local_center[1] - half_height,
                          0.0f },
        Eigen::Vector3f { visible_local_center[0] - half_width,
                          visible_local_center[1] + half_height,
                          0.0f },
        Eigen::Vector3f { visible_local_center[0] + half_width,
                          visible_local_center[1] - half_height,
                          0.0f },
        Eigen::Vector3f { visible_local_center[0] + half_width,
                          visible_local_center[1] + half_height,
                          0.0f },
    };

    ScreenAnchoredTextBounds bounds {
        .left = std::numeric_limits<float>::max(),
        .right = std::numeric_limits<float>::lowest(),
        .bottom = std::numeric_limits<float>::max(),
        .top = std::numeric_limits<float>::lowest(),
    };
    for (const auto& corner : corners) {
        const Eigen::Vector3f world = transform * corner;
        bounds.left = std::min(bounds.left, world.x());
        bounds.right = std::max(bounds.right, world.x());
        bounds.bottom = std::min(bounds.bottom, world.y());
        bounds.top = std::max(bounds.top, world.y());
    }
    return bounds;
}

bool ScreenAnchoredTextOverlapsHorizontally(const ScreenAnchoredTextBounds& lhs,
                                            const ScreenAnchoredTextBounds& rhs) {
    return lhs.left < rhs.right && rhs.left < lhs.right;
}

void MoveScreenAnchoredTextPlacementY(ScreenAnchoredTextPlacement& placement, float delta_y) {
    placement.translation.y() += delta_y;
    placement.bounds.bottom += delta_y;
    placement.bounds.top += delta_y;
}

void MoveScreenAnchoredTextPlacementX(ScreenAnchoredTextPlacement& placement, float delta_x) {
    placement.translation.x() += delta_x;
    placement.bounds.left += delta_x;
    placement.bounds.right += delta_x;
}

void SnapScreenAnchoredTextPlacementToFrame(ScreenAnchoredTextPlacement& placement,
                                            const ScreenAnchorFrame&       frame) {
    const auto* state = placement.state;
    if (state == nullptr) return;

    const std::string_view anchor = state->object.anchor;
    if (TextAnchorContains(anchor, "left")) {
        const float authored_left_inset = std::max(
            0.0f, state->object.origin[0] - static_cast<float>(frame.scene_left));
        MoveScreenAnchoredTextPlacementX(
            placement,
            static_cast<float>(frame.view_left) + authored_left_inset - placement.bounds.left);
    } else if (TextAnchorContains(anchor, "right")) {
        const float authored_right_inset = std::max(
            0.0f, static_cast<float>(frame.scene_right) - state->object.origin[0]);
        MoveScreenAnchoredTextPlacementX(
            placement,
            static_cast<float>(frame.view_right) - authored_right_inset - placement.bounds.right);
    }

    if (TextAnchorContains(anchor, "bottom")) {
        const float authored_bottom_inset = std::max(
            0.0f, state->object.origin[1] - static_cast<float>(frame.scene_bottom));
        MoveScreenAnchoredTextPlacementY(
            placement,
            static_cast<float>(frame.view_bottom) + authored_bottom_inset - placement.bounds.bottom);
    } else if (TextAnchorContains(anchor, "top")) {
        // The screen anchor must be resolved against the actual visible glyph rectangle after
        // Pango/Freetype cropping, not merely against the authored `origin`. Preserve the authored
        // inset from the project canvas edge so Windows-style HUD labels keep their small breathing
        // room while still removing Linux font-metric slack from the visible edge calculation.
        const float authored_top_inset = std::max(
            0.0f, static_cast<float>(frame.scene_top) - state->object.origin[1]);
        MoveScreenAnchoredTextPlacementY(
            placement,
            static_cast<float>(frame.view_top) - authored_top_inset - placement.bounds.top);
    }
}

bool ResolveTopScreenAnchoredTextStack(std::vector<ScreenAnchoredTextPlacement>& placements) {
    std::vector<size_t> top_indices;
    for (size_t index = 0; index < placements.size(); ++index) {
        const auto* state = placements[index].state;
        if (state != nullptr && TextAnchorContains(state->object.anchor, "top")) {
            top_indices.push_back(index);
        }
    }

    std::sort(top_indices.begin(), top_indices.end(), [&](size_t lhs, size_t rhs) {
        const auto& left = placements[lhs];
        const auto& right = placements[rhs];
        const float left_authored_y = left.state != nullptr ? left.state->object.origin[1] : left.bounds.top;
        const float right_authored_y =
            right.state != nullptr ? right.state->object.origin[1] : right.bounds.top;
        if (std::abs(left_authored_y - right_authored_y) > 0.0001f) {
            return left_authored_y > right_authored_y;
        }
        return left.layer_id < right.layer_id;
    });

    bool changed_any = false;
    for (size_t ordered_index = 1; ordered_index < top_indices.size(); ++ordered_index) {
        auto& current = placements[top_indices[ordered_index]];
        float required_down_shift = 0.0f;
        for (size_t previous_order = 0; previous_order < ordered_index; ++previous_order) {
            const auto& previous = placements[top_indices[previous_order]];
            if (! ScreenAnchoredTextOverlapsHorizontally(current.bounds, previous.bounds)) continue;

            // Multiple top-anchored Wallpaper Engine labels can deliberately share the same screen
            // corner. Linux/Pango text bounds can be taller than the authored Windows raster, so
            // use the actual visible rectangles and keep the lower label below the previous one
            // instead of trusting the raw origin delta to be enough for every font backend.
            const float target_top = previous.bounds.bottom - kScreenAnchoredTextStackGap;
            if (current.bounds.top > target_top) {
                required_down_shift = std::max(required_down_shift, current.bounds.top - target_top);
            }
        }
        if (required_down_shift > 0.0001f) {
            MoveScreenAnchoredTextPlacementY(current, -required_down_shift);
            changed_any = true;
        }
    }
    return changed_any;
}

bool ResolveBottomScreenAnchoredTextStack(std::vector<ScreenAnchoredTextPlacement>& placements) {
    std::vector<size_t> bottom_indices;
    for (size_t index = 0; index < placements.size(); ++index) {
        const auto* state = placements[index].state;
        if (state != nullptr && TextAnchorContains(state->object.anchor, "bottom")) {
            bottom_indices.push_back(index);
        }
    }

    std::sort(bottom_indices.begin(), bottom_indices.end(), [&](size_t lhs, size_t rhs) {
        const auto& left = placements[lhs];
        const auto& right = placements[rhs];
        const float left_authored_y =
            left.state != nullptr ? left.state->object.origin[1] : left.bounds.bottom;
        const float right_authored_y =
            right.state != nullptr ? right.state->object.origin[1] : right.bounds.bottom;
        if (std::abs(left_authored_y - right_authored_y) > 0.0001f) {
            return left_authored_y < right_authored_y;
        }
        return left.layer_id < right.layer_id;
    });

    bool changed_any = false;
    for (size_t ordered_index = 1; ordered_index < bottom_indices.size(); ++ordered_index) {
        auto& current = placements[bottom_indices[ordered_index]];
        float required_up_shift = 0.0f;
        for (size_t previous_order = 0; previous_order < ordered_index; ++previous_order) {
            const auto& previous = placements[bottom_indices[previous_order]];
            if (! ScreenAnchoredTextOverlapsHorizontally(current.bounds, previous.bounds)) continue;

            // Bottom-anchored labels need the mirror image of the top stack: preserve the authored
            // ordering from the edge, but raise later labels only when their actual visible glyph
            // rectangles collide with earlier labels on the same horizontal run.
            const float target_bottom = previous.bounds.top + kScreenAnchoredTextStackGap;
            if (current.bounds.bottom < target_bottom) {
                required_up_shift = std::max(required_up_shift, target_bottom - current.bounds.bottom);
            }
        }
        if (required_up_shift > 0.0001f) {
            MoveScreenAnchoredTextPlacementY(current, required_up_shift);
            changed_any = true;
        }
    }
    return changed_any;
}

} // namespace

void wallpaper::RebuildTextPrimitiveVisibleMesh(SceneMesh* mesh,
                                                const SceneTextPrimitive& primitive) {
    if (mesh == nullptr) return;
    RebuildTextMesh(mesh, primitive.VisibleDisplaySize(), ResolveTextVisibleLocalCenter(primitive));
}

std::string wallpaper::ResolveTextLayerSceneAlignment(const wpscene::WPTextObject& object) {
    // Directional anchors bind the layer to a screen edge and also provide the local placement edge.
    // A plain center anchor only moves the layer with the screen center; text layout still follows
    // horizontalalign/verticalalign inside the authored text box.
    if (HasDirectionalTextScreenAnchor(object)) return object.anchor;
    return ResolveTextContentAlignment(object);
}

TextLayerPropertyUpdateStrategy wallpaper::ResolveTextLayerPropertyUpdateStrategy(
    const TextLayerRuntimeState& state,
    std::string_view             property_name) {
    (void)state;
    if (property_name == "alpha" || property_name == "color" || property_name == "brightness" ||
        property_name == "backgroundcolor" || property_name == "backgroundbrightness") {
        return TextLayerPropertyUpdateStrategy::MaterialOnly;
    }
    if (property_name == "depthtest") return TextLayerPropertyUpdateStrategy::RasterStateOnly;
    if (property_name == "anchor") return TextLayerPropertyUpdateStrategy::TransformOnly;
    if (property_name == "opaquebackground") {
        return TextLayerPropertyUpdateStrategy::BridgeResourceResize;
    }
    return TextLayerPropertyUpdateStrategy::LayoutOnly;
}

bool wpscene::WPTextObject::FromJson(const nlohmann::json& json, fs::VFS& vfs) {
    reflected = ReadJsonLiteralBoolean(json, "reflected", true);
    (void)vfs;
    GET_JSON_NAME_VALUE_NOWARN(json, "id", id);
    GET_JSON_NAME_VALUE_NOWARN(json, "name", name);
    GET_JSON_NAME_VALUE_NOWARN(json, "origin", origin);
    GET_JSON_NAME_VALUE_NOWARN(json, "scale", scale);
    GET_JSON_NAME_VALUE_NOWARN(json, "angles", angles);
    parallaxDepthAuthored = json.contains("parallaxDepth") && ! json.at("parallaxDepth").is_null();
    GET_JSON_NAME_VALUE_NOWARN(json, "parallaxDepth", parallaxDepth);
    GET_JSON_NAME_VALUE_NOWARN(json, "size", size);
    ReadLiteralOrDynamicValue(json, "text", &text);
    ReadLiteralOrDynamicValue(json, "font", &font);
    ReadLiteralOrDynamicValue(json, "color", &color);
    ReadLiteralOrDynamicValue(json, "brightness", &brightness);
    GET_JSON_NAME_VALUE_NOWARN(json, "colorBlendMode", colorBlendMode);
    ReadLiteralOrDynamicValue(json, "backgroundcolor", &backgroundcolor);
    ReadLiteralOrDynamicValue(json, "backgroundbrightness", &backgroundbrightness);
    ReadLiteralOrDynamicValue(json, "alpha", &alpha);
    ReadLiteralOrDynamicValue(json, "pointsize", &pointsize);
    ReadLiteralOrDynamicValue(json, "maxwidth", &maxwidth);
    ReadLiteralOrDynamicValue(json, "maxrows", &maxrows);
    ReadTextPaddingValue(json, id, &padding);
    GET_JSON_NAME_VALUE_NOWARN(json, "parent", parent);
    GET_JSON_NAME_VALUE_NOWARN(json, "attachment", attachment);
    ReadLiteralOrDynamicValue(json, "visible", &visible);
    ReadLiteralOrDynamicValue(json, "opaquebackground", &opaquebackground);
    ReadLiteralOrDynamicValue(json, "nointerpolation", &nointerpolation);
    ReadLiteralOrDynamicValue(json, "clampuvs", &clampuvs);
    ReadLiteralOrDynamicValue(json, "blockalign", &blockalign);
    ReadLiteralOrDynamicValue(json, "limitrows", &limitrows);
    ReadLiteralOrDynamicValue(json, "limituseellipsis", &limituseellipsis);
    ReadLiteralOrDynamicValue(json, "limitwidth", &limitwidth);
    ReadLiteralOrDynamicValue(json, "horizontalalign", &horizontalalign);
    ReadLiteralOrDynamicValue(json, "verticalalign", &verticalalign);
    ReadLiteralOrDynamicValue(json, "anchor", &anchor);

    // Depth selection consumes the literal enum node, not a dynamic-property wrapper.
    // Omission retains the initialized enabled state; every present value other than the
    // complete string "enabled" selects disabled. Keep the JSON string length here: unlike
    // the live script transport, an embedded NUL does not terminate the authored spelling.
    const auto depth_value = json.find("depthtest");
    if (depth_value != json.end()) {
        depthtest = depth_value->is_string() &&
                            depth_value->get_ref<const std::string&>() == "enabled"
                        ? "enabled" : "disabled";
    }
    if (wallpaper::diagnostics::Options().trace_text_depth) {
        LOG_INFO("SceneTextDepthInitial: layer=%d name='%s' input=%s value='%s'",
                 id, name.c_str(), depth_value != json.end() ? depth_value->type_name() : "omitted",
                 depthtest.c_str());
    }

    if (json.contains("visible")) {
        ReadVisibleBinding(json.at("visible"), &visible_binding);
        has_visible_script = json.at("visible").is_object() &&
                             json.at("visible").contains("script") &&
                             ! json.at("visible").at("script").is_null();
    }
    has_dynamic_layout_script =
        PropertyHasScriptOrAnimation(json, "text") || PropertyHasScriptOrAnimation(json, "font") ||
        PropertyHasScriptOrAnimation(json, "pointsize") ||
        PropertyHasScriptOrAnimation(json, "padding") ||
        PropertyHasScriptOrAnimation(json, "maxwidth") ||
        PropertyHasScriptOrAnimation(json, "maxrows") ||
        PropertyHasScriptOrAnimation(json, "limitwidth") ||
        PropertyHasScriptOrAnimation(json, "limitrows") ||
        PropertyHasScriptOrAnimation(json, "horizontalalign") ||
        PropertyHasScriptOrAnimation(json, "verticalalign") ||
        PropertyHasScriptOrAnimation(json, "anchor") || PropertyHasScriptOrAnimation(json, "size");

    if (json.contains("effects") && json.at("effects").is_array()) {
        for (const auto& effect_json : json.at("effects")) {
            WPImageEffect effect;
            if (effect.FromJson(effect_json, vfs)) effects.push_back(std::move(effect));
        }
    }
    return true;
}

bool wallpaper::HasTextLayerProperty(std::string_view property_name) {
    return property_name == "name" || property_name == "size" || property_name == "text" ||
           property_name == "font" || property_name == "color" || property_name == "alpha" ||
           property_name == "brightness" ||
           property_name == "backgroundcolor" || property_name == "backgroundbrightness" ||
           property_name == "opaquebackground" ||
           property_name == "pointsize" || property_name == "padding" ||
           property_name == "horizontalalign" || property_name == "verticalalign" ||
           property_name == "anchor" || property_name == "depthtest" || property_name == "limitrows" ||
           property_name == "maxrows" || property_name == "limitwidth" ||
           property_name == "maxwidth";
}

std::optional<WPDynamicValue> wallpaper::ReadTextLayerProperty(const TextLayerRuntimeState& state,
                                                               std::string_view property_name) {
    const auto& object = state.object;
    std::optional<WPDynamicValue> result;
    if (property_name == "name") {
        result = WPDynamicValue(object.name);
    } else if (property_name == "size") {
        result = WPDynamicValue(object.size);
    } else if (property_name == "text") {
        result = WPDynamicValue(object.text);
    } else if (property_name == "font") {
        result = WPDynamicValue(object.font);
    } else if (property_name == "color") {
        result = WPDynamicValue(object.color);
    } else if (property_name == "alpha") {
        result = WPDynamicValue(object.alpha);
    } else if (property_name == "brightness") {
        result = WPDynamicValue(object.brightness);
    } else if (property_name == "backgroundcolor") {
        result = WPDynamicValue(object.backgroundcolor);
    } else if (property_name == "backgroundbrightness") {
        result = WPDynamicValue(object.backgroundbrightness);
    } else if (property_name == "opaquebackground") {
        result = WPDynamicValue(object.opaquebackground);
    } else if (property_name == "pointsize") {
        result = WPDynamicValue(object.pointsize);
    } else if (property_name == "padding") {
        result = WPDynamicValue(object.padding);
    } else if (property_name == "horizontalalign") {
        result = WPDynamicValue(object.horizontalalign);
    } else if (property_name == "verticalalign") {
        result = WPDynamicValue(object.verticalalign);
    } else if (property_name == "anchor") {
        result = WPDynamicValue(object.anchor);
    } else if (property_name == "depthtest") {
        result = WPDynamicValue(object.depthtest);
    } else if (property_name == "limitrows") {
        result = WPDynamicValue(object.limitrows);
    } else if (property_name == "maxrows") {
        result = WPDynamicValue(static_cast<int32_t>(object.maxrows));
    } else if (property_name == "limitwidth") {
        result = WPDynamicValue(object.limitwidth);
    } else if (property_name == "maxwidth") {
        result = WPDynamicValue(object.maxwidth);
    }

    // Property reads sit on the per-frame script hot path. Keep that path silent and reserve
    // diagnostics for mutations, layout changes, and resource failures that represent real work.
    return result;
}

bool wallpaper::ApplyTextLayerDisplaySize(TextLayerRuntimeState& state,
                                          std::array<float, 2> display_size) {
    display_size[0] = std::max(display_size[0], 1.0f);
    display_size[1] = std::max(display_size[1], 1.0f);

    state.object.size = display_size;
    // Size writes now only mutate authored state. The live primitive keeps the previously applied
    // geometry until the caller chooses one of the explicit runtime actions. The rasterizer owns
    // the display-space to Pango-layout conversion, so runtime scripts can round-trip
    // `thisLayer.size` without receiving or storing hidden HiDPI layout units.
    return true;
}

bool wallpaper::ApplyTextLayerPropertyValue(TextLayerRuntimeState& state,
                                            std::string_view       property_name,
                                            const WPDynamicValue&  value) {
    auto& object = state.object;
    bool       applied        = false;

    if (property_name == "name") {
        applied = value.tryGet(&object.name);
    } else if (property_name == "text") {
        applied = value.tryGet(&object.text);
    } else if (property_name == "font") {
        applied = value.tryGet(&object.font);
    } else if (property_name == "color") {
        applied = value.tryGet(&object.color);
    } else if (property_name == "alpha") {
        applied = value.tryGet(&object.alpha);
    } else if (property_name == "brightness") {
        applied = value.tryGet(&object.brightness);
    } else if (property_name == "backgroundcolor") {
        applied = value.tryGet(&object.backgroundcolor);
    } else if (property_name == "backgroundbrightness") {
        applied = value.tryGet(&object.backgroundbrightness);
    } else if (property_name == "opaquebackground") {
        applied = value.tryGet(&object.opaquebackground);
    } else if (property_name == "pointsize") {
        applied = value.tryGet(&object.pointsize);
    } else if (property_name == "horizontalalign") {
        applied = value.tryGet(&object.horizontalalign);
    } else if (property_name == "verticalalign") {
        applied = value.tryGet(&object.verticalalign);
    } else if (property_name == "anchor") {
        applied = value.tryGet(&object.anchor);
    } else if (property_name == "depthtest") {
        applied = value.tryGet(&object.depthtest);
    } else if (property_name == "limitrows") {
        applied = value.tryGet(&object.limitrows);
    } else if (property_name == "limitwidth") {
        applied = value.tryGet(&object.limitwidth);
    } else if (property_name == "maxwidth") {
        applied = value.tryGet(&object.maxwidth);
    }

    if (property_name == "padding") {
        if (! value.tryGet(&object.padding)) {
            LOG_ERROR("TextLayerPropertyApply: layer=%d name='%s' property='padding' "
                      "failed to read two-component runtime value",
                      object.id,
                      object.name.c_str());
            return false;
        }
        applied = true;
    }
    if (!applied && property_name == "maxrows") {
        int32_t maxrows = 0;
        if (! value.tryGet(&maxrows)) return false;
        object.maxrows = maxrows;
        applied = true;
    }

    return applied;
}

namespace
{

std::string MakeTextLayerTextureKey(int32_t object_id) {
    return "__hanabi_text_layer_" + std::to_string(object_id);
}

std::string MakeTextLayerGlyphPageTextureKey(int32_t object_id, uint32_t page_index) {
    return MakeTextLayerTextureKey(object_id) + "__glyph_page_" + std::to_string(page_index);
}

std::vector<SceneNode*> FindTextPrimitiveRuntimeNodes(Scene& scene, int32_t layer_id) {
    std::vector<SceneNode*> nodes;
    for (auto* node : scene.GetLayerRuntimeNodes(layer_id)) {
        if (node != nullptr && node->Text() != nullptr) nodes.push_back(node);
    }
    if (nodes.empty()) {
        if (SceneNode* layer_node = scene.GetLayerNode(layer_id);
            layer_node != nullptr && layer_node->Text() != nullptr) {
            nodes.push_back(layer_node);
        }
    }
    return nodes;
}

TextLayoutResult BuildCanonicalTextLayoutResult(
    const wpscene::WPTextObject& object,
    const TextLayerRenderContract& render_contract,
    const TextRasterLayoutResult& generated) {
    TextLayoutResult result;
    result.logical_size = generated.logical_size;
    result.alignment_width = generated.alignment_width;
    result.logical_source_size = generated.logical_source_size;
    result.glyph_display_size = generated.glyph_display_size;
    result.glyph_source_size = generated.glyph_source_size;
    result.glyph_offset = generated.glyph_offset;
    result.glyph_source_crop = generated.glyph_source_crop;
    result.point_size_authoring_units = generated.point_size_authoring_units;
    result.backing_density = generated.backing_density;
    const bool preserves_logical_box =
        object.opaquebackground || render_contract.RequiresBridge();
    result.visible_display_size = preserves_logical_box ? generated.logical_size
                                                        : generated.glyph_display_size;
    result.visible_source_size = preserves_logical_box ? generated.logical_source_size
                                                       : generated.glyph_source_size;
    // The visible offset records where cropped glyph bounds sit relative to the authored logical
    // box. Node placement consumes the logical box instead; this offset remains available for
    // background composition, diagnostics, and compatibility with callers that need the crop delta.
    result.visible_display_offset = preserves_logical_box
        ? std::array<float, 2> { 0.0f, 0.0f }
        : generated.display_offset;
    result.glyph_pages.reserve(generated.glyph_pages.size());
    for (size_t page_index = 0; page_index < generated.glyph_pages.size(); page_index++) {
        result.glyph_pages.push_back(TextGlyphAtlasPage {
            .texture_key = MakeTextLayerGlyphPageTextureKey(object.id, static_cast<uint32_t>(page_index)),
            .image = generated.glyph_pages[page_index].image,
            .source_size = generated.glyph_pages[page_index].source_size,
        });
    }
    result.glyph_runs.reserve(generated.glyph_quads.size());
    for (const auto& quad : generated.glyph_quads) {
        result.glyph_runs.push_back(TextGlyphRun {
            .page_index = quad.page_index,
            .source_rect = quad.source_rect,
            .atlas_rect = quad.atlas_rect,
        });
    }
    return result;
}

std::shared_ptr<SceneMesh> BuildTextPrimitiveBackgroundMesh(const SceneTextPrimitive& primitive) {
    auto mesh = std::make_shared<SceneMesh>(true);
    GenCardMesh(*mesh,
                { ResolveTextMeshExtent(primitive.layout.logical_size[0]),
                  ResolveTextMeshExtent(primitive.layout.logical_size[1]) });
    // TextPass uses triangle-list input assembly for both glyphs and backgrounds. The card's
    // four vertices are strip-ordered, so explicitly index both triangles instead of leaving
    // the last corner unused. Keep its existing positions, winding and logical extent intact.
    const std::array<uint16_t, 6> indices { 0, 1, 2, 1, 3, 2 };
    SceneIndexArray index_array(2);
    index_array.AssignHalf(0, indices);
    mesh->AddIndexArray(std::move(index_array));
    mesh->SetDirty();
    return mesh;
}

std::shared_ptr<SceneMesh> BuildTextPrimitiveGlyphPageMesh(const SceneTextPrimitive& primitive,
                                                           uint32_t                  page_index) {
    auto mesh = std::make_shared<SceneMesh>(true);

    const auto page_count = primitive.layout.glyph_pages.size();
    if (page_index >= page_count || primitive.layout.glyph_source_size[0] <= 0.0f ||
        primitive.layout.glyph_source_size[1] <= 0.0f) {
        mesh->SetDirty();
        return mesh;
    }

    const auto page_source_size = primitive.layout.glyph_pages[page_index].source_size;
    if (page_source_size[0] <= 0.0f || page_source_size[1] <= 0.0f) {
        mesh->SetDirty();
        return mesh;
    }

    const float scale_x = primitive.layout.glyph_display_size[0] / primitive.layout.glyph_source_size[0];
    const float scale_y = primitive.layout.glyph_display_size[1] / primitive.layout.glyph_source_size[1];
    const auto glyph_local_offset = ResolveTextGlyphPageLocalOffset(primitive);

    std::vector<TextGlyphRun> page_runs;
    page_runs.reserve(primitive.layout.glyph_runs.size());
    for (const auto& run : primitive.layout.glyph_runs) {
        if (run.page_index == page_index) page_runs.push_back(run);
    }

    if (page_runs.empty()) {
        mesh->SetDirty();
        return mesh;
    }

    std::vector<float> positions;
    std::vector<float> texcoords;
    std::vector<uint16_t> indices;
    positions.reserve(page_runs.size() * 12);
    texcoords.reserve(page_runs.size() * 8);
    indices.reserve(page_runs.size() * 6);

    uint16_t vertex_base = 0;
    for (const auto& run : page_runs) {
        const float rect_x = run.source_rect[0] * scale_x;
        const float rect_y = run.source_rect[1] * scale_y;
        const float rect_width = run.source_rect[2] * scale_x;
        const float rect_height = run.source_rect[3] * scale_y;

        const float left = -primitive.layout.glyph_display_size[0] * 0.5f + rect_x + glyph_local_offset[0];
        const float right = left + rect_width;
        const float top = primitive.layout.glyph_display_size[1] * 0.5f - rect_y + glyph_local_offset[1];
        const float bottom = top - rect_height;

        positions.insert(positions.end(),
                         { left, bottom, 0.0f, left, top, 0.0f, right, bottom, 0.0f, right, top, 0.0f });

        const float u0 = run.atlas_rect[0] / page_source_size[0];
        const float v0 = run.atlas_rect[1] / page_source_size[1];
        const float u1 = (run.atlas_rect[0] + run.atlas_rect[2]) / page_source_size[0];
        const float v1 = (run.atlas_rect[1] + run.atlas_rect[3]) / page_source_size[1];
        texcoords.insert(texcoords.end(), { u0, v1, u0, v0, u1, v1, u1, v0 });

        // The direct text pass still renders glyph pages as indexed quads; using the standard
        // rectangle split keeps the dedicated text pipeline numerically identical to the
        // previously verified atlas geometry while removing the old helper-child scene nodes.
        indices.insert(indices.end(),
                       { vertex_base,
                         static_cast<uint16_t>(vertex_base + 1),
                         static_cast<uint16_t>(vertex_base + 2),
                         static_cast<uint16_t>(vertex_base + 1),
                         static_cast<uint16_t>(vertex_base + 3),
                         static_cast<uint16_t>(vertex_base + 2) });
        vertex_base = static_cast<uint16_t>(vertex_base + 4);
    }

    const std::vector<SceneVertexArray::SceneVertexAttribute> vertex_attributes {
        { std::string(WE_IN_POSITION), VertexType::FLOAT3 },
        { std::string(WE_IN_TEXCOORD), VertexType::FLOAT2 },
    };
    SceneVertexArray vertex(vertex_attributes, page_runs.size() * 4);
    vertex.SetVertex(WE_IN_POSITION, positions);
    vertex.SetVertex(WE_IN_TEXCOORD, texcoords);
    mesh->AddVertexArray(std::move(vertex));

    SceneIndexArray index_array(page_runs.size() * 2);
    index_array.AssignHalf(0, indices);
    mesh->AddIndexArray(std::move(index_array));
    mesh->SetDirty();
    return mesh;
}

struct TextLayerSceneGeometrySnapshot {
    std::string         alignment;
    std::array<float, 2> placement_display_size { 0.0f, 0.0f };
    std::array<float, 2> visible_display_size { 0.0f, 0.0f };
    std::array<float, 2> visible_local_center { 0.0f, 0.0f };
};

TextLayerSceneGeometrySnapshot CaptureTextLayerSceneGeometry(const TextLayerRuntimeState& state) {
    const auto alignment =
        state.applied_alignment.empty() ? ResolveTextLayerSceneAlignment(state.object)
                                        : state.applied_alignment;
    return TextLayerSceneGeometrySnapshot {
        .alignment = alignment,
        .placement_display_size = ResolveTextPlacementDisplaySize(state),
        .visible_display_size = ResolveVisibleTextDisplaySize(state),
        .visible_local_center = ResolveTextLayerVisibleLocalCenter(state),
    };
}

void SyncTextPrimitiveCanonicalState(TextLayerRuntimeState& state, bool rebuild_runtime_meshes) {
    if (state.primitive == nullptr) return;

    // The runtime keeps one authoritative text primitive alive across property updates. Cheap
    // changes therefore synchronize the authored object back onto that primitive and then refresh
    // only the canonical geometry fields that downstream passes consume. Layout/shaping data is
    // preserved unless the caller explicitly requests a full layout rebuild.
    state.applied_alignment = ResolveTextLayerSceneAlignment(state.object);
    state.primitive->object = state.object;
    state.primitive->render_contract = state.render_contract;
    state.primitive->layout.visible_display_size = ResolveVisibleTextDisplaySize(state);
    state.primitive->layout.visible_source_size = ResolveVisibleTextSourceSize(state);
    state.primitive->layout.visible_display_offset =
        ResolveVisibleTextDisplayOffset(state, state.applied_alignment);

    if (!rebuild_runtime_meshes) return;

    // Opaque-background toggles and similar geometry-only updates do not require reshaping glyphs,
    // but they do change how the already-shaped glyph pages are placed inside the canonical text
    // box. Rebuilding just the meshes keeps the direct text pass and the bridge source aligned
    // with the updated geometry without rerasterizing the atlas itself.
    if (state.primitive->background_mesh != nullptr) {
        state.primitive->background_mesh = BuildTextPrimitiveBackgroundMesh(*state.primitive);
    }
    state.primitive->glyph_pages.resize(state.primitive->layout.glyph_pages.size());
    for (size_t page_index = 0; page_index < state.primitive->layout.glyph_pages.size();
         page_index++) {
        const auto& layout_page = state.primitive->layout.glyph_pages[page_index];
        auto&       renderable = state.primitive->glyph_pages[page_index];
        renderable.page_index = static_cast<uint32_t>(page_index);
        renderable.texture_key = layout_page.texture_key;
        renderable.source_size = layout_page.source_size;
        renderable.mesh = BuildTextPrimitiveGlyphPageMesh(*state.primitive,
                                                          static_cast<uint32_t>(page_index));
    }
}

bool ApplyTextLayerSceneGeometry(Scene&                         scene,
                                 int32_t                        layer_id,
                                 TextLayerRuntimeState&         state,
                                 const TextLayerSceneGeometrySnapshot& previous_geometry,
                                 bool                           relayout = false) {
    const auto next_geometry = CaptureTextLayerSceneGeometry(state);
    const bool placement_display_size_changed =
        TextMetricChanged(previous_geometry.placement_display_size,
                          next_geometry.placement_display_size);
    const bool visible_display_size_changed =
        TextMetricChanged(previous_geometry.visible_display_size, next_geometry.visible_display_size);
    const bool visible_local_center_changed =
        TextMetricChanged(previous_geometry.visible_local_center,
                          next_geometry.visible_local_center);
    const bool alignment_changed = previous_geometry.alignment != next_geometry.alignment;

    if (placement_display_size_changed || alignment_changed) {
        if (scene.HasLayerNodeSlot(layer_id)) {
            ApplyTextLayerNodeAlignmentOffset(scene.GetLayerNode(layer_id), state);
        }
    }

    const auto* text_object = scene.FindSceneObject(layer_id);
    const auto  bridge_ref  = text_object != nullptr ? text_object->ImageEffectLayer() : nullptr;
    if (bridge_ref != nullptr) {
        const auto camera_size = next_geometry.visible_display_size;
        bridge_ref->SetCardSize(camera_size);
        const bool local_bridge_geometry_changed =
            visible_display_size_changed || visible_local_center_changed;
        for (const auto& camera_name : bridge_ref->RuntimeCameraNames()) {
            auto camera_it = scene.cameras.find(camera_name);
            if (camera_it == scene.cameras.end()) continue;

            if (local_bridge_geometry_changed && !IsCameraLinkedFromScene(scene, camera_name)) {
                camera_it->second->SetWidth(std::max(1.0, static_cast<double>(camera_size[0])));
                camera_it->second->SetHeight(std::max(1.0, static_cast<double>(camera_size[1])));
                camera_it->second->Update();
            }

            if (camera_name != bridge_ref->BridgeCameraName()) continue;

            if (local_bridge_geometry_changed) {
                // Local text-box changes rebuild the final quad and bridge camera. Transform-only
                // scripts leave this geometry intact; drawing reads the current owner placement.
                RebuildTextMesh(&bridge_ref->FinalMesh(),
                                camera_size,
                                next_geometry.visible_local_center);
                bridge_ref->SyncResolvedOutputMesh();
            }
        }
        if (local_bridge_geometry_changed && state.primitive->bridge.framebuffer_source) {
            // The initializer and publisher use the same logical card, but retain independent
            // materials and GPU allocations. A layout replacement changes the shared payload
            // identity, so reconnect the initializer before its next dynamic upload.
            state.primitive->bridge.framebuffer_source->Mesh()->ChangeMeshDataFrom(
                bridge_ref->FinalMesh());
        }
    }

    UpdateTextLayerBridgeBackingInternal(scene, layer_id, state, relayout);

    return true;
}

bool SyncTextLayerSceneGeometry(Scene&                         scene,
                                int32_t                        layer_id,
                                TextLayerRuntimeState&         state,
                                const TextLayerSceneGeometrySnapshot& previous_geometry) {
    SyncTextPrimitiveCanonicalState(state, false);
    const auto next_geometry = CaptureTextLayerSceneGeometry(state);
    const bool visible_local_center_changed =
        TextMetricChanged(previous_geometry.visible_local_center,
                          next_geometry.visible_local_center);

    if (visible_local_center_changed &&
        TextLayerUsesTightTransparentGlyphBounds(state.object, state.render_contract)) {
        // Transform-only script writes can alter the projected crop center without changing shaped
        // glyph data. The canonical primitive therefore needs a mesh-only refresh: reuse the current
        // atlas/layout, rebuild local quad positions from the new transform inputs, and mark the
        // owning TextPass so GPU buffers are refreshed before the next recorded draw.
        SyncTextPrimitiveCanonicalState(state, true);
        scene.MarkTextLayerResourcesDirty(layer_id);
    }

    return ApplyTextLayerSceneGeometry(scene, layer_id, state, previous_geometry);
}

bool ApplyTextLayerObjectTransform(TextLayerRuntimeState& state,
                                   SceneNode*            node,
                                   std::string_view      property_name,
                                   std::array<float, 3>  value) {
    if (node == nullptr) return false;

    if (property_name == "origin") {
        state.object.origin = value;
        ApplyTextLayerNodePlacement(node, state, value);
        return true;
    }

    if (property_name == "angles") {
        state.object.angles = value;
        node->SetRotation(Eigen::Vector3f { value[0], value[1], value[2] });
        ApplyTextLayerNodePlacement(node, state, state.object.origin);
        return true;
    }

    if (property_name == "scale") {
        state.object.scale = value;
        node->SetScale(Eigen::Vector3f { value[0], value[1], value[2] });
        ApplyTextLayerNodePlacement(node, state, state.object.origin);
        return true;
    }

    return false;
}

} // namespace

bool wallpaper::IsSupportedFontAssetPath(std::string_view path) {
    // Collections use the same VFS and per-file Fontconfig map as individual faces.
    // Treating a collection path as a family name would silently select a system font.
    const auto extension = LowercaseAscii(std::filesystem::path(path).extension().string());
    return extension == ".ttf" || extension == ".otf" || extension == ".ttc" || extension == ".otc";
}

bool wallpaper::CanDeferExternalFont(fs::VFS& vfs, const std::string& font) {
    if (!IsSupportedFontAssetPath(font)) return false;
    return !vfs.Contains(NormalizeAssetPath(vfs, font));
}

bool wallpaper::BuildSceneTextPrimitive(fs::VFS&                         vfs,
                                        wpscene::WPTextObject&           object,
                                        const TextLayerRenderContract&   render_contract,
                                        uint32_t                         texture_version,
                                        double                           render_scale,
                                        std::shared_ptr<SceneTextPrimitive>* out_primitive,
                                        std::string*                     out_error,
                                        bool                             defer_layout) {
    if (out_primitive == nullptr) return false;

    TextRasterLayoutResult generated;
    if (defer_layout) {
        // Register the same node, bridge and effect chain as a laid out
        // layer. Empty atlas pages keep invisible content out of the GPU
        // upload path. The bridge needs a nonzero extent even when idle.
        generated.logical_size = generated.logical_source_size = { 1.0f, 1.0f };
        generated.glyph_display_size = generated.glyph_source_size = generated.logical_size;
        generated.alignment_width = 1.0f;
    } else if (!RasterizeTextPrimitiveLayout(vfs,
                                      object,
                                      render_contract,
                                      MakeTextLayerTextureKey(object.id),
                                      render_scale,
                                      &generated,
                                      out_error)) {
        return false;
    }

    auto primitive = std::make_shared<SceneTextPrimitive>();
    primitive->object = object;
    primitive->render_contract = render_contract;
    primitive->layout = BuildCanonicalTextLayoutResult(object, render_contract, generated);
    primitive->atlas_version = texture_version;
    primitive->background_mesh = BuildTextPrimitiveBackgroundMesh(*primitive);
    primitive->glyph_pages.reserve(primitive->layout.glyph_pages.size());
    for (size_t page_index = 0; page_index < primitive->layout.glyph_pages.size(); page_index++) {
        auto& layout_page = primitive->layout.glyph_pages[page_index];
        if (layout_page.image != nullptr) {
            layout_page.image->revision = texture_version;
        }
        primitive->glyph_pages.push_back(SceneTextPrimitive::GlyphPageRenderable {
            .page_index = static_cast<uint32_t>(page_index),
            .texture_key = layout_page.texture_key,
            .source_size = layout_page.source_size,
            .mesh = BuildTextPrimitiveGlyphPageMesh(*primitive, static_cast<uint32_t>(page_index)),
        });
    }

    const auto& layout = primitive->layout;
    // Only the parse-time layout (atlas version 0) is reported. Script-driven text such as clocks
    // and live readouts rebuilds its primitive every frame, and repeating the contract for each
    // reraster would flood the log without adding information.
    if (texture_version == 0) {
        LOG_INFO("SceneTextLayoutContract: layer=%d name='%s' bridge=%s authored-effects=%s "
                 "shader-blend=%s padding=[%.3f %.3f] "
                 "pointsize=%.3f pointsize-authoring=%.3f conversion=%.3f "
                 "object-scale=[%.5f %.5f %.5f] render-scale=%.3f backing-density=%.3f "
                 "logical-display=[%.3f %.3f] logical-source=[%.3f %.3f] "
                 "glyph-display=[%.3f %.3f] glyph-source=[%.3f %.3f] "
                 "glyph-offset=[%.3f %.3f] display-offset=[%.3f %.3f] "
                 "source-crop=[%.3f %.3f %.3f %.3f] alignment-width=%.3f",
                 object.id,
                 object.name.c_str(),
                 render_contract.RequiresBridge() ? "true" : "false",
                 render_contract.has_materialized_authored_effects ? "true" : "false",
                 render_contract.uses_shader_color_blend_bridge ? "true" : "false",
                 object.padding[0],
                 object.padding[1],
                 object.pointsize,
                 layout.point_size_authoring_units,
                 static_cast<float>(kTextPointSizeToAuthoringUnits),
                 object.scale[0],
                 object.scale[1],
                 object.scale[2],
                 render_scale,
                 layout.backing_density,
                 layout.logical_size[0],
                 layout.logical_size[1],
                 layout.logical_source_size[0],
                 layout.logical_source_size[1],
                 layout.glyph_display_size[0],
                 layout.glyph_display_size[1],
                 layout.glyph_source_size[0],
                 layout.glyph_source_size[1],
                 layout.glyph_offset[0],
                 layout.glyph_offset[1],
                 layout.visible_display_offset[0],
                 layout.visible_display_offset[1],
                 layout.glyph_source_crop[0],
                 layout.glyph_source_crop[1],
                 layout.glyph_source_crop[2],
                 layout.glyph_source_crop[3],
                 layout.alignment_width);
    }

    *out_primitive = std::move(primitive);
    return true;
}

bool wallpaper::SyncTextLayerSceneMaterials(Scene& scene, int32_t layer_id) {
    auto* text_state = scene.FindTextLayerState(layer_id);
    if (text_state == nullptr) return false;
    auto& state = *text_state;

    if (state.primitive == nullptr) {
        return false;
    }

    // The dedicated text pass consumes visual state directly from the scene-owned primitive.
    // Material-only updates therefore collapse to synchronizing the authored object onto that
    // primitive; no intermediate text nodes or secondary material replication steps are needed.
    state.primitive->object = state.object;
    return true;
}

bool wallpaper::RasterizeTextPrimitiveLayout(fs::VFS& vfs,
                                             wpscene::WPTextObject& object,
                                             const TextLayerRenderContract& render_contract,
                                             const std::string& texture_key,
                                             double render_scale,
                                             TextRasterLayoutResult* out_image,
                                             std::string* out_error) {
    // Production text rasterization is deliberately silent; failures travel through `out_error`
    // so callers can decide how to surface hard rasterization errors.
    return GenerateTextLayoutImage(
        vfs, object, render_contract, texture_key, render_scale, out_image, out_error);
}

bool wallpaper::UpdateTextLayerSceneTransform(Scene& scene, int32_t layer_id) {
    auto* text_state = scene.FindTextLayerState(layer_id);
    if (text_state == nullptr) {
        return false;
    }

    auto&      state = *text_state;
    const auto previous_geometry = CaptureTextLayerSceneGeometry(state);
    return SyncTextLayerSceneGeometry(scene, layer_id, state, previous_geometry);
}

void wallpaper::RefreshTextLayerResources(Scene& scene, SceneObject& owner) {
    // The parent's child-boundary callback reuses its already shaped layout. Rebuild the
    // publication card and destination resources without invoking the shaping/rasterization
    // factory or replacing glyph atlas pages.
    auto& state = *owner.TextRuntimeState();
    auto& effect_layer = *owner.ImageEffectLayer();
    effect_layer.SetCardSize(ResolveVisibleTextDisplaySize(state));
    RebuildTextPrimitiveVisibleMesh(&effect_layer.FinalMesh(), *state.primitive);
    effect_layer.SyncResolvedOutputMesh();
    UpdateTextLayerBridgeBackingInternal(scene, owner.Id(), state, true);
    scene.MarkRenderGraphTopologyDirty();
    LOG_INFO("SceneTextChildBoundary: layer=%d parent=%d children=%zu layout-reused=true",
             owner.Id(), owner.ParentId(), scene.GetLayerChildren(owner.Id()).size());
}

void wallpaper::UpdateAllTextLayerBridgeBackings(Scene& scene) {
    // Text records live on the identity objects; skipping objects without one reproduces the
    // former textLayers key set (registration always stores a full record).
    for (auto& [layer_id, object] : scene.sceneObjects) {
        auto* text_state = object != nullptr ? object->TextRuntimeState() : nullptr;
        if (text_state == nullptr) continue;
        auto& state = *text_state;
        if (state.primitive == nullptr || !state.render_contract.RequiresBridge() ||
            !TextLayerNeedsBridgeResidency(scene, layer_id)) {
            continue;
        }

        UpdateTextLayerBridgeBackingInternal(scene, layer_id, state, false);
    }
}

bool wallpaper::ApplyTextLayerNodePlacement(SceneNode*                   node,
                                            const TextLayerRuntimeState& state,
                                            std::array<float, 3>         origin) {
    if (node == nullptr) return false;

    const auto alignment = ResolveTextLayerSceneAlignment(state.object);
    const Eigen::Vector3f next_translation { origin[0], origin[1], origin[2] };
    const auto next_alignment_offset = ResolveTextLayerPlacementLocalOffset(state, alignment);
    const bool changed = !NearlyEqual(node->Translate(), next_translation) ||
                         !NearlyEqual(node->AlignmentOffset(), next_alignment_offset);

    if (changed) {
        node->SetTranslate(next_translation);
        node->SetAlignmentOffset(next_alignment_offset);
    }
    return changed;
}

bool wallpaper::ApplyTextLayerTransformValue(Scene&               scene,
                                             int32_t              layer_id,
                                             SceneNode*           node,
                                             std::string_view     property_name,
                                             std::array<float, 3> value) {
    auto* text_state = scene.FindTextLayerState(layer_id);
    if (text_state == nullptr) return false;

    auto&      state = *text_state;
    const auto previous_geometry = CaptureTextLayerSceneGeometry(state);
    if (!ApplyTextLayerObjectTransform(state, node, property_name, value)) return false;

    return SyncTextLayerSceneGeometry(scene, layer_id, state, previous_geometry);
}

bool wallpaper::ApplyTextLayerScreenAnchorTransforms(Scene& scene) {
    const auto frame = ResolveScreenAnchorFrame(scene);
    if (! frame.has_value()) {
        return false;
    }

    std::vector<ScreenAnchoredTextPlacement> placements;
    for (auto& [layer_id, object] : scene.sceneObjects) {
        auto* text_state = object != nullptr ? object->TextRuntimeState() : nullptr;
        if (text_state == nullptr) continue;
        auto& state = *text_state;
        if (! HasExplicitTextScreenAnchor(state.object)) continue;

        const auto binding = scene.GetLayerParentBinding(layer_id);
        if (binding.parent_id != 0 || ! binding.attachment.empty()) {
            continue;
        }

        SceneNode* layer_node = scene.GetLayerNode(layer_id);
        if (layer_node == nullptr) {
            continue;
        }
        const auto anchored_origin = ResolveScreenAnchoredTextOrigin(*frame, state.object);
        const Eigen::Vector3f next_translation {
            anchored_origin[0],
            anchored_origin[1],
            anchored_origin[2],
        };
        placements.push_back(ScreenAnchoredTextPlacement {
            .layer_id = layer_id,
            .state = &state,
            .node = layer_node,
            .translation = next_translation,
            .bounds = ResolveScreenAnchoredTextBounds(state, next_translation),
        });
        SnapScreenAnchoredTextPlacementToFrame(placements.back(), *frame);
    }

    // Resolve all screen-anchored text placements together before writing scene nodes. This keeps
    // same-corner HUD labels deterministic: each placement starts from the authored origin shifted
    // into the active camera frame, then only actual visible-glyph collisions introduce an extra
    // local stack offset.
    ResolveTopScreenAnchoredTextStack(placements);
    ResolveBottomScreenAnchoredTextStack(placements);

    bool changed_any_node = false;
    for (const auto& placement : placements) {
        if (placement.state == nullptr) {
            continue;
        }

        // This write is intentionally recomputed from the authored origin on every camera framing
        // update instead of accumulating deltas. Fill-mode changes can run every frame when camera
        // layers animate, and using the authored origin as the base keeps screen-anchored text
        // deterministic while preserving script-visible `thisLayer.origin` values.
        const bool changed = ApplyTextLayerNodePlacement(
            placement.node,
            *placement.state,
            { placement.translation.x(), placement.translation.y(), placement.translation.z() });
        if (!changed) {
            continue;
        }
        changed_any_node = true;
    }

    return changed_any_node;
}

bool wallpaper::UpdateTextLayerSceneBridgeResources(Scene& scene, int32_t layer_id) {
    auto* text_state = scene.FindTextLayerState(layer_id);
    if (text_state == nullptr) {
        return false;
    }

    auto& state = *text_state;
    if (state.primitive == nullptr) {
        return false;
    }

    const bool source_initialization_changed = state.render_contract.RequiresBridge() &&
        state.primitive->object.opaquebackground != state.object.opaquebackground;
    const auto previous_geometry = CaptureTextLayerSceneGeometry(state);
    // Bridge-resource updates are the permanent cheap path for geometry changes that do not alter
    // shaping results, such as toggling the opaque background. The primitive keeps the existing
    // atlas/layout data and only rebuilds the meshes whose local placement depends on the
    // canonical visible box before refreshing projected bridge targets and effect cameras.
    SyncTextPrimitiveCanonicalState(state, true);
    if (!ApplyTextLayerSceneGeometry(scene,
                                     layer_id,
                                     state,
                                     previous_geometry)) {
        return false;
    }

    // Geometry-only bridge edits can rebuild glyph/background meshes without changing any bridge
    // render-target size. Mark the owning text layer so its TextPass uploads those rebuilt buffers
    // during the next resource refresh instead of discovering them after frame recording starts.
    scene.MarkTextLayerResourcesDirty(layer_id);
    if (source_initialization_changed) {
        // Equal-size background toggles still replace the source initializer and the glyph
        // attachment's load operation. Publish that graph-state change independently of atlas
        // geometry or destination-name changes; ordinary color updates keep their cheap path.
        scene.MarkRenderGraphTopologyDirty();
    }
    return true;
}

bool wallpaper::EnsureTextLayerLayout(Scene& scene, int32_t layer_id) {
    if (!scene.deferredTextLayerIds.erase(layer_id)) return true;
    const auto* state = scene.FindTextLayerState(layer_id);
    if (!state || !scene.vfs) return false;

    // A size query or the first visible frame needs the actual glyph
    // metrics of the face chosen by this scene's font policy.
    PangoFontMap* font_map = nullptr;
    if (!ResolveFontFamily(*scene.vfs, state->object.font, font_map)) {
        scene.textLayoutError = "missing or invalid font: " +
                                NormalizeAssetPath(*scene.vfs, state->object.font);
        return false;
    }
    if (!RebuildTextLayerSceneLayout(scene, layer_id)) {
        scene.textLayoutError = "cannot lay out text layer: " + state->object.name;
        return false;
    }
    return true;
}

void wallpaper::ResolveVisibleTextLayouts(Scene& scene) {
    if (!scene.deferredTextVisibilityDirty) return;
    scene.deferredTextVisibilityDirty = false;
    for (auto it = scene.deferredTextLayerIds.begin(); it != scene.deferredTextLayerIds.end();) {
        const auto id = *it++;
        if (scene.IsLayerVisible(id) && !EnsureTextLayerLayout(scene, id)) return;
    }
}

bool wallpaper::RebuildTextLayerSceneLayout(Scene& scene, int32_t layer_id) {
    auto* text_state = scene.FindTextLayerState(layer_id);
    if (text_state == nullptr || scene.vfs == nullptr) {
        return false;
    }

    auto&      state                 = *text_state;
    if (scene.deferredTextLayerIds.contains(layer_id)) {
        // Bindings still update the authored state while the layer is
        // hidden. The first layout will shape the latest text and style.
        state.primitive->object = state.object;
        state.primitive->render_contract = state.render_contract;
        return true;
    }
    const auto previous_geometry = CaptureTextLayerSceneGeometry(state);
    // Atlas revisions now live on the scene-owned primitive itself. Runtime layout rebuilds only
    // need the next monotonically increasing atlas version so the dedicated text pass refreshes
    // page textures after a reraster; keeping that counter on the primitive removes another piece
    // of duplicate runtime bookkeeping from the layer registry entry.
    const auto next_texture_version =
        state.primitive != nullptr ? state.primitive->atlas_version + 1u : 1u;

    std::string error;
    std::shared_ptr<SceneTextPrimitive> rebuilt_primitive;
    if (!BuildSceneTextPrimitive(*scene.vfs,
                                 state.object,
                                 state.render_contract,
                                 next_texture_version,
                                 scene.textRenderScale,
                                 &rebuilt_primitive,
                                 &error)) {
        return false;
    }

    // The parser is no longer the authority for live text content. Runtime rerenders rebuild a
    // fresh scene-owned text primitive and then swap that primitive onto the existing scene nodes,
    // which keeps the dedicated text pass on a single canonical representation at both parse time
    // and runtime.
    if (state.primitive != nullptr) {
        rebuilt_primitive->bridge = state.primitive->bridge;
        // Rerasterization replaces layout and atlas data, not the owning background material.
        // Retain a previously selected direct depth policy even when this rebuild was triggered
        // by a depth-property or opaque-background change. A new owner never enters this copy.
        rebuilt_primitive->direct_background_depth_test =
            state.primitive->direct_background_depth_test;
    }

    auto primitive_nodes = FindTextPrimitiveRuntimeNodes(scene, layer_id);
    if (primitive_nodes.empty()) {
        return false;
    }
    for (auto* primitive_node : primitive_nodes) {
        primitive_node->AddText(rebuilt_primitive);
    }

    state.primitive = rebuilt_primitive;
    state.object = rebuilt_primitive->object;
    SyncTextPrimitiveCanonicalState(state, false);

    if (!ApplyTextLayerSceneGeometry(scene,
                                     layer_id,
                                     state,
                                     previous_geometry,
                                     /*relayout=*/true)) {
        return false;
    }

    // Runtime layout rerasters replace atlas pages and glyph meshes even for direct-to-screen text
    // such as Clock. The render graph topology is unchanged, but the pass-owned GPU resources must
    // refresh before the next draw so atlas descriptors and vertex/index buffers stay frame-coherent.
    scene.MarkTextLayerResourcesDirty(layer_id);
    return true;
}

bool wallpaper::SyncTextLayerEffectVisibility(Scene& scene, int32_t layer_id) {
    auto& state = *scene.FindTextLayerState(layer_id);
    const bool previous_padding = state.render_contract.UsesEffectPadding();
    state.render_contract.has_visible_authored_effects =
        scene.FindImageEffectLayer(layer_id)->HasVisibleEffects();
    // Only a change in the padding predicate alters text geometry. Intermediate effect toggles
    // still rebuild their destination sequence, but do not rerasterize unchanged glyphs. A padding
    // transition uses the ordinary layout path so meshes, card size, cameras, interned targets and
    // authored effect FBO extents all update before the next submitted frame.
    if (previous_padding == state.render_contract.UsesEffectPadding()) {
        state.primitive->render_contract = state.render_contract;
        // The shaped geometry can stay unchanged while effect counts rerun target setup.
        // Revisit current FBO extents and authored clears without rebuilding glyph pages.
        UpdateTextLayerBridgeBackingInternal(scene, layer_id, state, true);
        return true;
    }
    LOG_INFO("SceneTextEffectPaddingChange: layer=%d enabled=%s",
             layer_id, state.render_contract.UsesEffectPadding() ? "true" : "false");
    return RebuildTextLayerSceneLayout(scene, layer_id);
}
