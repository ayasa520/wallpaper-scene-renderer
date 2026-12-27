#include "Fs/VFS.h"
#include "WPMaterial.h"
#include "WPEffectInput.hpp"
#include "Utils/Diagnostics.h"

#include <algorithm>
#include <cstdlib>
#include <initializer_list>
#include <string_view>

using namespace wallpaper::wpscene;

namespace
{
// Some effect libraries allow a trailing comma after the final object
// member or array element. Only retry rejected JSON. Keep punctuation in
// strings (including embedded scripts) and comments intact.
bool RemoveTrailingCommas(std::string& text) {
    bool edited = false;
    size_t comma = std::string::npos;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '/' && i + 1 < text.size()) {
            if (text[i + 1] == '/') {
                i = text.find_first_of("\r\n", i + 2);
                if (i == std::string::npos) break;
                continue;
            }
            if (text[i + 1] == '*') {
                i = text.find("*/", i + 2);
                if (i == std::string::npos) break;
                ++i;
                continue;
            }
        }
        if (c == '"') {
            while (++i < text.size() && text[i] != '"') {
                if (text[i] == '\\') ++i;
            }
        } else if ((c == ']' || c == '}') && comma != std::string::npos) {
            text[comma] = ' ';
            edited = true;
        }
        comma = c == ',' ? i : std::string::npos;
    }
    return edited;
}

nlohmann::json MergeMaterialPassInput(const nlohmann::json& base,
                                     const nlohmann::json& override) {
    // Resolve authored material inputs while their JSON types are still available. Null
    // children preserve the base, but empty strings remain selected values. Same-kind
    // containers merge recursively and retain untouched members or trailing array entries.
    // When a container replaces another kind, copy each admitted child directly, including
    // any nested nulls it contains; recursively merging into an empty container would change
    // that input. This operation is independent of the material fields currently supported.
    auto merged = base;
    const nlohmann::json absent;
    const bool same_kind = base.type() == override.type();
    if (override.is_object()) {
        if (!same_kind) merged = nlohmann::json::object();
        for (const auto& [name, value] : override.items()) {
            if (value.is_null()) continue;
            if (same_kind) {
                const auto found = base.find(name);
                merged[name] = MergeMaterialPassInput(found != base.end() ? *found : absent, value);
            } else {
                merged[name] = value;
            }
        }
    } else if (override.is_array()) {
        if (!same_kind) merged = nlohmann::json::array();
        for (std::size_t index = 0; index < override.size(); ++index) {
            const auto& value = override[index];
            if (value.is_null()) continue;
            merged[index] = same_kind
                ? MergeMaterialPassInput(index < base.size() ? base[index] : absent, value)
                : value;
        }
    } else {
        merged = override;
    }
    return merged;
}

void ReadMaterialEnum(const nlohmann::json& json, std::string_view name,
                      std::initializer_list<std::string_view> choices, std::string& value) {
    const auto entry = json.find(name);
    if (entry == json.end()) return;

    // Static raster entries consume their own literal JSON value, not a dynamic property's
    // value/user wrapper. Omission preserves the initialized state; a present non-string or
    // unrecognized spelling selects the first enum entry. In particular, those two cases
    // differ for depth state. Compare the entire stored string so embedded NUL bytes are not
    // mistaken for the end of a valid name, and do not apply live script string conversion.
    const std::string_view text =
        entry->is_string() ? entry->get_ref<const std::string&>() : std::string_view {};
    const auto selected = std::find(choices.begin(), choices.end(), text);
    value = selected == choices.end() ? *choices.begin() : *selected;
}

void TraceMaterialRenderState(const nlohmann::json& json, const WPMaterial& material) {
    if (!wallpaper::diagnostics::Options().trace_material_state) return;

    // Keep raw entry types and omitted keys visible next to the selected material state.
    // The draw trace records effective owner state separately, including depth-write changes
    // required by transparent model draws; those must not overwrite the parsed material.
    auto authored = nlohmann::json::object();
    for (const auto* name : { "blending", "cullmode", "depthtest", "depthwrite", "alphawriting" }) {
        if (const auto entry = json.find(name); entry != json.end()) authored[name] = *entry;
    }
    LOG_INFO("SceneMaterialColdState: shader='%s' authored=%s blending='%s' cullmode='%s' "
             "depthtest='%s' depthwrite='%s' alphawriting='%s'",
             material.shader.c_str(), authored.dump().c_str(), material.blending.c_str(),
             material.cullmode.c_str(), material.depthtest.c_str(), material.depthwrite.c_str(),
             material.alphawriting.c_str());
}
} // namespace

bool WPMaterialPassBindItem::FromJson(const nlohmann::json& json, const nlohmann::json& combos) {
    if (!json.is_object()) return false;
    const auto authored_name = json.find("name");
    const auto authored_index = json.find("index");
    // A binding is a literal routing record. Exclude malformed or conditional records
    // before name resolution, so an optional input cannot reference a target that the same
    // effect instance excluded. Rejected records leave the material's authored slot intact.
    if (authored_name == json.end() || !authored_name->is_string() ||
        authored_index == json.end() || !authored_index->is_number() ||
        !MatchesEffectConditions(json, combos)) return false;
    name = authored_name->get<std::string>();
    index = ReadEffectInteger(*authored_index);
    return true;
}

bool WPUserTextureBinding::FromJson(const nlohmann::json& json) {
    if (json.is_string()) {
        GET_JSON_VALUE(json, name);
        return ! name.empty();
    }

    if (! json.is_object()) return false;

    GET_JSON_NAME_VALUE_NOWARN(json, "name", name);
    GET_JSON_NAME_VALUE_NOWARN(json, "type", type);
    if (const auto entry = json.find("keepaspect"); entry != json.end() && entry->is_boolean()) {
        keepaspect = entry->get<bool>();
    }
    return ! name.empty();
}


bool WPMaterialPass::FromJson(const nlohmann::json& json, const nlohmann::json& combos) {
    GET_JSON_NAME_VALUE_NOWARN(json, "target", target);
    GET_JSON_NAME_VALUE_NOWARN(json, "compose", compose);
    const auto bindings = json.find("bind");
    if (bindings != json.end() && bindings->is_array()) {
        for(const auto& jB:*bindings) {
            WPMaterialPassBindItem bindItem;
            if (bindItem.FromJson(jB, combos)) bind.push_back(std::move(bindItem));
        }
    }
    return true;
}

bool WPMaterial::FromJson(const nlohmann::json& json, const nlohmann::json& pass_override) {
    if (!json.contains("passes") || !json.at("passes").is_array() ||
        json.at("passes").empty() || !json.at("passes").at(0).is_object()) {
        LOG_ERROR("material no data");
        return false;
    }
    const auto& base = json.at("passes").at(0);
    // Only an object is a material-instance override. Decode the selected input once, before
    // owner preparation can add program state such as skinning or direct shape drawing.
    const auto jContent = pass_override.is_object() ? MergeMaterialPassInput(base, pass_override)
                                                    : base;
    if (wallpaper::diagnostics::Options().trace_material_state) {
        LOG_INFO("SceneMaterialPassInput: base=%s override=%s resolved=%s",
                 base.dump().c_str(), pass_override.dump().c_str(), jContent.dump().c_str());
    }
    if (const auto entry = jContent.find("usertexturereference"); entry != jContent.end()) {
        usertexturereference = *entry;
    }
    if (!jContent.contains("shader") || !jContent.at("shader").is_string() ||
        jContent.at("shader").get_ref<const std::string&>().empty()) {
        LOG_ERROR("material no shader");
        return false;
    }
    ReadMaterialEnum(jContent, "blending",
                     { "normal", "translucent", "additive", "alphatocoverage" }, blending);
    ReadMaterialEnum(jContent, "cullmode", { "normal", "nocull" }, cullmode);
    ReadMaterialEnum(jContent, "alphawriting", { "default", "disabled", "enabled" }, alphawriting);
    ReadMaterialEnum(jContent, "depthtest", { "disabled", "enabled" }, depthtest);
    ReadMaterialEnum(jContent, "depthwrite", { "disabled", "enabled" }, depthwrite);
	GET_JSON_NAME_VALUE(jContent, "shader", shader);
    TraceMaterialRenderState(jContent, *this);
    if(jContent.contains("textures")) {
        for(const auto& jT:jContent.at("textures")) {
            std::string tex;
            if(!jT.is_null())
                GET_JSON_VALUE(jT, tex);
            textures.push_back(tex);
        }
    }
    if (jContent.contains("usertextures")) {
        for (const auto& jT : jContent.at("usertextures")) {
            WPUserTextureBinding binding;
            if (! jT.is_null())
                binding.FromJson(jT);
            usertextures.push_back(binding);
        }
    }
    if(jContent.contains("constantshadervalues")) {
        for(const auto& jC:jContent.at("constantshadervalues").items()) {
            constantshadervalues[jC.key()] = jC.value();
        }
    }
    if(jContent.contains("usershadervalues")) {
        for(const auto& jC:jContent.at("usershadervalues").items()) {
            std::string name;
            std::string value;
            GET_JSON_VALUE(jC.key(), name);
            GET_JSON_VALUE(jC.value(), value);
            usershadervalues[name] = value;
        }
    }
    if(jContent.contains("combos")) {
        for(const auto& jC:jContent.at("combos").items()) {
            std::string name;
            int32_t value;
            GET_JSON_VALUE(jC.key(), name);
            GET_JSON_VALUE(jC.value(), value);
            combos[name] = value;
        }
    }
    return true;
}

namespace wallpaper::wpscene
{
bool ReadAssetObject(fs::VFS& vfs, std::string_view path, nlohmann::json& definition) {
    auto file = vfs.Open(path);
    if (!file) return false;
    // Layer and model materials can carry developer comments. Both paths
    // use the same JSON dialect and report the failing virtual file once.
    auto text = file->ReadAllStr();
    definition = nlohmann::json::parse(text, nullptr, false, true);
    if (definition.is_discarded() && RemoveTrailingCommas(text))
        definition = nlohmann::json::parse(text, nullptr, false, true);
    if (definition.is_object()) return true;
    vfs.ReportInvalidFile(path);
    LOG_ERROR("Invalid scene asset: %.*s", static_cast<int>(path.size()), path.data());
    return false;
}

bool LoadMaterialAsset(fs::VFS& vfs, std::string_view path, WPMaterial& material,
                       const nlohmann::json& instance) {
    nlohmann::json definition;
    if (!ReadAssetObject(vfs, path, definition)) return false;
    WPMaterial pass;
    if (!pass.FromJson(definition, instance)) {
        vfs.ReportInvalidFile(path);
        return false;
    }
    material = std::move(pass);
    return true;
}
} // namespace wallpaper::wpscene
