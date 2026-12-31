#pragma once
#include "Core/MapSet.hpp"
#include "RenderGraph/Pass.hpp"
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
#include <string>
#include <string_view>
#include <algorithm>
#include <unordered_set>

namespace wallpaper
{

class Scene;

namespace vulkan
{

class Device;
class CompositionTarget;
class RenderingResources;
class Resource;

class VulkanPass : public rg::Pass {
public:
    VulkanPass()                                                     = default;
    virtual ~VulkanPass()                                            = default;
    virtual void prepare(Scene&, const Device&, RenderingResources&) = 0;
    // Resource-only render-graph refreshes keep the pass topology and compiled pipelines alive,
    // and only need each pass to rebind texture-cache-backed images or recreate size-dependent
    // framebuffers. The default implementation is intentionally empty so passes without external
    // GPU resources can stay prepared and skip all extra work on minute-level text updates.
    virtual void refreshResources(Scene&, const Device&, RenderingResources&) {}
    virtual void dropOutputFramebuffers() {}
    // Passes write their current CPU-side uniforms and dynamic vertex/index bytes into the shared
    // staging buffer here. VulkanRender calls this hook in render-graph order before recording the
    // frame's staging-buffer upload, so every draw in the submit observes the state produced for the
    // same frame instead of a previous-frame value or an uninitialized dynamic subrange.
    virtual void updateBeforeUpload() {}
    // Imported image replacement is an input-descriptor operation. It must not reuse the broader
    // resource refresh hook, because that hook is also allowed to rotate render-target images and
    // recreate output framebuffers. Media thumbnails can change every track while an effect's
    // ping-pong outputs remain unchanged, so keep the two resource lifecycles independent.
    virtual void refreshImportedTextureBindings(Scene&, const Device&) {}
    virtual void execute(const Device&, RenderingResources&)         = 0;
    virtual void destory(const Device&, RenderingResources&)         = 0;
    // Pipeline warm-up mirrors PSO precompilation in game engines: build immutable pipeline state
    // without binding pass-owned textures, framebuffers, or mesh buffers. A dynamically created
    // pass can therefore avoid delaying its first rendered frame on vkCreateGraphicsPipelines.
    virtual bool warmupPipeline(Scene&, const Device&, RenderingResources&) { return false; }
    virtual std::string residencyKey() const { return {}; }
    // Human-readable identity for frame profiling. Defaults to the residency key; passes that
    // know their scene node can add its authored name for readable reports.
    virtual std::string profileName() const { return residencyKey(); }
    virtual bool canReuseForResidency(const VulkanPass& next_pass) const;
    virtual void absorbResidencyGraphState(const VulkanPass&) {}
    // Called only for passes referencing the main target. Every such pass
    // must support the same rotating image or the entire graph stays local.
    virtual bool prepareComposition(const Device&, CompositionTarget&) const { return false; }
    virtual bool referencesRenderTarget(std::string_view) const { return false; }
    virtual bool referencesImportedTexture(std::string_view) const { return false; }
    virtual bool referencesTextLayer(int32_t) const { return false; }

    // Only ordinary layer draws can move a destination without recompiling.
    // Copies, feedback and other specialized passes opt out.
    struct LayerBindings {
        int32_t layer_id;
        std::string& output;
        std::span<std::string> inputs;
        std::span<std::string> releases;

        void rename(const StringMap<std::string>& names) const;
    };
    virtual std::optional<LayerBindings> layerBindings() { return std::nullopt; }

    bool referencesAnyRenderTarget(const std::unordered_set<std::string>& render_targets) const {
        // Selective resource refreshes are driven by render-target keys. A pass only needs to run
        // when it writes one of those targets or samples one of them through a descriptor; otherwise
        // its prepared framebuffer, descriptors, and mesh uploads remain valid for this frame.
        for (const auto& render_target : render_targets) {
            if (referencesRenderTarget(render_target)) return true;
        }
        return false;
    }

    bool referencesAnyImportedTexture(
        const std::unordered_set<std::string>& imported_textures) const {
        // Imported textures are descriptor inputs rather than render targets. Keep this dependency
        // class explicit so runtime image replacement refreshes only passes whose copied Vulkan
        // handles can become stale.
        for (const auto& imported_texture : imported_textures) {
            if (referencesImportedTexture(imported_texture)) return true;
        }
        return false;
    }

    bool referencesAnyTextLayer(const std::unordered_set<int32_t>& text_layer_ids) const {
        // Dynamic text updates can replace glyph atlas pages and meshes without touching any
        // render-target size. This pass-level hook lets the resource-refresh path update only the
        // TextPass that owns the changed layer instead of falling back to a full graph refresh.
        for (const auto text_layer_id : text_layer_ids) {
            if (referencesTextLayer(text_layer_id)) return true;
        }
        return false;
    }

    void addReleaseTexs(std::span<const std::string_view> texs) {
        for (const auto tex : texs) {
            if (tex.empty()) continue;

            // Render-graph compilation owns the release list as declarative lifecycle metadata. Keep
            // this append operation idempotent so repeated graph assignment or duplicate final-read
            // edges cannot make one pass call TextureCache::MarkShareReady() more than once for the
            // same logical key.
            if (std::find(m_release_texs.begin(), m_release_texs.end(), tex) != m_release_texs.end()) {
                continue;
            }
            m_release_texs.emplace_back(tex);
        }
    }
    bool                         prepared() const { return m_prepared; }
    std::span<const std::string> releaseTexs() const { return m_release_texs; }
    void                         clearReleaseTexs() { m_release_texs.clear(); }

protected:
    std::span<std::string> releaseBindings() { return m_release_texs; }
    void setPrepared(bool v = true) { m_prepared = v; }
    void releaseFinalReadTexs(const Device& device) const;

private:
    bool                     m_prepared { false };
    std::vector<std::string> m_release_texs;
};
} // namespace vulkan
} // namespace wallpaper
