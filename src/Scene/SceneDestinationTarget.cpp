#include "Scene/SceneDestinationTarget.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

#include "Scene/SceneImageEffectLayer.h"
#include "SpecTexs.hpp"
#include "Utils/Logging.h"

namespace wallpaper
{

int32_t ClampDestinationRenderTargetExtent(int32_t extent) {
    return std::max(kMinDestinationRenderTargetExtent, extent);
}

std::array<int32_t, 2> ResolveCardDestinationExtent(std::array<float, 2> card_size) {
    // Resource setup reads the current card dimensions, ceils each axis, then applies the
    // destination minimum. This calculation is only selected by the source policy established by
    // the parser; changing a displayed card must not change a source-texture or shape pixel
    // extent.
    return { ClampDestinationRenderTargetExtent(static_cast<int32_t>(std::ceil(card_size[0]))),
             ClampDestinationRenderTargetExtent(static_cast<int32_t>(std::ceil(card_size[1]))) };
}

std::array<int32_t, 2> ResolveTextDestinationExtent(std::array<float, 2> layout_size) {
    // Text destination sizing truncates the shaped float bounds (including conditional padding)
    // before the shared allocator applies minimum four. Image cards use ceil instead; glyph
    // raster density does not redefine this pixel contract.
    return { ClampDestinationRenderTargetExtent(static_cast<int32_t>(layout_size[0])),
             ClampDestinationRenderTargetExtent(static_cast<int32_t>(layout_size[1])) };
}

std::array<int32_t, 2> ResolveShapeDestinationExtent(std::array<int32_t, 2> canvas_size) {
    // Shape destination setup obtains integer canvas halves independently of its current card
    // geometry and material control-point positions.
    return { ClampDestinationRenderTargetExtent(canvas_size[0] / 2),
             ClampDestinationRenderTargetExtent(canvas_size[1] / 2) };
}

std::array<int32_t, 2> ResolveEffectRenderTargetReferenceExtent(
    std::array<float, 2> source_extent, std::array<uint16_t, 2> authored_extent, uint16_t fit) {
    constexpr uint16_t max_authored_extent = 4096;
    int32_t width = authored_extent[0] <= max_authored_extent
        ? authored_extent[0] : static_cast<int32_t>(source_extent[0]);
    int32_t height = authored_extent[1] <= max_authored_extent
        ? authored_extent[1] : static_cast<int32_t>(source_extent[1]);
    if (fit <= max_authored_extent) {
        // Fit limits the longer selected axis; it never enlarges a smaller source. Preserve the
        // float ratio followed by multiplication and truncation, before the target's divisor is
        // applied. Keeping reference selection separate also lets a shared target retain its
        // first creator's divisor when a different owner reruns setup.
        if (width >= height) {
            const auto longer = std::min<int32_t>(width, fit);
            const float ratio = static_cast<float>(height) / static_cast<float>(width);
            height = static_cast<int32_t>(ratio * static_cast<float>(longer));
            width = longer;
        } else {
            const auto longer = std::min<int32_t>(height, fit);
            const float ratio = static_cast<float>(width) / static_cast<float>(height);
            width = static_cast<int32_t>(ratio * static_cast<float>(longer));
            height = longer;
        }
    }
    return { width, height };
}

static std::array<int32_t, 2> ResolveScaledRenderTargetExtent(
    std::array<int32_t, 2> reference_extent, uint32_t divisor) {
    return { std::max(2, reference_extent[0] / static_cast<int32_t>(divisor)),
             std::max(2, reference_extent[1] / static_cast<int32_t>(divisor)) };
}

SceneRenderTarget SceneRenderTarget::FromReferenceExtent(
    std::array<i32, 2> extent, uint32_t divisor) {
    const auto physical = ResolveScaledRenderTargetExtent(extent, divisor);
    return SceneRenderTarget {
        .width = physical[0],
        .height = physical[1],
        .mapWidth = physical[0],
        .mapHeight = physical[1],
        .reference_extent = extent,
        .resolution_divisor = divisor,
    };
}

bool SceneRenderTarget::ResizeReferenceExtent(std::array<i32, 2> extent) {
    if (reference_extent == extent) return false;
    const auto physical = ResolveScaledRenderTargetExtent(extent, resolution_divisor);
    reference_extent = extent;
    width = mapWidth = physical[0];
    height = mapHeight = physical[1];
    ++allocation_revision;
    return true;
}

TextureSample DestinationRenderTargetSampler(bool point_sampled, bool clamp_uvs) {
    const auto wrap = clamp_uvs ? TextureWrap::CLAMP_TO_EDGE : TextureWrap::REPEAT;
    const auto filter = point_sampled ? TextureFilter::NEAREST : TextureFilter::LINEAR;
    // A destination inherits the requested filtering and addressing, but it is a new
    // rendered image. Do not carry file-image anisotropy across the source/target boundary.
    return TextureSample { wrap, wrap, filter, filter, false };
}

std::string SceneDestinationRenderTargetBaseName(int32_t width, int32_t height,
                                                 const TextureSample& sampler, size_t slot) {
    // Shared destination targets are fixed-size images: a layer whose source is the output
    // framebuffer takes that framebuffer's pixel size at load, so two layers that resolve to the
    // same pixel size legitimately share one backing image. There is no separate screen-following
    // identity.
    const char filter = sampler.magFilter == TextureFilter::NEAREST ? 'n' : 'b';
    const char wrap = sampler.wrapS == TextureWrap::CLAMP_TO_EDGE ? 'c' : 'r';
    return "sc." + std::to_string(ClampDestinationRenderTargetExtent(width)) + "." +
           std::to_string(ClampDestinationRenderTargetExtent(height)) + "." + filter + wrap +
           std::to_string(slot);
}

static std::array<std::string, 2> SceneDestinationRenderTargetNames(
    const Scene& scene, int32_t layer_id, int32_t parent_id, bool private_output,
    const SceneRenderTarget& target) {
    // A native-size layer and an enlarged one can share the same source.
    // Their scratch slots must remain distinct throughout graph preparation.
    const auto shared_name = [&](size_t slot) {
        auto name = SceneDestinationRenderTargetBaseName(
            target.width, target.height, target.sample, slot);
        if (target.RequestsColorUpscale()) name += ".2x";
        return name;
    };
    std::array<std::string, 2> names {
        private_output ? GenImageLayerCompositeTex(layer_id) : shared_name(0),
        shared_name(1),
    };
    std::array<uint32_t, 2> ancestor_collisions {};
    std::unordered_set<int32_t> visited;

    // A passthrough parent's source target remains live while its children draw. Compare the
    // complete candidate prefix, including sampler and slot, against that active destination.
    // An ancestor may itself already have a collision suffix: exact equality would miss it and
    // make the third nesting level overwrite its parent. Count every matching ancestor before
    // appending the depth, independently for each slot. Siblings can still share scratch images.
    while (parent_id != 0 && visited.insert(parent_id).second) {
        const auto* parent = scene.FindSceneObject(parent_id);
        if (parent != nullptr && parent->Passthrough()) {
            if (const auto* effect_layer = scene.FindImageEffectLayer(parent_id)) {
                for (size_t slot = private_output ? 1 : 0; slot < names.size(); ++slot) {
                    if (effect_layer->SourceTarget().starts_with(names[slot])) {
                        ancestor_collisions[slot]++;
                    }
                }
            }
        }

        parent_id = parent != nullptr ? parent->ParentId() : 0;
    }

    for (size_t index = 0; index < names.size(); index++) {
        if (ancestor_collisions[index] != 0) {
            names[index] += std::to_string(ancestor_collisions[index]);
        }
    }
    return names;
}

static void RemoveReleasedDestinationRegistration(Scene& scene, const std::string& name) {
    const auto previous = scene.renderTargets.find(name);
    if (previous == scene.renderTargets.end() || !previous->second.destination_released) return;
    // The retained descriptor belongs only to existing samplers. A writer registering this name
    // must start with its own descriptor and replace the sampled allocation at the next GPU-safe
    // preparation boundary. Do not cancel this release when the name gains a new owner.
    scene.renderTargets.erase(previous);
    scene.pendingRenderTargetReleaseKeys.insert(name);
}

std::array<std::string, 2> ResolveSceneDestinationRenderTargets(
    Scene& scene, int32_t layer_id, int32_t parent_id, bool private_output,
    const SceneRenderTarget& target) {
    const auto names = SceneDestinationRenderTargetNames(
        scene, layer_id, parent_id, private_output, target);
    // End the old slot lifetimes before looking up any replacement. When the last owner reruns
    // setup with the same name, the lookup must see a new descriptor and a fresh allocation;
    // another retained owner keeps the shared descriptor alive throughout the operation.
    scene.ReleaseLayerDestinationTargets(layer_id);
    for (size_t slot = 0; slot < names.size(); ++slot) {
        if (private_output && slot == 0) {
            RemoveReleasedDestinationRegistration(scene, names[slot]);
            // Private output allocates an independent render target in owner slot zero. Its
            // identity must survive unrelated equal-sized layers and graph lifetime reuse. A
            // re-layout creates a replacement at the new extent under the same owner name;
            // invalidate that one GPU resource instead of treating the name as an intern hit.
            auto private_target = target;
            private_target.allowReuse = false;
            private_target.destination_released = false;
            const auto [_, inserted] = scene.renderTargets.insert_or_assign(
                names[slot], private_target);
            if (!inserted) scene.MarkRenderTargetResourcesDirty(names[slot]);
            LOG_INFO("ScenePrivateDestinationTarget: layer=%d target='%s' extent=%dx%d "
                     "recreated=%s",
                     layer_id, names[slot].c_str(), target.width, target.height,
                     inserted ? "false" : "true");
        } else {
            InternNamedRenderTarget(scene, names[slot], target);
        }
    }
    scene.RetainLayerDestinationTargets(layer_id, names);
    return names;
}

void Scene::RetainLayerDestinationTargets(int32_t layer_id,
                                           std::array<std::string, 2> targets) {
    for (const auto& name : targets) ++m_destination_target_references[name];
    m_layer_destination_targets.emplace(layer_id, std::move(targets));
}

void Scene::QueueDestinationChange(int32_t layer_id, const std::array<std::string, 2>& previous) {
    if (renderGraphTopologyDirty) return;
    const auto& current = m_layer_destination_targets.at(layer_id);
    for (size_t i = 0; i < current.size(); ++i) {
        if (previous[i] != current[i]) MarkRenderTargetResourcesDirty(current[i]);
    }
    // Multiple script writes before recording share one compiled starting point.
    auto [it, inserted] = pendingDestinationChanges.try_emplace(layer_id);
    if (inserted) it->second.previous = previous;
    it->second.current = current;
}

std::optional<StringMap<std::string>> Scene::DestinationRenames() const {
    // Layers can exchange sizes, or several owners of one image can resize it
    // together. Each original group must move to exactly one distinct target.
    StringMap<std::string> names;
    std::unordered_map<std::string_view, size_t> incoming;
    for (const auto& [_, change] : pendingDestinationChanges) {
        for (size_t i = 0; i < change.current.size(); ++i) {
            const auto& from = change.previous[i];
            const auto& to = change.current[i];
            if (from == to) continue;
            const auto [entry, new_group] = names.try_emplace(from, to);
            if (entry->second != to) return std::nullopt;
            auto& count = incoming[to];
            if (new_group && count != 0) return std::nullopt;
            ++count;
        }
    }

    // Compare with the final scene after all callbacks. An owner outside the
    // exchange retaining either name would split or merge a group.
    for (const auto& [from, to] : names) {
        const auto refs = m_destination_target_references.find(to);
        if (refs == m_destination_target_references.end() || refs->second != incoming.at(to))
            return std::nullopt;
        if (m_destination_target_references.contains(from) && !incoming.contains(from))
            return std::nullopt;
    }
    return names;
}

void Scene::ReleaseLayerDestinationTargets(int32_t layer_id) {
    const auto owner = m_layer_destination_targets.extract(layer_id);
    if (owner.empty()) return;
    for (const auto& name : owner.mapped()) {
        auto reference = m_destination_target_references.find(name);
        const auto remaining = --reference->second;
        if (remaining != 0) continue;
        m_destination_target_references.erase(reference);
        // End named-allocation eligibility synchronously, independently of the retained sampling
        // descriptor. Existing material readers can outlive the destination owner; the census
        // releases their image only after those readers end. A same-name allocation explicitly
        // removes this retired descriptor before interning, even within this callback batch.
        renderTargets.at(name).destination_released = true;
        pendingRenderTargetRetirementKeys.insert(name);
        // Ending the allocation lifetime invalidates its writers and samplers.
        // The owner knows whether reselecting the slots also changes pass bindings.
        MarkRenderTargetResourcesDirty(name);
        LOG_INFO("SceneDestinationRelease: layer=%d target='%s' references=%zu",
                 layer_id, name.c_str(), remaining);
    }
}

const SceneRenderTarget& InternNamedRenderTarget(Scene& scene, const std::string& name,
                                                 SceneRenderTarget target) {
    RemoveReleasedDestinationRegistration(scene, name);
    target.destination_released = false;
    // `try_emplace` makes the first-registration rule explicit and prevents a later hidden
    // language branch from silently replacing the descriptor shared by an earlier branch.
    const auto [it, inserted] = scene.renderTargets.try_emplace(name, target);
    // Storage retention is a requirement of every user of the shared name, independent
    // of which declaration supplied its dimensions. A seed-only effect can register a
    // transient target before a feedback effect requests the same image. Once any caller
    // needs retained contents, neither final-reader release nor a later transient
    // declaration may return that image to the reusable pool between submissions.
    it->second.allowReuse = it->second.allowReuse && target.allowReuse;
    if (! inserted &&
        (it->second.width != target.width || it->second.height != target.height ||
         it->second.ContentWidth() != target.ContentWidth() ||
         it->second.ContentHeight() != target.ContentHeight())) {
        LOG_INFO("SceneNamedRenderTargetIntern: name='%s' first-size=%dx%d first-map=%dx%d "
                 "ignored-size=%dx%d ignored-map=%dx%d",
                 name.c_str(),
                 it->second.width,
                 it->second.height,
                 it->second.ContentWidth(),
                 it->second.ContentHeight(),
                 target.width,
                 target.height,
                 target.ContentWidth(),
                 target.ContentHeight());
    }
    return it->second;
}

} // namespace wallpaper
