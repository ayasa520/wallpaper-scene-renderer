#include "SceneImageSource.h"
#include "ImageCard.hpp"

#include "Scene.h"
#include "SceneCamera.h"
#include "SceneImageEffectLayer.h"
#include "SceneMaterial.h"
#include "SceneMesh.h"
#include "SceneNode.h"
#include "SceneObject.h"
#include "SpecTexs.hpp"
#include "WPImageAlignment.hpp"
#include "Utils/Logging.h"

namespace wallpaper
{
SceneImageSource::SceneImageSource(SceneObject& owner, std::shared_ptr<SceneNode> node,
                                   const SceneMesh& source_mesh, Policy policy,
                                   std::optional<Metadata> metadata, ImageCardMapping mapping)
    : m_owner(owner), m_node(std::move(node)), m_material(source_mesh.SharedMaterial()),
      m_source_mesh(std::make_unique<SceneMesh>()), m_policy(policy),
      m_metadata(metadata ? std::move(*metadata) : Metadata {}), m_mapping(mapping) {
    m_source_mesh->ChangeMeshDataFrom(source_mesh);
}

SceneImageSource::~SceneImageSource() = default;

ImageCardMapping SceneImageSource::Metadata::CardMapping(ImageCardInset inset) const {
    if (sprite) return {};
    return ResolveImageCardMapping(padded ? static_cast<float>(allocation_size[0]) : content_size[0],
                                   padded ? static_cast<float>(allocation_size[1]) : content_size[1],
                                   content_size[0], content_size[1], inset);
}

void SceneImageSource::SetSourceCoordinates(const std::array<float, 8>& coordinates) {
    m_source_mesh->GetVertexArray(0).SetVertex(WE_IN_TEXCOORD, coordinates);
    m_source_mesh->SetDirty();
    m_node->Mesh()->SetDirty();
}

void SceneImageSource::SelectPrivateDraw(bool enabled) {
    if (!m_policy.crop_card_uvs || m_private_draw == enabled) return;
    m_private_draw = enabled;
    // An effect can be hidden or re-enabled without changing the texture.
    // Keep the same vertex storage so script-driven card sizes survive either route.
    if (m_mapping.source != m_mapping.direct)
        SetSourceCoordinates(enabled ? m_mapping.source : m_mapping.direct);
}

void SceneImageSource::UpdateMapping(const Metadata& metadata) {
    if (!m_policy.crop_card_uvs) return;
    const auto next = metadata.CardMapping(m_policy.inset);
    const auto& current_uvs = m_private_draw ? m_mapping.source : m_mapping.direct;
    const auto& next_uvs = m_private_draw ? next.source : next.direct;
    if (current_uvs != next_uvs) SetSourceCoordinates(next_uvs);
    if (m_policy.generated_output_card && m_mapping.output != next.output) {
        const auto& layer = m_owner.ImageEffectLayer();
        layer->FinalMesh().GetVertexArray(0).SetVertex(WE_IN_TEXCOORD, next.output);
        layer->FinalMesh().SetDirty();
        layer->SyncResolvedOutputMesh();
    }
    m_mapping = next;
}

std::optional<SceneImageSource::Metadata> SceneImageSource::ResolveMetadata(
    const Scene& scene, std::string_view name) {
    Metadata result;
    result.texture_key = name;
    if (const auto it = scene.textures.find(result.texture_key); it != scene.textures.end()) {
        const auto& texture = it->second;
        result.allocation_size = { texture.width, texture.height };
        result.content_size = texture.isSprite
            ? std::array { texture.spriteAnim.Frames().front().width,
                           texture.spriteAnim.Frames().front().height }
            : std::array { static_cast<float>(texture.mapWidth),
                           static_cast<float>(texture.mapHeight) };
        result.sample = texture.sample;
        result.sprite = texture.isSprite;
        result.padded = texture.mipmap_larger;
    } else if (const auto it = scene.renderTargets.find(result.texture_key);
               it != scene.renderTargets.end()) {
        const auto& target = it->second;
        result.allocation_size = { target.width, target.height };
        result.content_size = { static_cast<float>(target.ContentWidth()),
                                static_cast<float>(target.ContentHeight()) };
        result.sample = target.sample;
        result.padded = true;
    } else {
        return std::nullopt;
    }
    result.display_size = result.content_size;
    return result;
}

std::optional<SceneImageSource::Metadata> SceneImageSource::ResolveMetadata(
    const Scene& scene, const SceneMaterial& material) {
    if (material.textures.empty()) return std::nullopt;
    auto result = ResolveMetadata(scene, material.Texture(0));
    if (!result) return result;

    // System replacements carry a material reference size independently of the primary
    // texture's sampling metadata. Resolve active slots in authored order: the last successful
    // replacement supplies the material size. An absent system value has no size override, and
    // a keepAspect binding deliberately uses its selected image's dimensions. Retaining both
    // sizes in this snapshot lets autosize update display geometry without resizing the private
    // texture-space card, changing source UVs, or losing same-key resource refresh detection.
    for (usize slot = 0; slot < material.textures.size(); ++slot) {
        const auto reference = material.systemTextureReferences.find(slot);
        if (reference == material.systemTextureReferences.end()) continue;
        const auto binding = material.systemTextureBindings.find(slot);
        if (binding == material.systemTextureBindings.end() || binding->second->empty()) continue;
        const auto selected = ResolveMetadata(scene, material.Texture(slot));
        if (!selected) continue;
        result->display_size = reference->second.keepAspect
            ? std::array {
                static_cast<float>(static_cast<uint16_t>(static_cast<int32_t>(selected->content_size[0]))),
                static_cast<float>(static_cast<uint16_t>(static_cast<int32_t>(selected->content_size[1]))),
            }
            : reference->second.size;
    }
    return result;
}

std::string_view SceneImageSource::TextureName() const {
    return m_material->textures.empty() ? std::string_view {} : m_material->Texture(0);
}

void SceneImageSource::ApplyAutosize(Scene& scene, const Metadata& metadata) {
    if (!m_policy.autosize) return;
    auto& state = *m_owner.ImageRuntimeState();
    // A replacement sprite sizes the display card from one frame, not the atlas allocation
    // or a system texture's material reference size. The retained source and publication
    // geometry must follow this size before the new texture-space destination is selected.
    const auto& size = metadata.sprite ? metadata.content_size : metadata.display_size;
    if (state.size == size) return;

    LOG_INFO("SceneImageAutosize: layer=%d texture='%s' previous=[%.3f %.3f] "
             "size=[%.3f %.3f] allocation=[%d %d] content=[%.3f %.3f]",
             m_owner.Id(), metadata.texture_key.c_str(), state.size[0], state.size[1],
             size[0], size[1], metadata.allocation_size[0], metadata.allocation_size[1],
             metadata.content_size[0], metadata.content_size[1]);
    // Generated display cards share these bytes with their direct/source consumers. Their
    // logical size does not resize the private texture-space card or an imported mesh, and the
    // authored origin remains the pivot while alignment follows the new display dimensions.
    const auto resize_card = [&](SceneMesh& mesh) {
        mesh.GetVertexArray(0).SetVertex(WE_IN_POSITION, ImageCardPositions(size[0], size[1]));
        mesh.SetDirty();
    };
    resize_card(*m_source_mesh);
    // Static passes consult the drawable wrapper's dirty flag before uploading shared payloads.
    // Invalidating only the retained source wrapper updates CPU readback but leaves a direct
    // image drawing its old GPU vertices. Dynamic consumers still use the shared revision.
    m_node->Mesh()->SetDirty();
    state.size = size;
    if (!m_owner.Path().deformation)
        m_node->SetAlignmentOffset(ResolveImageAlignmentOffset(state.alignment, size));
    if (const auto& layer = m_owner.ImageEffectLayer()) {
        layer->SetCardSize(size);
        if (!m_owner.Path().deformation) resize_card(layer->FinalMesh());
        layer->SyncResolvedOutputMesh();
        // The private prelighting projection is refreshed from destination resources by the
        // effect bridge. An ordinary source projection instead spans the resized display card.
        if (!layer->UsesPrelightingSource()) {
            const float half_width = size[0] * 0.5f;
            const float half_height = size[1] * 0.5f;
            scene.cameras.at(layer->BridgeCameraName())->SetOrthographicViewRect(
                -half_width, half_width, -half_height, half_height);
        }
    }
    scene.MarkRenderGraphResourcesDirty();
}

void SceneImageSource::CompleteInitialTexture(Scene& scene) {
    if (auto metadata = ResolveMetadata(scene, *m_material)) {
        // Forward references complete after every owner has materialized. Apply their initial
        // logical size before destination setup remembers this descriptor as the applied state.
        ApplyAutosize(scene, *metadata);
        UpdateMapping(*metadata);
        m_metadata = std::move(*metadata);
    }
}

void SceneImageSource::Refresh(Scene& scene) {
    if (!m_policy.observe_changes) return;
    auto next = ResolveMetadata(scene, *m_material);
    if (!next || m_metadata == *next) return;

    // A changed key or descriptor is a texture setup boundary. Copy it before destination
    // interning can rehash the scene tables, and leave unchanged metadata entirely inert so
    // script-written sizes and target history survive unrelated resource-only updates.
    ApplyAutosize(scene, *next);
    UpdateMapping(*next);
    if (const auto& layer = m_owner.ImageEffectLayer()) {
        layer->RefreshSourceTexture(scene, m_metadata, *next);
    }
    m_metadata = std::move(*next);
}
} // namespace wallpaper
