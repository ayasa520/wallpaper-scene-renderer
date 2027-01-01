#pragma once
#include <memory>

namespace wallpaper
{

class Scene;
namespace rg
{
class RenderGraph;
}

void UpdateImageColorUpscaling(Scene&);
bool TransparentLayerOrderChanged(const Scene&);
bool RetargetLayerDestinations(const Scene&, rg::RenderGraph&);
std::unique_ptr<rg::RenderGraph> sceneToRenderGraph(Scene&);
std::unique_ptr<rg::RenderGraph> sceneToPipelineWarmupRenderGraph(Scene&);
} // namespace wallpaper
