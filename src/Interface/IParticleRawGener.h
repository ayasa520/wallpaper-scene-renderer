#pragma once
#include <span>
#include <memory>
#include <functional>
#include <string_view>

#include "Particle/Particle.h"
#include "Particle/ParticleRenderPlan.h"
#include "Scene/SceneMesh.h"

namespace wallpaper
{
struct ParticleRawGenSpec {
    float* lifetime;
};
using ParticleRawGenSpecOp = std::function<void(const Particle&, const ParticleRawGenSpec&)>;

class ParticleInstance;
struct ParticleRenderOutput;
class IParticleRawGener {
public:
    IParticleRawGener()          = default;
    virtual ~IParticleRawGener() = default;

    virtual void GenGLData(std::span<const std::unique_ptr<ParticleInstance>>,
                           const ParticleRawGenSpecOp&, const ParticleRenderOutput&,
                           std::string_view object_name, float alpha_multiplier) = 0;
};
} // namespace wallpaper
