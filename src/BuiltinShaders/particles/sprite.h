#include "common_particles.h"
#include "particles/project.h"

float vividBillboardAspect() {
#if SPRITESHEET
    return g_RenderVar1.w;
#else
    return g_Texture0Resolution.y / g_Texture0Resolution.x;
#endif
}

void vividBillboardBasis(vec3 center, vec3 motion, vec3 angles, out vec3 u, out vec3 v) {
#if TRAILRENDERER
    ComputeParticleTrailTangents(center, motion, u, v);
#else
    ComputeParticleTangents(angles, u, v);
#endif
}
