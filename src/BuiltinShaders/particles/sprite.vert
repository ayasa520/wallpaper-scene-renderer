attribute vec3 a_Position;
attribute vec4 a_Color;
attribute vec4 a_TexCoordVec4;
#if THICKFORMAT || TRAILRENDERER || SPRITESHEET
attribute vec4 a_TexCoordVec4C1;
#define VIVID_LIFE a_TexCoordVec4C1
#else
#define VIVID_LIFE CAST4(0.0)
#endif
#if GS_ENABLED
varying vec3 v_Spin;
varying vec4 v_Tint;
#if TRAILRENDERER || SPRITESHEET
varying vec4 v_Flight;
#endif

void main() {
    gl_Position = vec4(a_Position, a_TexCoordVec4.w);
    v_Spin = a_TexCoordVec4.xyz;
    v_Tint = a_Color;
#if TRAILRENDERER || SPRITESHEET
    v_Flight = vec4(VIVID_LIFE.xyz, frac(VIVID_LIFE.w));
#endif
}
#else
attribute vec2 a_TexCoordC2;
#include "particles/sprite.h"

void main() {
    vec3 u, v;
    vividBillboardBasis(a_Position, VIVID_LIFE.xyz, vec3(a_TexCoordC2, a_TexCoordVec4.z), u, v);
    vec2 uv = a_TexCoordVec4.xy;
    vec4 quad = vec4(a_Position, a_TexCoordVec4.w);
    vec3 pos = ComputeParticlePosition(uv, vividBillboardAspect(), quad, u, v);
    vividProject(pos, a_Position, u, v, a_Color, uv, frac(VIVID_LIFE.w));
}
#endif
