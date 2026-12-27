#define VIVID_EMIT 1
#include "particles/sprite.h"
in vec4 gl_Position;
in vec3 v_Spin;
in vec4 v_Tint;
#if TRAILRENDERER || SPRITESHEET
in vec4 v_Flight;
#endif

[maxvertexcount(4)]
void main() {
#if TRAILRENDERER || SPRITESHEET
    vec4 flight = IN[0].v_Flight;
#else
    vec4 flight = CAST4(0.0);
#endif
    vec4 quad = IN[0].gl_Position;
    vec3 u, v;
    vividBillboardBasis(quad.xyz, flight.xyz, IN[0].v_Spin, u, v);
    [unroll] for (int corner = 0; corner < 4; ++corner) {
        vec2 uv = vec2(float(corner >> 1), float(corner & 1));
        vec3 p = ComputeParticlePosition(uv, vividBillboardAspect(), quad, u, v);
        OUT.Append(vividProject(p, quad.xyz, u, v, IN[0].v_Tint, uv, flight.w));
    }
}
