#include "particles/interface.h"
#if FOG_DIST || FOG_HEIGHT || LIGHTING || (REFRACT && VIVID_STRIP)
uniform mat4 g_ModelMatrix;
#endif

// The same corner data can come from a mesh or from the point expansion
// stage. Write it to the appropriate output without an extra interpolator.
#if VIVID_EMIT
#define VIVID_VERTEX(key) result.key
PS_INPUT vividProject(vec3 pos, vec3 origin, vec3 axisU, vec3 axisV,
                      vec4 tint, vec2 uv, float phase) {
    PS_INPUT result;
    float fade;
    vec4 projected = ComputeParticleProjectedPosition(pos, fade);
#else
#define VIVID_VERTEX(key) key
void vividProject(vec3 pos, vec3 origin, vec3 axisU, vec3 axisV,
                  vec4 tint, vec2 uv, float phase) {
    float fade = 1.0;
    vec4 projected = ComputeParticleProjectedPosition(pos);
#endif
    VIVID_VERTEX(gl_Position) = projected;
    VIVID_VERTEX(v_Color) = tint;
#if SPRITESHEET && !VIVID_STRIP
    vec4 cells;
    vec2 strideUV;
    float amount;
    ComputeSpriteFrame(phase, cells, strideUV, amount);
    vec2 localUV = strideUV * step(0.001, uv);
    VIVID_VERTEX(v_Frames) = cells + localUV.xyxy;
    VIVID_VERTEX(v_MixFade) = vec2(amount, fade);
#else
    VIVID_VERTEX(v_TexFade) = vec3(uv, fade);
#endif
#if REFRACT && NORMALMAP
    ComputeScreenRefractionTangents(projected, axisU, axisV, VIVID_VERTEX(v_Screen), VIVID_VERTEX(v_Bend));
#elif REFRACT || SOFTBLENDING
    ComputeScreenRefractionCoord(projected, VIVID_VERTEX(v_Screen));
#endif
#if FOG_DIST || FOG_HEIGHT || LIGHTING
    vec3 world = mul(vec4(pos, 1.0), g_ModelMatrix).xyz;
#if VIVID_STRIP && VIVID_EMIT
    vec3 reference = mul(vec4(origin, 1.0), g_ModelMatrix).xyz;
#else
    vec3 reference = world;
#endif
    VIVID_VERTEX(v_Eye) = vec4(g_EyePosition - reference, reference.y);
#if LIGHTING
    VIVID_VERTEX(v_World) = world;
#if VIVID_STRIP
    VIVID_VERTEX(v_Width) = axisU;
#else
    VIVID_VERTEX(v_Width) = mul(axisU, CAST3X3(g_ModelMatrix));
#endif
#endif
#endif
#if VIVID_EMIT
    return result;
#endif
}
#undef VIVID_VERTEX
