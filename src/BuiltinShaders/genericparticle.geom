#include "vivid_particle.h"
#define VIVID_PARTICLE_BASIS (ORIENTATION == 2 || (ORIENTATION == 0 && !SCENE_ORTHO))
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
uniform vec4 g_ParticleNearFadePlane;

in vec4 gl_Position;
in vec4 v_SpinSize;
in vec4 v_InstanceTint;

out vec4 gl_Position;
out vec4 v_Tint;

#if TRAILRENDERER
uniform mat4 g_ModelMatrixInverse;
uniform vec3 g_EyePosition;
uniform vec4 g_RenderVar0;
in vec3 v_Motion;
#elif VIVID_PARTICLE_BASIS
uniform vec3 g_OrientationRight;
uniform vec3 g_OrientationUp;
uniform vec3 g_OrientationForward;
#endif

#if REFRACT
uniform float g_RefractAmount; // {"default":0.05,"material":"ui_editor_properties_refract_amount"}
uniform vec3 g_ViewRight;
uniform vec3 g_ViewUp;
out vec3 v_Projected;
out vec4 v_Refraction;
#endif

#if SPRITESHEET
uniform vec4 g_RenderVar1;
in float v_Phase;
out vec4 v_Cells;
out vec2 v_Factors;
#else
out vec3 v_UvFade;
#endif

[maxvertexcount(4)]
void main() {
    vec4 spin = IN[0].v_SpinSize;
    vec3 center = IN[0].gl_Position.xyz;
    vec3 axisU, axisV;
#if TRAILRENDERER
    vec3 observer = mul(vec4(g_EyePosition, 1.0), g_ModelMatrixInverse).xyz;
    if (!vividTrailAxes(center, IN[0].v_Motion, observer, g_RenderVar0.xyz, axisU, axisV)) return;
#else
    vividParticleAxes(spin.xyz, axisU, axisV);
#if VIVID_PARTICLE_BASIS
    mat3 basis = mat3(g_OrientationRight, g_OrientationUp, g_OrientationForward);
    axisU = mul(axisU, basis);
    axisV = mul(axisV, basis);
#endif
#endif
    vec3 spanU = axisU * spin.w;
    vec3 spanV = axisV * spin.w;
#if REFRACT
    // Project the local normal map into view space. Particle scale belongs
    // to the quad, not to the displacement of the background sample.
    vec4 offsetBasis = vividViewAxes(axisU, axisV, g_ViewRight, g_ViewUp) * g_RefractAmount;
#endif

#if SPRITESHEET
    float aspect = g_RenderVar1.w;
    vec2 strideUV = g_RenderVar1.xy;
    float rowWidth = 1.0;
#if SPRITESHEETBLENDNPOT
    rowWidth = g_Texture0Resolution.z / g_Texture0Resolution.x;
#endif
    vec4 origins;
    float blend;
    vividSheetCells(IN[0].v_Phase, g_RenderVar1.xyz, rowWidth, origins, blend);
#else
    float aspect = g_Texture0Resolution.y / g_Texture0Resolution.x;
#endif

    [unroll]
    for (int corner = 0; corner < 4; ++corner) {
        vec2 uv = vec2(float(corner >> 1), float(corner & 1));
        vec3 offset = spanU * (uv.x - 0.5) + spanV * (0.5 - uv.y) * aspect;
        vec4 clip = mul(vec4(center + offset, 1.0), g_ModelViewProjectionMatrix);
        PS_INPUT result;
        result.gl_Position = clip;
        result.v_Tint = IN[0].v_InstanceTint;
#if REFRACT
        result.v_Projected = vec3(clip.x, -clip.y, clip.w);
        result.v_Refraction = offsetBasis;
#endif
#if SPRITESHEET
        vec2 within = uv * strideUV;
        result.v_Cells = origins + within.xyxy;
        result.v_Factors = vec2(blend, dot(g_ParticleNearFadePlane, clip));
#else
        result.v_UvFade = vec3(uv, dot(g_ParticleNearFadePlane, clip));
#endif
        OUT.Append(result);
    }
}
