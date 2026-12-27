#define VIVID_STRIP 1
#include "common_particles.h"
attribute vec4 a_PositionVec4;
attribute vec4 a_Color;
attribute vec4 a_TexCoordVec4;
attribute vec4 a_TexCoordVec4C1;
#if THICKFORMAT
attribute vec4 a_TexCoordVec4C2;
attribute vec4 a_TexCoordVec4C3;
#else
attribute vec3 a_TexCoordVec3C2;
#endif
#if GS_ENABLED
varying vec4 v_Finish;
varying vec3 v_InA;
varying vec3 v_InB;
varying vec2 v_Interval;
varying vec4 v_From;
varying vec4 v_To;
#else
#include "particles/project.h"
#if THICKFORMAT
attribute vec2 a_TexCoordC4;
#else
attribute vec2 a_TexCoordC3;
#endif
#endif

// A history ribbon advances by a fractional segment between simulation
// ticks. A fixed-length strip instead interpolates from its newest point.
vec2 vividStripSpan(float count, float index, inout vec4 a, inout vec4 b,
                    inout vec4 inkA, inout vec4 inkB) {
    float phase = g_RenderVar0.z;
    float missing = 1.0 - phase;
#if TRAILSCROLLALPHA
    float advance = -1.0 / g_RenderVar0.w;
    float first = 1.0 - index / g_RenderVar0.w;
    if (count < 0.5) {
        first += advance * missing;
        advance *= phase;
    }
    vec2 t = (count - missing + vec2(0.0, 1.0)) / g_RenderVar0.x;
    vec2 gain = sin(saturate(t) * 3.141);
#if TRAILFADEALPHA
    inkA.a *= gain.x;
    inkB.a *= gain.y;
#endif
#if TRAILFADESIZE
    a.w *= gain.x;
    b.w *= gain.y;
#endif
#elif TRAILRENDERER
    float span = count - 1.0;
    if (count < g_RenderVar0.w) span += phase;
    float first = index < 0.5 ? 0.0 : (index - missing) / span;
    float advance = (index < 0.5 ? phase : 1.0) / span;
#else
    float first = 1.0 - index / (count - 1.0);
    float advance = -1.0 / (count - 1.0);
#endif
    return vec2(first, first + advance);
}

void main() {
    vec4 a = a_PositionVec4;
    vec4 b = vec4(a_TexCoordVec4.xyz, a.w);
    vec4 inkA = a_Color;
    vec4 inkB = inkA;
#if THICKFORMAT
    vec3 nextPosition = a_TexCoordVec4C2.xyz;
#if !TRAILSCROLLALPHA || !GS_ENABLED
    b.w = a_TexCoordVec4C2.w;
    inkB = a_TexCoordVec4C3;
#endif
#else
    vec3 nextPosition = a_TexCoordVec3C2;
#endif
    vec3 d = b.xyz - a.xyz;
    vec3 handleA = a.xyz - a_TexCoordVec4C1.xyz + d;
    vec3 handleB = b.xyz - nextPosition - d;
    vec2 interval = vividStripSpan(a_TexCoordVec4.w, a_TexCoordVec4C1.w, a, b, inkA, inkB);
#if GS_ENABLED
    gl_Position = a;
    v_Finish = b;
    v_From = inkA;
    v_To = inkB;
    v_InA = handleA;
    v_InB = handleB;
    v_Interval = interval;
#else
#if THICKFORMAT
    vec2 uv = a_TexCoordC4;
#else
    vec2 uv = a_TexCoordC3;
#endif
    vec3 eye = mul(g_OrientationForward, CAST3X3(g_ModelMatrixInverse));
    vec3 left = normalize(cross(eye, handleA)) * a.w;
    vec3 right = normalize(cross(eye, -handleB)) * b.w;
    vec3 width = mix(left, right, uv.y);
    vec3 center = mix(a.xyz, b.xyz, uv.y);
    vec3 p = center + width * (uv.x * 2.0 - 1.0);
    vec2 st = vec2(uv.x, mix(interval.x, interval.y, uv.y));
    vividProject(p, center, width, cross(width, eye), mix(inkA, inkB, uv.y), st, 0.0);
#endif
}
