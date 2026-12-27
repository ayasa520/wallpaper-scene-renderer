// [COMBO] {"combo":"DOUBLESIDED","default":0}
// [COMBO] {"combo":"NOISE","default":0}
uniform vec2 g_Point0; // {"material":"point0","default":"0.25 0.5"}
uniform vec2 g_Point1; // {"material":"point1","default":"0.75 0.5"}
uniform float g_CenterPos; // {"material":"center","default":0.5}
uniform float g_Size; // {"material":"size","default":0.4}
uniform float g_Feather; // {"material":"feather","default":0.01}
uniform float g_Amount; // {"material":"amount","default":0.2}
uniform float g_NoiseAmount; // {"material":"noiseamount","default":0.2}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
#include "fx/turbulence.h"
varying vec4 v_Motion;
#if MASK
varying vec2 v_Mask;
#endif

void main() {
    vec2 start = vec2(g_Point0.x * v_Motion.z, g_Point0.y);
    vec2 endPos = vec2(g_Point1.x * v_Motion.z, g_Point1.y);
    vec2 uv = vec2(v_Motion.x * v_Motion.z, v_Motion.y);
    vec2 tangent = normalize(normalize(endPos - start));
    vec2 center = start + (endPos - start) * g_CenterPos;
    vec2 normal = vec2(-tangent.y, tangent.x);
    float along = dot(tangent, uv - center);
    float height = dot(normal, uv - center);
    float phase = v_Motion.w;
#if NOISE
    phase = clamp(phase + vividTurbulence(), -1.0, 1.0);
#endif
    vec2 shift = tangent * phase * height * along;
    shift += normal * phase * phase * height;
    uv += shift;

    float edge = max(g_Feather, 0.00001);
    float width = g_Size * (1.0 - abs(phase) * g_Amount * 0.5);
    float coverage = smoothstep(edge, 0.0, dot(uv - endPos, tangent));
    coverage *= smoothstep(-edge, 0.0, dot(uv - start, tangent));
    coverage *= smoothstep(width + edge, width - edge, height);
#if DOUBLESIDED
    coverage *= smoothstep(width + edge, width - edge, -height);
#else
    coverage *= step(0.0, height);
#endif
#if MASK
    coverage *= texSample2D(g_Texture1, v_Mask).r;
#endif
    uv.x /= v_Motion.z;
    gl_FragColor = texSample2D(g_Texture0, mix(v_Motion.xy, uv, coverage));
}
