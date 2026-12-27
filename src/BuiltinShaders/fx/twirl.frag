// [COMBO] {"combo":"REPEAT","default":1}
// [COMBO] {"combo":"INNER","default":0}
#include "fx/orbit.h"
uniform float g_Size; // {"material":"size","default":0.5}
uniform float g_Feather; // {"material":"feather","default":0.002}
uniform float g_NoiseAmount; // {"material":"noiseamount","default":0.5}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
#include "fx/turbulence.h"
varying vec4 v_Motion;
#if MASK
varying vec2 v_Mask;
#endif

void main() {
    vec2 p = vividOrbitSpace(v_Motion.xy, v_Motion.z);
    float radius = length(p);
    float weight = smoothstep(g_Size + g_Feather + 0.00001, g_Size - g_Feather, radius);
#if INNER
    float factor = (1.0 / radius) * g_Size;
#else
    float factor = radius / g_Size;
#endif
    float twist = v_Motion.w * factor;
#if NOISE
    twist += vividTurbulence() * factor;
#endif
    vec2 uv = vividOrbitUV(rotateVec2(p, twist), v_Motion.z);
#if REPEAT
    uv = frac(uv);
#endif
    vec4 pixel = texSample2D(g_Texture0, mix(v_Motion.xy, uv, weight));
#if MASK
    pixel = mix(texSample2D(g_Texture0, v_Motion.xy), pixel, texSample2D(g_Texture1, v_Mask).r);
#endif
    gl_FragColor = pixel;
}
