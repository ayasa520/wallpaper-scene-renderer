#include "fx/tape.h"
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
#if MASK
uniform vec4 g_Texture2Resolution;
#endif

vec4 vividChannelUv(vec2 uv) {
    float shift = g_Chromatic;
    shift = min(shift, 0.1);
    vec3 phase = sin(g_Time * vec3(11.0, 7.0, 13.0) * 2.0);
    vec3 jitter = shift * smoothstep(0.0, 2.0, 1.0 + 0.5 * phase);
    jitter *= vec3(0.0019, 0.0021, 0.0017);
    vec2 green = uv + (jitter.xx + vec2(0.005, 0.004) * shift);
    vec2 blue = uv + vec2(jitter.y - 0.0005 * shift, -0.0045 * shift);
    blue.x -= jitter.z + 0.006 * shift;
    return vec4(green, blue);
}

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_Layer = a_TexCoord.xyxy;
#if MASK
    v_Layer.zw = a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy;
#endif
    float phase = frac(g_Time);
    vec2 correction = vec2(g_Texture0Resolution.z / g_Texture0Resolution.w, 1.0);
    vec2 nearUv = (a_TexCoord + phase) * g_NoiseScale;
    vec2 farUv = (a_TexCoord - phase * 2.5) * g_NoiseScale * 0.52;
    v_Grain = vec4(nearUv, farUv) * correction.xyxy;
    v_Lines = v_Grain * vec4(0.1, 10.0, 0.01, 2.0);
    v_Chroma = vividChannelUv(a_TexCoord);
}
