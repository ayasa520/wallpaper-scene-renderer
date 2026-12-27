#include "transition/common.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;

#if FADEEFFECT == 23
attribute vec3 a_Center;
attribute vec3 a_Normal;
uniform mat4 g_ViewProjection;
varying vec2 v_OffsetUV;
varying vec3 v_FragmentPos;
varying vec3 v_FaceNormal;

vec3 vividOrbit(vec3 p, vec3 n, float theta) {
    float c = cos(theta);
    return p * c + cross(p, n) * sin(theta) + n * (dot(p, n) * (1.0 - c));
}

float vividCrack(vec2 uv, float t) {
    float extent = max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 0.5;
    float lengthNow = 0.05 * smoothstep(0.0, 0.06, t);
    lengthNow += 0.08 * smoothstep(0.1, 0.14, t);
    lengthNow += 0.15 * smoothstep(0.3, 0.36, t);
    return smoothstep(extent, extent + 0.1, lengthNow);
}
#endif

void main() {
    v_Uv = a_TexCoord;
#if FADEEFFECT == 23
    float t = g_Progress;
    vec3 axis = normalize(vec3(vividDither(a_Center.xy * 247.0),
                              vividDither(a_Center.xy * 115.0),
                              vividDither(a_Center.xy * 531.0)) - 0.5);
    float delay = 0.05 * saturate(length(a_Center));
    float angle = sqrt(smoothstep(0.4, 0.8, t - delay)) * t * 10.0;
    vec3 pivot = a_Center * (1.0 + 4.0 * saturate((t - 0.4) / 0.6));
    pivot.y += 2.0 * sqrt(saturate(2.5 * (t - 0.4))) - 5.0 * saturate(t - 0.4);
    vec3 q = a_Position - a_Center;
    float opening = vividCrack(a_TexCoord, t);
    if (a_Position.z > -0.0001) {
        vec2 shrink = (0.02 / vividAspect()) * (vividDither(q.xy * 100.0) + 0.5);
        q.xy *= mix(CAST2(1.0), 1.0 - shrink, opening);
    }
    v_FragmentPos = pivot + vividOrbit(q, axis, angle);
    v_FaceNormal = vividOrbit(a_Normal, axis, angle + 0.25 * opening);
    vec3 screenN = normalize(mul(vec4(v_FaceNormal, 0.0), g_ViewProjection).xyz);
    v_Uv -= screenN.xy * 0.1;
    v_OffsetUV = mix(v_Uv, a_TexCoord, 0.1);
    gl_Position = mul(vec4(v_FragmentPos, 1.0), g_ViewProjection);
#else
    gl_Position = vec4(a_Position, 1.0);
#endif
}
