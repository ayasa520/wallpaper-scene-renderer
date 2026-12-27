#include "transition/common.h"
#include "transition/noise.h"
uniform sampler2D g_Texture0;
varying vec2 v_Uv;
#if FADEEFFECT == 23
varying vec2 v_OffsetUV;
varying vec3 v_FragmentPos;
varying vec3 v_FaceNormal;
#endif

#include "transition/sample.h"
#include "transition/wipe.h"
#include "transition/distort.h"
#include "transition/weather.h"

vec4 vividTransition(vec2 uv, float t) {
    vec2 p = (uv - 0.5) * vividAspect();
    float r = length(p);
    vec3 rgb = vividRead(uv);
#if FADEEFFECT == 1 || FADEEFFECT == 2
    float scale = FADEEFFECT == 1 ? 50.0 : 1000.0;
    return vividCover(rgb, vividWipe(vividCells(uv, scale), 0.5, t));
#elif FADEEFFECT == 3 || FADEEFFECT == 4
    uv[FADEEFFECT - 3] -= t;
    return vividCover(vividRead(uv), step(0.0, uv[FADEEFFECT - 3]));
#elif FADEEFFECT == 5 || FADEEFFECT == 6
    return vividCover(rgb, vividWipe(uv[FADEEFFECT - 5], 0.5, t));
#elif FADEEFFECT == 7
    float grain = vividCloud(uv * vividAspect() + g_Hash, 6);
    return vividCover(rgb, vividWipe(smoothstep(-0.5, 0.5, grain), 0.333, t));
#elif FADEEFFECT == 8
    return vividBurn(uv, t);
#elif FADEEFFECT == 9
    return vividCover(rgb, vividWipe(r, 0.1, t));
#elif FADEEFFECT == 10
    float start = max(0.0, t * 1.5 - uv.y * 0.5);
    return vividCurtain(uv, smoothstep(0.0, 1.0, vividSquare(start)));
#elif FADEEFFECT == 11
    return vividCurtain(uv, t);
#elif FADEEFFECT == 12
    return vividCover(rgb, vividWipe(vividCells(vec2(0.0, uv.y), 100.0), 0.2, t));
#elif FADEEFFECT == 13
    float scale = 1.0 - t * smoothstep(0.0, 1.0, 2.0 * t - r);
    vec2 st = 0.5 + (uv - 0.5) * scale;
    rgb = vividStreak(st, t * 50.0 * p / g_Height) + vividStreak(st, t * 33.0 * p / g_Height);
    return vividCover(rgb * 0.5, 1.0 - t);
#elif FADEEFFECT == 14
    float start = smoothstep(-0.5, 0.5, vividCloud(vec2(uv.x * 10.0 + g_Hash, 0.0), 2));
    float y = uv.y - max(0.0, t * 1.2 - start * 0.2) - uv.y * t;
    float opacity = max(step(0.0, y), smoothstep(-0.1333, 0.0, y) * (1.0 - t));
    return vividCover(y > 0.0 ? vividRead(vec2(uv.x, y)) : CAST3(0.0), opacity);
#elif FADEEFFECT == 15
    vec2 res = floor((10.0 + g_Height * (1.0 - pow(abs(t), 0.1))) * vividAspect());
    vec2 snapped = 0.5 + floor((uv - 0.5) * res) / res;
    return vividCover(vividRead(snapped), 1.0 - smoothstep(0.7, 1.0, t));
#elif FADEEFFECT == 16
    return vec4(rgb, 1.0);
#elif FADEEFFECT == 17
    return vividBrushStrokes(uv, t);
#elif FADEEFFECT == 18
    return vec4(rgb * smoothstep(0.5, 0.0, t), smoothstep(1.0, 0.5, t));
#elif FADEEFFECT == 19
    float spin = smoothstep(0.0, 0.5, max(0.0, t * 1.5 - r));
    uv = 0.5 + vividTurn((p / vividAspect()) / (1.0 + spin), t * 20.0 * spin);
    return vividCover(vividRead(uv), vividWipe(r, 0.1, t));
#elif FADEEFFECT == 20
    return vividIris(uv, t);
#elif FADEEFFECT == 21
    return vividTelevision(uv, t);
#elif FADEEFFECT == 22
    float theta = (atan2(0.5 - uv.x, uv.y - 0.5) + 3.141) / 6.283;
    return vividCover(rgb, smoothstep(t * 1.02 - 0.02, t * 1.02, theta));
#elif FADEEFFECT == 23
    rgb = vec3(vividRead(frac(uv)).r, vividRead(frac(v_OffsetUV)).g,
               vividRead(frac(uv - (v_OffsetUV - uv))).b);
    vec3 n = normalize(v_FaceNormal);
    vec3 light = vec3(0.707, -0.707, 0.0);
    float shine = pow(max(0.0, dot(normalize(light - v_FragmentPos), n)), 4.0);
    return vividCover(rgb * (1.0 + dot(light, n)) + 2.0 * shine, smoothstep(1.0, 0.9, t));
#elif FADEEFFECT == 24
    return vividImpact(uv, t);
#elif FADEEFFECT == 25
    return vividFrost(uv, t);
#elif FADEEFFECT == 26
    return vividDrops(uv, t);
#else
    return vividCover(rgb, 1.0 - t);
#endif
}

void main() {
    gl_FragColor = vividTransition(v_Uv, g_Progress);
}
