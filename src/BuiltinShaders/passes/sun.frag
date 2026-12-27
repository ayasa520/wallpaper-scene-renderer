// [COMBO] {"combo":"FOG","default":1,"material":"ui_editor_properties_fog"}
// [COMBO] {"combo":"LIGHTING","default":1}
#include "common_fog.h"
#include "common_volumetrics.h"
uniform mat4 g_EffectModelMatrix;
uniform sampler2D g_Texture1; // {"default":"_rt_volumetricsBack","hidden":true}
uniform vec4 g_RenderVar0;
uniform vec4 g_RenderVar1;
varying vec4 v_RayStart;
#if FOG_DIST || FOG_HEIGHT
uniform vec3 g_EyePosition;
#endif
#include "passes/volume.h"

#if SHADOW
uniform sampler2DComparison g_Texture0; // {"default":"_rt_shadowAtlas","hidden":true}
uniform mat4 g_LFeature_ShadowProjection[3];
uniform vec4 g_LFeature_ShadowProjectionTransform[3];

bool vividProjectCascade(vec3 world, int level, out vec3 uvz) {
    vec4 clip = mul(vec4(world, 1.0), g_LFeature_ShadowProjection[level]);
    vec3 ndc = clip.xyz / clip.w;
    uvz = ndc;
    uvz.xy = ndc.xy * 0.5 + 0.5;
    uvz.y = 1.0 - uvz.y;
#if REVERSEDEPTH
    return all(abs(ndc.xy) < 0.99) && ndc.z > 0.01;
#else
    return all(abs(ndc.xy) < 0.99) && ndc.z < 0.99;
#endif
}

float vividCascadeSample(vec3 uvz, int level) {
    vec4 bounds = g_LFeature_ShadowProjectionTransform[level];
    vec2 uv = uvz.xy * bounds.zw + bounds.xy;
    return texSample2DCompare(g_Texture0, uv, uvz.z).r;
}

float vividSunVisibility(vec3 world) {
    if (g_RenderVar1.y <= 0.5) return 1.0;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        vec3 a, b;
        if (!vividProjectCascade(world, i, a)) continue;
        float shadow = vividCascadeSample(a, i);
        vec2 edge = abs(a.xy * 2.0 - 1.0);
        float radius = max(edge.x, edge.y);
        if (i < 2 && radius > 0.8) {
            if (vividProjectCascade(world, min(i + 1, 2), b)) {
                float outer = vividCascadeSample(b, min(i + 1, 2));
                shadow = mix(shadow, outer, smoothstep(0.8, 0.99, radius));
            }
        }
        return shadow;
    }
    return 1.0;
}
#define VIVID_SUN_SAMPLES(dense,clear) dense
#else
#define VIVID_SUN_SAMPLES(dense,clear) clear
#endif
#if QUALITY == 4
const int vividSunSteps = VIVID_SUN_SAMPLES(48, 4);
#elif QUALITY == 3
const int vividSunSteps = VIVID_SUN_SAMPLES(32, 3);
#elif QUALITY == 2
const int vividSunSteps = VIVID_SUN_SAMPLES(24, 2);
#else
const int vividSunSteps = VIVID_SUN_SAMPLES(12, 2);
#endif

float vividAtmosphere(vec3 world) {
#if FOG_HEIGHT || FOG_DIST
    vec2 state = CalculateFogPixelState(length(g_EyePosition - world), world.y);
    return ApplyFogAlpha(1.0, state);
#else
    return 1.0;
#endif
}

void main() {
    vec3 clip = v_RayStart.xyz / v_RayStart.w;
    vec2 uv = clip.xy * vec2(0.5, -0.5) + 0.5;
    vec3 position = vividUnproject(clip.xy, clip.z);
    vec3 ray = vividUnproject(clip.xy, texSample2D(g_Texture1, uv).r) - position;
    float extent = length(ray);
    float reach = min(extent, max(0.0001, g_RenderVar1.x));
    vec3 d = ray / max(extent, 0.0001) * (reach / float(vividSunSteps + 1));
    position += vividDither(uv) * d;
    vec2 sum = CAST2(0.0);
#if SHADOW
    HINT_LOOP
#endif
    for (int i = 0; i < vividSunSteps; ++i) {
        position += d;
#if SHADOW
        float light = vividSunVisibility(position);
#else
        float light = 1.0;
#endif
        sum += vec2(light, 1.0) * vividAtmosphere(position);
    }
    float contrast = pow(saturate(sum.x / max(sum.y, 1e-4)), 1.5);
    float transmitted = contrast * (sum.y / float(vividSunSteps));
    float scatter = CalculateVolumetricsScattering(g_RenderVar0.w, 0.03 * reach);
    gl_FragColor = vec4(scatter * transmitted * g_RenderVar0.rgb, 1.0);
}
