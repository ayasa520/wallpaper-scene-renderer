#include "common_volumetrics.h"
#if FOG_DIST || FOG_HEIGHT
#include "common_fog.h"
uniform vec3 g_EyePosition;
#endif
uniform mat4 g_EffectModelMatrix;
uniform mat4 g_AltModelMatrix;
uniform vec4 g_RenderVar0;
uniform vec4 g_RenderVar1;
uniform vec4 g_RenderVar2;
uniform vec4 g_RenderVar3;
uniform vec4 g_RenderVar4;
uniform sampler2D g_Texture1; // {"default":"_rt_volumetricsBack","hidden":true}
uniform sampler2D g_Texture3; // {"default":"_rt_volumetricsSingle","hidden":true}
uniform vec4 g_Texture3Resolution;
#if SHADOW
uniform sampler2DComparison g_Texture0; // {"default":"_rt_shadowAtlas","hidden":true}
#endif
#if COOKIE
uniform sampler2D g_Texture2;
#endif
varying vec4 v_RayStart;

// A cookie or shadow lookup varies faster than the radial attenuation.
// Increase the marching density for these lights at each quality level.
#if SHADOW || COOKIE
#define VIVID_VOLUME_STEPS(dense, sparse) dense
#else
#define VIVID_VOLUME_STEPS(dense, sparse) sparse
#endif
#if QUALITY == 4
const int vividRaySamples = VIVID_VOLUME_STEPS(48, 8);
#elif QUALITY == 3
const int vividRaySamples = VIVID_VOLUME_STEPS(32, 5);
#elif QUALITY == 2
const int vividRaySamples = VIVID_VOLUME_STEPS(24, 3);
#else
const int vividRaySamples = VIVID_VOLUME_STEPS(12, 2);
#endif

#include "passes/volume.h"

#if (SHADOW || COOKIE) && POINTLIGHT
#include "vivid_cube.h"
#endif

vec3 vividAtPoint(vec3 world, float inverseRadius) {
    vec3 ray = world - g_RenderVar2.xyz;
    float attenuation = pow(saturate(1.0 - length(ray) * inverseRadius), g_RenderVar4.w);
#if SHADOW || COOKIE
#if POINTLIGHT
    vec2 focal = vec2(g_AltModelMatrix[0][0], g_AltModelMatrix[1][1]);
    vec3 projected = CalculateProjectedCoordsPoint(world, g_RenderVar2.xyz, focal, g_RenderVar3, g_RenderVar0).xyz;
#else
    vec4 projectedClip = mul(vec4(world, 1.0), g_AltModelMatrix);
    vec3 projected = projectedClip.xyz / projectedClip.w;
    projected.xy = vec2(0.525, -0.525) * projected.xy + 0.5;
#endif
#endif
#if SHADOW
    vec2 address = projected.xy;
#if !POINTLIGHT
    address = address * g_RenderVar0.zw + g_RenderVar0.xy;
#endif
    attenuation *= texSample2DCompare(g_Texture0, address, projected.z).r;
#endif
#if !POINTLIGHT && !COOKIE
    float cone = dot(normalize(ray), g_RenderVar3.xyz);
    attenuation *= smoothstep(g_RenderVar1.z, g_RenderVar1.y, cone);
#endif
#if FOG_DIST || FOG_HEIGHT
    vec2 fog = CalculateFogPixelState(length(g_EyePosition - world), world.y);
    attenuation *= ApplyFogAlpha(attenuation, fog);
#endif
#if COOKIE
    return texSample2D(g_Texture2, projected.xy).rgb * attenuation;
#else
    return vec3(attenuation, attenuation, attenuation);
#endif
}

void main() {
    vec3 entry = v_RayStart.xyz / v_RayStart.w;
    vec2 uv = 0.5 + entry.xy * vec2(0.5, -0.5);
    float boundary = texSample2D(g_Texture1, uv).r;
    float surface = texLoad2D(g_Texture3, uv, g_Texture3Resolution.xy).r;
#if REVERSEDEPTH
    clip(entry.z - boundary);
    float exitZ = max(surface, boundary);
#else
    clip(boundary - entry.z);
    float exitZ = min(surface, boundary);
#endif
    vec3 probe = vividUnproject(entry.xy, entry.z);
    vec3 segment = vividUnproject(entry.xy, exitZ) - probe;
    vec3 increment = segment / float(vividRaySamples + 1);
    float inverseRadius = 1.0 / g_RenderVar1.x;
    float travel = length(segment) * inverseRadius;
#if POINTLIGHT
    travel *= 0.5;
#endif
#if SHADOW
    probe += vividDither(uv) * increment;
#endif
    vec3 accumulated = vec3(0.0, 0.0, 0.0);
#if SHADOW || COOKIE
    HINT_LOOP
#endif
    for (int i = 0; i < vividRaySamples; ++i) {
        probe += increment;
        accumulated += vividAtPoint(probe, inverseRadius);
    }
    vec3 average = accumulated / float(vividRaySamples);
    float scattering = CalculateVolumetricsScattering(g_RenderVar2.w, travel);
    gl_FragColor = vec4((scattering * g_RenderVar1.w) * average * g_RenderVar4.rgb, 1.0);
}
