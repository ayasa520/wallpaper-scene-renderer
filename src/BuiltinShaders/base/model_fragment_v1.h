#ifndef VIVID_MODEL_FRAGMENT_INCLUDED
#define VIVID_MODEL_FRAGMENT_INCLUDED
#include "common_fragment.h"

uniform mat4 g_ViewProjectionMatrix;
uniform vec3 g_Screen;

#if REFLECTION
vec3 ApplyReflection(DECLARE_SAMPLER2D_PARAMETER(image), float mips, float amount,
                     float rough, float metal, vec3 projected, vec3 normal, vec3 toEye) {
    vec2 origin = ClipSpaceToScreenSpace(projected);
    float facing = abs(dot(normal, toEye));
    vec2 axis = normalize(mul(normal, CAST3X3(g_ViewProjectionMatrix))).xy;
#ifdef HLSL
    axis.y = -axis.y;
#endif
#if PLATFORM_ANDROID
    vec2 offset = axis * vec2(0.2 / g_Screen.z, 0.2);
#else
    vec2 offset = axis * vec2(0.15, 0.15 * g_Screen.z);
#endif
    vec2 uv = origin + offset * pow(facing, 4.0) * 10.0;
    // Fade the reflection beyond each edge before sampling the roughness mip.
    vec2 high = smoothstep(1.3, 1.0, uv);
    vec2 low = smoothstep(-0.3, 0.0, uv);
    float weight = high.x * low.x * high.y * low.y;
    vec3 reflected = texSample2DLod(image, uv, rough * mips).rgb;
    vec3 attenuated = (reflected * weight) * (1.0 - facing) * amount;
    return saturate(pow(max(0.001, attenuated), 2.0 - metal));
}
#endif

#include "vivid_coverage.h"
#endif
