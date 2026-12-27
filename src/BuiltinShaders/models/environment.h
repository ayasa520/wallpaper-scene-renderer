#include "common_fog.h"
#if MATERIALFOG
uniform vec4 u_MaterialFogColor; // {"default":"0 0 0 0","material":"materialfogcolor"}
uniform vec4 u_MaterialFogParams; // {"default":"0 0 0 1","material":"materialfogparams"}

vec3 ApplyMaterialFog(vec3 rgb, float depth) {
    vec2 levels = u_MaterialFogParams.xy;
    vec2 limits = u_MaterialFogParams.zw;
    float amount = levels.y;
    if (levels.x != levels.y) {
        float t = saturate((depth - limits.x) / (limits.y - limits.x));
        amount = levels.x + t * saturate(levels.y - levels.x);
    }
#if NATIVEBLENDPREP == 1
    vec3 target = CAST3(0.0);
#else
    vec3 target = u_MaterialFogColor.rgb;
#endif
    return mix(rgb, target, saturate(amount * u_MaterialFogColor.a));
}
#endif

vec4 vividEnvironment(vec4 rgba, float distanceToEye, float worldY) {
#if MATERIALFOG
    rgba.rgb = ApplyMaterialFog(rgba.rgb, distanceToEye);
#elif FOG_DIST || FOG_HEIGHT
    vec2 fog = CalculateFogPixelState(distanceToEye, worldY);
    rgba.rgb = ApplyFog(rgba.rgb, fog);
#if NATIVEBLENDPREP == 1
    rgba.a = ApplyFogAlpha(rgba.a, fog);
#endif
#endif
    return rgba;
}
