#ifndef VIVID_FOG_INCLUDED
#define VIVID_FOG_INCLUDED
#if FOG_DIST
uniform vec4 g_FogDistanceParams;
uniform vec3 g_FogDistanceColor;
#endif
#if FOG_HEIGHT
uniform vec4 g_FogHeightParams;
uniform vec3 g_FogHeightColor;
#endif

// Carry unbounded coordinates through interpolation. Each ramp has a
// start, span, base opacity and quadratic gain in its parameter vector.
vec2 CalculateFogPixelState(float distanceToEye, float elevation) {
    vec2 at = vec2(0.0, 0.0);
#if FOG_DIST
    at.x = (distanceToEye - g_FogDistanceParams.x) / g_FogDistanceParams.y;
#endif
#if FOG_HEIGHT
    at.y = (elevation - g_FogHeightParams.x) / g_FogHeightParams.y;
#endif
    return at;
}

vec2 vividFogWeights(vec2 position) {
    vec2 t = saturate(position);
    vec2 amount = vec2(0.0, 0.0);
#if FOG_DIST
    amount.x = g_FogDistanceParams.z + (g_FogDistanceParams.w * t.x) * t.x;
#endif
#if FOG_HEIGHT
    amount.y = g_FogHeightParams.z + (g_FogHeightParams.w * t.y) * t.y;
#endif
    return amount;
}

vec3 ApplyFog(vec3 surface, vec2 position) {
    vec2 amount = vividFogWeights(position);
#if FOG_HEIGHT
    surface = mix(surface, g_FogHeightColor, amount.y);
#endif
#if FOG_DIST
    surface = mix(surface, g_FogDistanceColor, amount.x);
#endif
    return surface;
}

float ApplyFogAlpha(float opacity, vec2 position) {
    vec2 amount = vividFogWeights(position);
    float density = saturate(max(amount.x, amount.y));
    return (1.0 - density * density) * opacity;
}
#endif
