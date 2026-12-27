#if GLSL
varying vec4 v_Bounds;
#endif

void vividShadowClip() {
#if GLSL
    vec2 p = gl_FragCoord.xy;
    if (any(p < v_Bounds.xy) || any(p > v_Bounds.zw)) discard;
#endif
}

float vividShadowCoverage(float alpha, float width) {
    float mask = (alpha - 0.5) / max(width, 0.0001) + 0.5;
#if GLSL
    if (mask < 0.5) discard;
#endif
    return mask;
}
