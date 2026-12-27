vec3 vividUnproject(vec2 ndc, float depth) {
    vec4 pos = mul(vec4(ndc, depth, 1.0), g_EffectModelMatrix);
    return pos.xyz / pos.w;
}

float vividDither(vec2 uv) {
    // A fixed screen-space phase keeps the shadow steps stable as the
    // camera moves. Both copies of U take part in the cyclic product.
    vec3 seed = frac(43758.5453 * uv.xyx);
    float phase = dot(seed, 19.19 + seed.yzx);
    vec3 shifted = seed + phase;
    return frac(shifted.z * (shifted.x + shifted.y));
}
