vec2 vividVisibilityTap(vec2 uv) {
    return texSample2DLod(g_Texture0, uv, 0.0).rg;
}

float vividDepthRamp(float origin, float a, float b) {
    float u = origin - a;
    float v = b - origin;
    if (min(a, b) <= 0.0 || u * v <= 0.0) return 0.0;
    return sign(u) * min(abs(u), abs(v));
}

vec2 vividBilateral(vec2 value, float z, float tolerance) {
    float error = abs(value.y - z) * tolerance;
    float weight = value.y > 0.0 ? saturate(2.0 - error) : 0.0;
    return vec2(value.x, 1.0) * weight;
}

vec2 vividVisibility(vec2 uv, vec2 texel) {
    vec2 center = vividVisibilityTap(uv);
    if (center.y <= 0.0) return center;

    // Limit the depth gradient on each axis so discontinuities cannot pull
    // background visibility into the foreground through the outer ring.
    float tolerance = 1000.0 / center.y;
    vec2 sum = vec2(center.x, 1.0) * 4.0;
    vec2 slope;
    [unroll]
    for (int axis = 0; axis < 2; axis++) {
        vec2 d = axis == 0 ? vec2(texel.x, 0.0) : vec2(0.0, texel.y);
        vec2 low = vividVisibilityTap(uv - d);
        vec2 high = vividVisibilityTap(uv + d);
        float dz = vividDepthRamp(center.y, low.y, high.y);
        slope[axis] = dz;
        [unroll]
        for (int side = -1; side <= 1; side += 2) {
            float delta = float(side) * dz;
            vec2 left = vividBilateral(side < 0 ? low : high, center.y + delta, tolerance);
            vec2 right = vividVisibilityTap(uv + float(side) * 2.0 * d);
            sum += 3.0 * left + left.y * vividBilateral(right, center.y + 2.0 * delta, tolerance);
        }
    }
    [unroll]
    for (int i = 0; i < 4; ++i) {
        vec2 corner = vec2((i & 1) ? 1.0 : -1.0, i < 2 ? -1.0 : 1.0);
        vec2 tap = vividVisibilityTap(uv + corner * texel);
        sum += 2.0 * vividBilateral(tap, center.y + dot(slope, corner), tolerance);
    }
    return vec2(sum.x / sum.y, center.y);
}
