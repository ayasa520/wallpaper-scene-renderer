float vividWipe(float start, float width, float t) {
    return 1.0 - smoothstep(0.0, width, max(0.0, t * (1.0 + width) - start));
}

float vividCells(vec2 uv, float density) {
    vec2 count = density * vividAspect();
    return vividDither(floor(frac(uv + g_Hash) * count) / count);
}

vec4 vividCurtain(vec2 uv, float opening) {
    bool left = uv.x < 0.5;
    uv.x += (uv.x <= 0.5 ? 0.833 : -0.833) * opening;
    float gap = (uv.x - 0.5) * (left ? 1.0 : -1.0);
    float shadow = 1.0 - smoothstep(0.0, 0.333, gap);
    float opacity = max(step(gap, 0.0), 0.5 * shadow);
    vec3 rgb = shadow <= 0.9999 ? CAST3(0.0) : vividRead(uv);
    return vividCover(rgb, opacity);
}

vec4 vividBurn(vec2 uv, float t) {
    vec2 p = uv * vividAspect();
    float field = smoothstep(-0.8, 1.0, vividCloud(p + g_Hash, 6));
    float sparks = vividNoise(p * 55.333 * (0.5 + t) + g_Hash + 50.0 * t);
    float edge = 1.05 * t - field;
    float bend = smoothstep(0.0, 0.666 * t, 1.666 * t - field);
    vec2 shift = vec2(ddx(field), ddy(field)) * vividSquare(bend) * -30.0;
    vec3 rgb = vividRead(uv + shift);
    float alpha = vividWipe(field, 0.00001, t);
    float shade = (1.0 - step(0.01, alpha)) * smoothstep(0.2, 0.1, 1.1 * t - field);
    float rim = smoothstep(0.0, 0.05 * t, edge);
    float heat = rim * step(shade, 0.0);
    float charred = smoothstep(0.25 * t, 0.4 * t, t * 1.5 - field);
    vec3 flame = vec3(1.0, 0.333, 0.0);
    rgb = mix(rgb, rgb * 0.1 * vec3(0.4, 0.03, 0.01), charred);
    rgb = mix(rgb, flame * smoothstep(-1.5, 1.0, sparks) * 1.5, heat);
    if (shade >= 0.001) rgb = CAST3(0.0);
    alpha *= sqrt(1.0 - smoothstep(0.9, 1.0, t));
    float glow = rim * smoothstep(0.05 * t, 0.0, t * 0.95 - field);
    glow = vividSquare(max(0.0, glow * (1.0 - t) - heat));
    return vividCover(rgb + 2.0 * glow * flame, max(max(alpha, 0.5 * shade * shade), glow));
}

vec3 vividStreak(vec2 uv, vec2 strideUV) {
    static const float distanceUV[3] = { 1.409199877, 3.297934808, 5.206290078 };
    static const float weight[3] = { 0.295985506, 0.093533362, 0.011660806 };
    vec3 rgb = vividRead(uv) * 0.197640653;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        vec2 d = strideUV * distanceUV[i];
        rgb += vividRead(uv + d) * weight[i];
        rgb += vividRead(uv - d) * weight[i];
    }
    return rgb;
}

vec2 vividSweep(vec2 p, vec2 start, vec2 finish, vec2 schedule, vec2 noise, float t) {
    vec2 span = finish - start;
    vec2 n = span / length(span);
    float dist = abs(dot(vec2(n.y, -n.x), p - start));
    float fraction = saturate(dot(n, p - start) / length(span)) * step(dist, 0.4);
    float active = step(0.001, fraction * 0.25) * step(schedule.x + fraction * schedule.y, t);
    vec2 width = 0.4 - 0.1 * noise;
    float covered = step(dist, width.x);
    float shade = smoothstep(0.03, 0.0, max(0.0, dist - width.y));
    return active * vec2(covered, max(0.0, shade - covered));
}

vec4 vividBrushStrokes(vec2 uv, float t) {
    vec2 seed = uv * vividAspect() * 10.0 + g_Hash;
    vec2 noise = smoothstep(-1.0, 1.0, vec2(vividCloud(seed, 8), vividCloud(seed, 3)));
    t += noise.x * 0.02;
    vec2 p = uv - vec2(0.0, (g_Hash - 0.5) * 0.1);
    vec2 a = vividSweep(p, vec2(-1.0, -0.2), vec2(1.0, 0.15), vec2(0.0, 0.25), noise, t);
    vec2 b = vividSweep(p, vec2(1.5, 0.1), vec2(0.0, 0.53), vec2(0.333, 0.25), noise, t);
    vec2 c = vividSweep(p, vec2(-0.5, 0.6), vec2(1.2, 0.8), vec2(0.666, 0.333), noise, t);
    vec2 masks = max(a, max(b, c));
    vec3 rgb = vividRead(uv);
    return vividCover(mix(rgb, rgb * 0.333, masks.y), 1.0 - masks.x);
}
