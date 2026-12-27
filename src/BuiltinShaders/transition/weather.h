#if FADEEFFECT == 25
vec4 vividFrost(vec2 uv, float t) {
    float thaw = vividSquare(smoothstep(1.0, 0.5, t));
    float spread = 0.333 * smoothstep(0.0, 0.2, t) + 0.667 * smoothstep(0.25, 0.5, t);
    vec2 p = uv * vividAspect();
    float radius = length((uv - 0.5) * vividAspect()) / max(g_AspectRatio, 1.0);
    float crystal = 0.5 * vividCloud(p * 2.0 + g_Hash, 8) + 0.5;
    float seam = 0.5 * vividCloud(p * 3.0 + g_Hash2, 8) + 0.5;
    seam = smoothstep(0.4, 0.5, seam) * smoothstep(0.55, 0.5, seam);
    crystal *= 0.3 + t * 0.2 + smoothstep(0.3, 0.4, t) * 0.1 + smoothstep(0.5, 0.6, t) * 0.1;
    crystal *= 1.0 + seam * (0.5 + 0.5 * t) * 0.05;
    vec2 front = (0.9 - radius) - (crystal + 0.1 * seam) * vec2(0.51, 0.5);
    float ice = smoothstep(front.x, front.y, spread * thaw * 1.3);
    float mip = ice * 3.0 + ice * seam * 3.0;
    vec2 bevel = vec2(ddx(crystal), ddy(crystal)) * 100.0;
    bevel *= abs(bevel);
    uv += bevel * ice;
    vec3 rgb = texSample2DLod(g_Texture0, uv, mip).rgb;
    rgb *= 1.0 + length(bevel) * 3.0 * ice;
    rgb += vec3(0.6, 0.65, 1.0) * ice * crystal * 4.0 * vividSquare(radius + 0.1 * seam);
    uv += bevel * ice * 2.0;
    float shine = smoothstep(t - 0.4, t - 0.27, uv.x * 0.1 + 0.2 - uv.y * 0.005);
    shine *= (1.0 - shine) * 2.0 * abs(uv.y * 2.0 - 1.0);
    rgb += rgb * shine * ice;
    float opacity = max(ice, step(0.99, thaw)) * smoothstep(1.0, 0.95, t);
    return vividCover(rgb, opacity);
}
#elif FADEEFFECT == 26
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2;

float vividMist(vec2 p) {
    return texSample2DLod(g_Texture2, frac(p), 0.0).r;
}

vec4 vividDrops(vec2 uv, float t) {
    float wave = smoothstep(0.0, 0.1, t);
    float growth = 0.5 * vividSquare(smoothstep(0.8, 1.0, t));
    float tail = smoothstep(1.0, 0.9, t);
    float opacity = 1.0;
    float light = 1.0;
    HINT_LOOP
    for (int i = 0; i < 25; ++i) {
        vec2 seed = frac(vec2(g_Hash, g_Hash2) + float(i) / 25.0);
        vec3 drop = texSample2DLod(g_Texture1, seed, 0.0).rgb;
        vec2 center = 0.5 + (2.0 * drop.xy - 1.0) * 0.55;
        float radius = 0.1 + vividMist(center * 99.0) * 0.33 * t + growth;
        float start = drop.z * 0.9;
        float life = vividSquare(smoothstep(start, start + 0.0001 + 0.5 * tail, t));
        vec2 d = uv - center;
        vec2 p = d * vividAspect();
        float r = length(p);
        float pulse = smoothstep(start - 0.5, start + 0.5, t);
        float ring = smoothstep(r, r + 0.1, pulse) * smoothstep(r + 0.2, r + 0.1, pulse);
        float pull = smoothstep(radius, 0.0, r) * life * 20.0;
        float theta = atan2(d.x, -d.y);
        float noise = vividMist(vec2(theta * 0.25, (pull + t) * 0.1));
        opacity *= step(pull, 2.0 * noise) * tail;
        vec2 refractUV = p * saturate(1.0 - pull) / vividAspect() - d;
        refractUV -= normalize(d) * 0.01 * ring * wave;
        uv += refractUV;
        light += 10.0 * dot(normalize(vec3(refractUV, 1.0)), vec3(-0.707, 0.707, 0.0));
    }
    return vividCover(vividRead(uv) * light, opacity);
}
#endif
