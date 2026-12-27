vec4 vividIris(vec2 uv, float t) {
    float size = smoothstep(0.0, 0.8, t) * smoothstep(1.0, 0.8, t);
    vec2 wobble = vec2(vividNoise(CAST2(t * 100.0)),
                       g_AspectRatio * vividNoise(CAST2(t * 100.0 + g_Hash)));
    vec2 center = 0.5 + size * (0.01 * smoothstep(0.95, 0.8, t)) * wobble;
    float radius = length((uv - center) * vividAspect());
    float pupil = smoothstep(0.05 * size, 0.04 * size, radius);
    float bulge = vividSquare(smoothstep(0.0, 1.0, max(0.0, t * 0.97)));
    float spin = 4.0 * t * vividSquare(smoothstep(0.2 * size, 0.0, radius));
    if (g_Hash >= 0.5) spin = -spin;
    vec2 d = (uv - 0.5) * (1.0 + bulge / length(uv - center));
    vec2 st = 0.5 + vividTurn(d, spin);
    vec3 rgb = vividSplit(st, CAST2(-spin * 0.04), 0.0);
    vec2 q = st - 0.5;
    float spoke = abs(q.x) * sin(6.0 * atan2(q.y, -q.x));
    rgb = mix(rgb, CAST3(0.0), vividSquare(spoke) * bulge * 4.0);
    vec2 clipUV = step(0.0, st) * step(st, 1.0);
    float alpha = clipUV.x * clipUV.y * step(dot(st - center, st - center), 0.5) * step(t, 0.9);
    rgb *= alpha;
    float lens = smoothstep(0.03 * size, 0.05 * size, radius);
    vec3 edge = mix(rgb, CAST3(0.0), pupil);
    return vec4(mix(edge, rgb * rgb, pupil * lens), max(pupil, alpha));
}

vec4 vividTelevision(vec2 uv, float t) {
    vec2 p = uv - 0.5;
    p.y *= 1.0 + vividSquare(smoothstep(0.2, 0.6, t)) * g_Height * 0.5;
    p.x *= 1.0 - vividSquare(smoothstep(0.05, 0.25, t)) * 0.8;
    p.x *= 1.0 + vividSquare(smoothstep(0.4, 0.8, t)) * g_Width * 0.25;
    p += 0.5;
    float white = smoothstep(0.1, 0.4, t);
    float black = smoothstep(0.7, 0.81, t);
    float drift = 0.2 * smoothstep(0.0, 0.1, t) * smoothstep(0.2, 0.1, t) - 5.0 * pow(white, 1.4);
    vec2 st = vec2(p.x, frac(p.y + drift));
    float chroma = 0.04 * vividSquare(smoothstep(0.07, 0.2, t));
    vec3 rgb = vividSplit(st, vec2(0.0, chroma), 4.0 * smoothstep(0.1, 0.3, t));
    float margin = (any(p <= 0.0) || any(p >= 1.0)) ? 1.0 : black;
    vec2 trail = smoothstep(15.0, 1.0, p) * smoothstep(-15.0, 0.0, p);
    float halo = pow(margin * trail.y * trail.x, 4.0);
    float grain = vividNoise3(vec3(uv * vividAspect() * 100.0, t * 10.0));
    float snow = smoothstep(-1.0, 1.0, grain) * smoothstep(0.5, 0.4, t) * 0.1;
    snow *= smoothstep(0.5, 0.0, abs(uv.y - 0.5));
    rgb = mix(mix(rgb, CAST3(0.666), white), CAST3(snow), margin);
    rgb = mix(rgb, vec3(0.25, 0.27, 0.33), halo * (1.0 - black));
    return vividCover(rgb, smoothstep(1.0, 0.7, t));
}

float vividAngularNoise(float theta, float y) {
    vec2 p = vec2(floor(theta), y);
    return mix(vividNoise(p), vividNoise(p + vec2(1.0, 0.0)), frac(theta));
}

vec4 vividImpact(vec2 uv, float t) {
    vec2 center = 0.25 + 0.5 * vec2(g_Hash, g_Hash2);
    float pulse = smoothstep(0.0, 0.1, t);
    float shock = smoothstep(0.05, 0.2, t);
    float roll = pow(smoothstep(0.05, 0.5, t), 0.2);
    float zoom = smoothstep(0.4, 1.0, t);
    float move = smoothstep(0.05, 0.1, t) * smoothstep(0.4, 0.05, t)
               + smoothstep(0.6, 0.8, t) * smoothstep(0.9, 0.8, t);
    float theta = roll * 0.4 * g_Hash2 * (g_Hash < 0.5 ? 1.0 : -1.0);
    theta += shock * (1.0 - shock) * 0.3 * sin(shock * 4.0);
    vec2 shake = vec2(vividNoise(vec2(t * 10.0, 0.0)), vividNoise(vec2(t * 10.0, 10.0)));
    vec2 origin = center + shake * 0.02 * move + (center - 0.5) * zoom * (1.0 - zoom);
    vec2 rotated = vividTurn((uv - center) * vividAspect(), theta) / vividAspect();
    vec2 st = origin + rotated * (1.0 - zoom) * (1.0 - roll * 0.05);
    vec2 straight = origin + (uv - center) * (1.0 - zoom) * (1.0 - roll * 0.05);
    vec2 rough = st * (1.0 + 0.02 * vividCloud(st * vividAspect() * 7.0 + g_Hash, 4));
    vec2 d = (rough - center) * vividAspect();
    float radius = length(d);
    float r = pow(radius, 0.3);
    float angle = (atan2(d.x, -d.y) + g_Hash * 99.0) * 10.0;
    float phase = vividAngularNoise(angle, r * 4.0);
    float mask = smoothstep(0.5, 0.2, vividAngularNoise(angle, 0.0));
    float wave = sin(pow(max(0.0, r - 0.25), 0.1) * 120.0 + phase * r * 2.0);
    float ring = smoothstep(0.0, 0.2 + 0.8 * phase, pow(abs(wave), 8.0 + 10.0 * phase));
    mask *= smoothstep(0.6 * pulse, 0.3 * pulse, r - 0.2 * saturate(1.0 - phase));
    mask *= smoothstep(0.25, 0.3, r);
    float core = smoothstep(0.01, 0.017, radius) * smoothstep(0.2, 0.01, radius);
    core = pow(core, 4.0) * pulse;
    core *= 1.0 - vividNoise(rough * 10.0 + g_Hash) * (1.0 - abs(wave * 2.0 - 1.0)) * 2.0;
    vec2 shift = vec2(ddx(ring + phase), -ddy(ring + phase));
    float haze = smoothstep(-0.5, 0.5, vividCloud(vec2(angle * 0.3, r * 4.0), 3));
    float pupil = smoothstep(0.017, 0.01, radius) * pulse;
    float alpha = smoothstep(1.0, 0.9, t) * mix(1.0, smoothstep(0.8, 0.7, t), pupil);
    float opacity = vividSquare(ring * mask * haze) + core - mask * (abs(shift.x) - abs(shift.y));
    vec3 rgb = vividRead(st + shift * mask);
    rgb = mix(rgb, (0.7 + haze) * vec3(0.8, 0.85, 1.0), opacity) * (1.0 - pupil);
    vec2 halo = (straight - center) * vividAspect();
    halo.x *= pow(pulse, 0.1);
    float flash = pulse * (1.0 - pulse);
    halo.y /= sqrt(flash) + 0.00001;
    float glow = vividSquare(4.0 * saturate((1.0 - length(halo)) * flash));
    return vividCover(rgb * (1.0 + glow * vec3(1.0, 0.7, 0.2)), alpha);
}
