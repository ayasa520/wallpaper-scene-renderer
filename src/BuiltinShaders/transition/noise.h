#ifndef VIVID_SIMPLEX_INCLUDED
#define VIVID_SIMPLEX_INCLUDED

float vividTile289(float x) { return x - 289.0 * floor(x * (1.0 / 289.0)); }

float vividScramble(float i) {
    return vividTile289(i * (34.0 * i + 10.0));
}

float vividCorner2(vec2 cell, vec2 p) {
    float id = vividScramble(vividScramble(cell.y) + cell.x);
    float x = 2.0 * frac(id / 41.0) - 1.0;
    vec2 gradient = vec2(x - floor(x + 0.5), abs(x) - 0.5);
    float falloff = max(0.0, 0.5 - dot(p, p));
    float scale = 1.79284291400159 - 0.85373472095314 * dot(gradient, gradient);
    falloff *= falloff;
    return falloff * falloff * scale * dot(p, gradient);
}

float vividNoise(vec2 uv) {
    const float unskew = 0.211324865405187;
    vec2 cell = floor(uv + dot(uv, CAST2(0.366025403784439)));
    vec2 p = uv - cell + dot(cell, CAST2(unskew));
    vec2 corner = p.x > p.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    cell = vec2(vividTile289(cell.x), vividTile289(cell.y));
    float noise = vividCorner2(cell, p);
    noise += vividCorner2(cell + corner, p + unskew - corner);
    noise += vividCorner2(cell + 1.0, p - 0.577350269189626);
    return 127.0 * noise;
}

float vividCloud(vec2 uv, int octaves) {
    float sum = 0.0;
    float gain = 0.5;
    for (int i = 0; i < octaves; ++i) {
        sum += gain * vividNoise(uv);
        gain *= 0.5;
        uv *= 2.0;
    }
    return sum;
}

float vividCorner3(vec3 cell, vec3 p) {
    float index = vividScramble(cell.x + vividScramble(cell.y + vividScramble(cell.z)));
    float tile = index - 49.0 * floor(index * (1.0 / 7.0) * (1.0 / 7.0));
    float row = floor(tile / 7.0);
    vec2 coord = vec2(row, floor(tile - row * 7.0));
    vec2 base = coord * (2.0 / 7.0) + (0.5 / 7.0 - 1.0);
    float depth = 1.0 - abs(base.x) - abs(base.y);
    if (depth <= 0.0) base -= 2.0 * floor(base) + 1.0;
    vec3 gradient = vec3(base, depth);
    gradient *= 1.79284291400159 - 0.85373472095314 * dot(gradient, gradient);
    float radius = max(0.0, 0.5 - dot(p, p));
    radius *= radius;
    return radius * radius * dot(gradient, p);
}

float vividNoise3(vec3 q) {
    vec3 cell = floor(q + dot(q, CAST3(1.0 / 3.0)));
    vec3 p = q - cell + dot(cell, CAST3(1.0 / 6.0));
    vec3 higher = step(p.yzx, p);
    vec3 lower = 1.0 - higher.zxy;
    vec3 a = min(higher, lower);
    vec3 b = max(higher, lower);
    cell -= 289.0 * floor(cell * (1.0 / 289.0));
    float sum = vividCorner3(cell, p);
    sum += vividCorner3(cell + a, p - a + 1.0 / 6.0);
    sum += vividCorner3(cell + b, p - b + 1.0 / 3.0);
    sum += vividCorner3(cell + 1.0, p - 0.5);
    return 105.0 * sum;
}
#endif
