#ifndef VIVID_BLUR_INCLUDED
#define VIVID_BLUR_INCLUDED

// A sigma-2 Gaussian integrated over pixel cells, normalized per radius.
// Combine neighboring taps for bilinear sampling. For adjacent weights a,b
// at i,i+1 the sample lies at i + b/(a+b) and contributes weight a+b.
vec4 vividFourTaps(vec2 p, vec2 q, vec2 r, vec2 s) {
    vec4 sum = texSample2D(g_Texture0, p) * 0.202817553;
    sum += texSample2D(g_Texture0, q) * 0.404485661;
    sum += texSample2D(g_Texture0, r) * 0.321393354;
    sum += texSample2D(g_Texture0, s) * 0.071303432;
    return sum;
}

vec4 vividGaussianPair(vec4 sum, vec2 pivot, vec2 offset, vec2 base, float weight) {
    sum += texSample2D(g_Texture0, pivot + offset + base) * weight;
    sum += texSample2D(g_Texture0, pivot - offset + base) * weight;
    return sum;
}

vec4 vividSevenTaps(vec2 uv, vec2 pivot, vec2 base, vec2 nearTap, vec2 midTap, vec2 farTap) {
    vec4 sum = texSample2D(g_Texture0, uv) * 0.197640653;
    sum = vividGaussianPair(sum, pivot, nearTap, base, 0.295985506);
    sum = vividGaussianPair(sum, pivot, midTap, base, 0.093533362);
    return vividGaussianPair(sum, pivot, farTap, base, 0.011660806);
}

vec4 blur3a(vec2 uv, vec2 stepUV) {
    vec4 first = texSample2D(g_Texture0, uv + stepUV);
    vec4 middle = texSample2D(g_Texture0, uv);
    vec4 last = texSample2D(g_Texture0, uv - stepUV);
    return first * 0.25 + middle * 0.5 + last * 0.25;
}

vec4 blur7a(vec2 uv, vec2 d) {
    return vividFourTaps(uv + d * 2.35156440, uv + d * 0.469433780,
                         uv - d * 1.40919988, uv - d * 3.0);
}

vec4 blur13a(vec2 uv, vec2 d) {
    return vividSevenTaps(uv, uv, vec2(0.0, 0.0),
                          d * 1.40919988, d * 3.29793481, d * 5.20629008);
}

vec3 blur3(vec2 uv, vec2 d) { return blur3a(uv, d).rgb; }
vec3 blur7(vec2 uv, vec2 d) { return blur7a(uv, d).rgb; }
vec3 blur13(vec2 uv, vec2 d) { return blur13a(uv, d).rgb; }

vec2 blurRotateVec2(vec2 v, float angle) {
    vec2 axis = vec2(cos(angle), sin(angle));
    return v.x * axis + v.y * vec2(-axis.y, axis.x);
}

vec2 vividArc(vec2 arm, float angle) {
    return blurRotateVec2(arm, angle) - arm;
}

vec4 blurRadial3a(vec2 uv, vec2 pivot, float amount) {
    vec2 arm = uv - pivot;
    vec4 middle = texSample2D(g_Texture0, pivot + arm) * 0.5;
    return vividGaussianPair(middle, pivot, vividArc(arm, amount * 0.025), arm, 0.25);
}

vec4 blurRadial7a(vec2 uv, vec2 pivot, float amount) {
    vec2 arm = uv - pivot;
    float rad = amount * 0.025;
    return vividFourTaps(pivot + vividArc(arm, 2.35156440 * rad) + arm,
                         pivot + vividArc(arm, 0.469433780 * rad) + arm,
                         pivot + vividArc(arm, -1.40919988 * rad) + arm,
                         pivot + vividArc(arm, -3.0 * rad) + arm);
}

vec4 blurRadial13a(vec2 uv, vec2 pivot, float amount) {
    vec2 arm = uv - pivot;
    float rad = amount * 0.025;
    return vividSevenTaps(uv, pivot, arm, vividArc(arm, rad * 1.40919988),
                          vividArc(arm, rad * 3.29793481), vividArc(arm, rad * 5.20629008));
}
#endif
