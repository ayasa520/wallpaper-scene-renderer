uniform sampler2D g_Texture0;
uniform vec4 g_RenderVar0;
varying vec2 v_Uv;
#if UPSAMPLE
uniform float g_BloomScatter;
#endif
#if BLOOM
uniform vec4 g_BloomBlendParams;
uniform float g_BloomStrength;
uniform vec3 g_BloomTint;

vec3 vividBrightPass(vec3 rgb) {
    float peak = max(max(rgb.r, rgb.g), rgb.b);
    float knee = clamp(peak - g_BloomBlendParams.y, 0.0, g_BloomBlendParams.z);
    float energy = max(peak - g_BloomBlendParams.x, knee * knee * g_BloomBlendParams.w);
    float gain = energy / max(peak, 1e-5);
    return rgb * (gain * g_BloomStrength * g_BloomTint);
}
#endif

#if BICUBIC
// Combine adjacent cubic B-spline coefficients into one bilinear lookup
// per pair. Return their two coordinates and the first pair's weight.
vec3 vividSplineAxis(float pos, float stepUV) {
    float center = pos * (0.5 / stepUV) - 0.5;
    float f = frac(center);
    float g = 1.0 - f;
    vec2 outer = vec2(g * g * g, f * f * f);
    vec2 inner = 4.0 + vec2(f * f, g * g) * (3.0 * vec2(f, g) - 6.0);
    vec2 mass = outer + inner;
    vec2 taps = center - f + vec2(-0.5, 1.5) + vec2(inner.x, outer.y) / mass;
    return vec3(taps * (2.0 * stepUV), mass.x / (mass.x + mass.y));
}
#endif

vec3 vividPyramidTap(vec2 delta) {
    vec2 uv = v_Uv + delta;
#if BICUBIC
    vec3 x = vividSplineAxis(uv.x, g_RenderVar0.x);
    vec3 y = vividSplineAxis(uv.y, g_RenderVar0.y);
    vec3 first = mix(texSample2D(g_Texture0, vec2(x.y, y.x)).rgb,
                     texSample2D(g_Texture0, vec2(x.x, y.x)).rgb, x.z);
    vec3 second = mix(texSample2D(g_Texture0, vec2(x.y, y.y)).rgb,
                      texSample2D(g_Texture0, vec2(x.x, y.y)).rgb, x.z);
    return mix(second, first, y.z);
#else
    return texSample2D(g_Texture0, uv).rgb;
#endif
}

void main() {
    vec3 rgb = vividPyramidTap(g_RenderVar0.xy);
    rgb += vividPyramidTap(g_RenderVar0.zy);
    rgb += vividPyramidTap(g_RenderVar0.xw);
    rgb += vividPyramidTap(g_RenderVar0.zw);
#if UPSAMPLE
    rgb *= 0.25 * g_BloomScatter;
#else
    rgb *= 0.25;
#endif
#if BLOOM
    rgb = vividBrightPass(max(0.0, rgb));
#endif
    gl_FragColor = vec4(rgb, 1.0);
}
