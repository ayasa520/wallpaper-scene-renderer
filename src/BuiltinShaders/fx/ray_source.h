// [COMBO] {"combo":"NOISE","default":1}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform sampler2D g_Texture2; // {"default":"util/clouds_256"}
uniform float g_Threshold; // {"material":"raythreshold","default":0.5}
uniform float g_NoiseAmount; // {"material":"noiseamount","default":0.4}
varying vec4 v_Layer;
#if NOISE
varying vec4 v_Drift;

float vividModulation(float alpha) {
    float pattern = texSample2D(g_Texture2, v_Drift.xy).r * texSample2D(g_Texture2, v_Drift.zw).r;
    return mix(alpha, alpha * pattern, g_NoiseAmount);
}
#endif

vec4 vividLightSource(vec4 source) {
    vec3 color = source.rgb * source.a;
    float power = dot(vec3(0.11, 0.59, 0.3), color);
    float coverage = step(g_Threshold, power);
#if MASK
    coverage *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    return vec4(color, 1.0) * coverage;
}
