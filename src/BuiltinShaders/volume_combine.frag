// [COMBO] {"default":1,"combo":"DEPTHAWARE"}
uniform sampler2D g_Texture0;
varying vec2 v_Uv;
#if DEPTHAWARE
#include "common_depth.h"
uniform sampler2D g_Texture1;
uniform vec4 g_Texture0Resolution;

// Interpolate the four adjacent light samples in the smaller target.
// Their depths decide how much light crosses a silhouette.
vec3 vividUpsample() {
    vec2 size = g_Texture0Resolution.xy;
    vec2 pixel = 1.0 / size;
    vec2 position = v_Uv * size - 0.5;
    vec2 fraction = frac(position);
    float z = LinearizeSceneDepth(texSample2D(g_Texture1, v_Uv).r);
    vec3 sum = vec3(0.0, 0.0, 0.0);
    vec4 weights;
    [unroll]
    for (int corner = 0; corner < 4; ++corner) {
        vec2 side = vec2(float(corner & 1), float(corner >> 1));
        vec2 uv = (floor(position) + (side + 0.5)) * pixel;
        uv = clamp(uv, pixel * 0.5, 1.0 - pixel * 0.5);
        float sampleZ = LinearizeSceneDepth(texSample2D(g_Texture1, uv).r);
        vec2 distanceWeight = vec2(side.x == 0.0 ? 1.0 - fraction.x : fraction.x,
                                   side.y == 0.0 ? 1.0 - fraction.y : fraction.y);
        weights[corner] = distanceWeight.x * distanceWeight.y * CalculateVolumetricsDepthWeight(z, sampleZ);
        sum += texSample2D(g_Texture0, uv).rgb * weights[corner];
    }
    return sum / max(0.00001, dot(weights, vec4(1.0, 1.0, 1.0, 1.0)));
}
#endif
void main() {
#if DEPTHAWARE
    vec3 light = vividUpsample();
#else
    vec3 light = texSample2D(g_Texture0, v_Uv).rgb;
#endif
    float peak = max(max(light.r, light.g), light.b);
    vec3 tint = light / max(0.0001, peak);
    gl_FragColor = vec4(tint, 1.0 - exp(-peak));
}
