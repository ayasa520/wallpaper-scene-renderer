uniform sampler2D g_Texture0;
varying vec2 v_Pixel;
varying vec2 v_Uv;
#if DEPTHAWARE
uniform sampler2D g_Texture1;
#include "common_depth.h"

// Use a 3x3 tent in image space and reject neighbors across depth edges.
vec3 vividVolumeBlur() {
    float z = LinearizeSceneDepth(texSample2D(g_Texture1, v_Uv).r);
    vec2 bound = 0.5 * v_Pixel;
    vec4 sum = vec4(4.0 * texSample2D(g_Texture0, v_Uv).rgb, 4.0);
    [unroll]
    for (int index = 0; index < 9; ++index) {
        if (index == 4) continue;
        vec2 d = vec2(float(index % 3 - 1), float(index / 3 - 1));
        vec2 uv = clamp(v_Uv + d * v_Pixel, bound, 1.0 - bound);
        float other = LinearizeSceneDepth(texSample2D(g_Texture1, uv).r);
        float weight = (index % 2 == 0 ? 1.0 : 2.0) * CalculateVolumetricsDepthWeight(z, other);
        sum += vec4(texSample2D(g_Texture0, uv).rgb, 1.0) * weight;
    }
    return sum.rgb / max(sum.a, 0.00001);
}
#else
#include "common_blur.h"
vec3 vividVolumeBlur() {
#if VERTICAL
    return blur3(v_Uv, vec2(0.0, v_Pixel.y));
#else
    return blur3(v_Uv, vec2(v_Pixel.x, 0.0));
#endif
}
#endif
void main() {
    gl_FragColor = vec4(vividVolumeBlur(), 1.0);
}
