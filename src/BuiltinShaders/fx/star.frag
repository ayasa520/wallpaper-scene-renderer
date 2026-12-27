// [COMBO] {"combo":"SAMPLES","default":1}
#if SAMPLES == 0
#define VIVID_LIGHT_SAMPLES 4
#elif SAMPLES == 1
#define VIVID_LIGHT_SAMPLES 8
#elif SAMPLES == 2
#define VIVID_LIGHT_SAMPLES 15
#elif SAMPLES == 3
#define VIVID_LIGHT_SAMPLES 30
#else
#define VIVID_LIGHT_SAMPLES 50
#endif
#include "fx/ray_integral.h"
uniform float g_Length; // {"material":"raylength","default":0.1}
varying vec2 v_Uv;
varying vec2 v_Directions[5];

void main() {
    vec4 sum = CAST4(0.0);
    for (int i = 0; i < EDGES; ++i)
        sum += vividRay(v_Uv, v_Directions[i], g_Length);
    gl_FragColor = vividRadiance(sum);
}
