#include "fx/ray_source.h"
uniform float g_NoiseSmoothness; // {"material":"noisesmoothness","default":0.2}

void main() {
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy);
    vec4 source = vividLightSource(pixel);
#if NOISE
    float smoothness = g_NoiseSmoothness;
    source.a *= smoothstep(0.5 - smoothness, 0.5 + smoothness, vividModulation(pixel.a));
#endif
    gl_FragColor = source;
}
