#include "fx/ray_source.h"

void main() {
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy);
    vec4 source = vividLightSource(pixel);
#if NOISE
    source.a *= vividModulation(pixel.a);
#endif
    gl_FragColor = source;
}
