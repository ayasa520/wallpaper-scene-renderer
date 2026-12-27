#include "passes/box.h"
uniform float g_BloomStrength;
uniform vec3 g_BloomTint;
uniform float g_BloomThreshold;

void main() {
    vec3 rgb = vividBoxMean().rgb;
    float peak = max(rgb.r, max(rgb.g, rgb.b));
    rgb *= saturate(peak - g_BloomThreshold);
    float gray = dot(rgb, vec3(0.2989, 0.587, 0.114));
    vec3 chroma = 2.0 * rgb - gray;
    gl_FragColor = vec4(max(0.0, chroma * g_BloomStrength * g_BloomTint), 1.0);
}
