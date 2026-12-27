// [COMBO] {"combo":"BLENDMODE","default":0}
// [COMBO] {"combo":"EDGEGLOW","default":0}
#include "fx/overlay_color.h"
uniform sampler2D g_Texture2; // {"mode":"opacitymask","default":"util/clouds_256"}
uniform sampler2D g_Texture3; // {"mode":"opacitymask","combo":"OPACITYMASK","default":"util/white"}
uniform float g_GradientScale; // {"material":"gradientscale","default":0.05}
uniform float g_EdgeBrightness; // {"material":"edgebrightness","default":1}
uniform vec3 g_EdgeColor; // {"material":"edgecolor","default":"1 0.75 0","type":"color"}

void main() {
    vec2 uv = vividDetailUV();
    float noiseLevel = texSample2D(g_Texture2, uv).r;
    float low = saturate(noiseLevel - g_GradientScale);
    float high = saturate(noiseLevel + g_GradientScale);
    float fade = smoothstep(low, high, g_Multiply);
    float coverage = 1.0;
#if OPACITYMASK
    coverage = texSample2D(g_Texture3, v_OpacityUV).r;
#endif
    float weight = vividDetailCoverage(uv) * (fade * coverage);
    vec4 pixel = vividOverlay(texSample2D(g_Texture0, v_Layer.xy),
                              texSample2D(g_Texture1, uv), weight);
#if EDGEGLOW
    float halfBand = 0.5 * g_GradientScale;
    float edge = step(noiseLevel - halfBand, g_Multiply) * step(g_Multiply, noiseLevel + halfBand);
    edge *= step(0.01, g_Multiply) * step(g_Multiply, 0.999) * coverage;
    pixel.rgb = max(CAST3(0.0), mix(pixel.rgb, g_EdgeColor, edge * g_EdgeBrightness));
#endif
    gl_FragColor = pixel;
}
