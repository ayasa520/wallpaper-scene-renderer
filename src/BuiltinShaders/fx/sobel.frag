// [COMBO] {"combo":"BLENDMODE","default":0}
#include "common.h"
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform float g_BlendAlpha; // {"material":"alpha","default":1}
uniform float g_BlendBrightness; // {"material":"brightness","default":1}
uniform vec3 g_OutlineColor1; // {"material":"outlinecolor","default":"0 0 0","type":"color"}
uniform vec3 g_OutlineColor2; // {"material":"outlinecolorbg","default":"1 1 1","type":"color"}
uniform float g_DetectionThreshold; // {"material":"detectthreshold","default":0.5}
uniform float g_DetectionMultiply; // {"material":"detectmultiply","default":1}
varying vec2 v_Taps[9];

vec3 vividTap(int i) {
    return texSample2D(g_Texture0, v_Taps[i]).rgb;
}

// Apply the same signed Sobel stencil in the two orthogonal directions.
float vividEdge(int positive, int negative, int stride) {
    vec3 delta = vividTap(positive) - vividTap(negative);
    delta += (vividTap(positive + stride) - vividTap(negative + stride)) * 2.0;
    delta = delta + vividTap(positive + 2 * stride) - vividTap(negative + 2 * stride);
    return abs(greyscale(delta));
}

void main() {
    float magnitude = vividEdge(2, 0, 3) + vividEdge(0, 6, 1);
    float coverage = min(1.0, max(0.0, magnitude - g_DetectionThreshold) * g_DetectionMultiply);
    vec3 ink = mix(g_OutlineColor2, g_OutlineColor1, coverage) * g_BlendBrightness;
    vec4 center = texSample2D(g_Texture0, v_Taps[4]);
    gl_FragColor = vec4(ApplyBlending(BLENDMODE, center.rgb, ink, g_BlendAlpha), center.a);
}
