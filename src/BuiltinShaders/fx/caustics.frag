// [COMBO] {"combo":"BLENDMODE","default":32}
// [COMBO] {"combo":"MODE","default":0}
#include "common_blending.h"
uniform sampler2D g_Texture0; // {"material":"framebuffer"}
uniform sampler2D g_Texture1; // {"mode":"opacitymask","combo":"MASK"}
uniform sampler2D g_Texture2; // {"default":"pattern/voronoi_local"}
uniform sampler2D g_Texture3; // {"default":"util/uniform_256"}
uniform sampler2D g_Texture4; // {"default":"util/perlin_256"}
uniform sampler2D g_Texture5; // {"default":"pattern/voronoi"}
uniform vec4 g_Texture0Resolution;
uniform float g_Time;
uniform float u_brightness; // {"material":"ui_editor_properties_brightness","default":1}
uniform float u_glow; // {"material":"ui_editor_properties_glow","default":0.5}
uniform float u_scale; // {"material":"ui_editor_properties_granularity","default":2}
uniform float u_speed; // {"material":"ui_editor_properties_speed","default":1}
uniform float u_timeoffset; // {"material":"ui_editor_properties_time_offset","default":0}
uniform float u_distortion; // {"material":"ui_editor_properties_distortion","default":1}
uniform float u_chromatic; // {"material":"ui_editor_properties_chromatic_aberration","default":1}
uniform float u_blur; // {"material":"ui_editor_properties_blur","default":0}
uniform vec3 u_color1; // {"material":"ui_editor_properties_color_start","type":"color","default":"0.7 0.9 1"}
uniform vec3 u_color2; // {"material":"ui_editor_properties_color_end","type":"color","default":"0.4 0.6 1"}
varying vec4 v_Layer;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

vec2 vividDisturbance(vec2 uv) {
    // Keep the signed remap at the sampled width. Narrowing before the
    // remap can change contraction and move the following texture lookup.
    vec4 signedNoise = texSample2D(g_Texture3, uv) * 2.0 - 1.0;
    return signedNoise.xy * 0.025 * u_distortion;
}

void main() {
    vec2 p = v_Layer.xy;
    float mask = 1.0;
#if MASK
    mask = texSample2D(g_Texture1, v_Layer.zw).r;
#endif
#if PERSPECTIVE == 1
    p = v_Mapped.xy / v_Mapped.z;
    vec2 inside = step(abs(p - 0.5), CAST2(0.5));
    mask *= inside.x * inside.y;
#endif
    p.x *= g_Texture0Resolution.x / g_Texture0Resolution.y;
    p *= u_scale;
    float t = g_Time * u_speed;
    t += u_timeoffset;
    vec2 drift = p * 0.05 + t * 0.01;
    vec2 displacement = texSample2D(g_Texture4, drift).xy * 2.0 - 1.0;
    vec2 palette = texSample2D(g_Texture3, p * 0.01333 + t * 0.003777).xy;
    vec2 uv = p + vividDisturbance(p * 0.02 + vec2(t * 0.005, 0.0));
    uv += vividDisturbance(p * 0.0333 + vec2(0.0, t * 0.004111));
    uv += displacement * u_distortion;
    vec2 split = vec2(0.01 * u_chromatic, 0.0);
    vec3 focus = vec3(texSample2D(g_Texture2, uv - split).r, texSample2D(g_Texture2, uv).r,
                      texSample2D(g_Texture2, uv + split).r);
    float glow = texSample2D(g_Texture5, uv).r;
    focus = mix(focus, CAST3(glow), u_blur);
#if MODE == 1
    float threshold = max(0.3, palette.x - displacement.x);
    float grain = texSample2D(g_Texture3, drift).r;
    float fleck = smoothstep(threshold, threshold - 0.001, focus.g) * step(0.3, grain * focus.g);
    float peak = smoothstep(threshold, threshold + 0.001, focus.g) + fleck;
    float intensity = saturate(peak + glow * u_glow);
    vec3 color = u_brightness * mix(u_color1, u_color2, smoothstep(0.0, 0.5, palette.x));
#else
    float power = dot(focus, CAST3(0.33333)) + glow * u_glow;
    float intensity = smoothstep(palette.x * 0.8, 1.0 - palette.y * 0.2, power);
    vec3 color = (u_brightness * mix(u_color1, u_color2, palette.x)) * focus;
#endif
    vec4 background = texSample2D(g_Texture0, v_Layer.xy);
    gl_FragColor = vec4(ApplyBlending(BLENDMODE, background.rgb, color, mask * intensity), background.a);
}
