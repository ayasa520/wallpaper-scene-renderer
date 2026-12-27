// [COMBO] {"combo":"BLENDMODE","default":0}
// [COMBO] {"combo":"REFRACT","default":1}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"flowmask","default":"util/noflow"}
uniform sampler2D g_Texture2; // {"default":"util/clouds_256"}
uniform float g_Time;
uniform float g_FlowSpeed; // {"material":"speed","default":1}
uniform float g_FlowPhaseScale; // {"material":"phasescale","default":1}
uniform float g_CloudScale; // {"material":"scale","default":2}
uniform float g_CloudLOD; // {"material":"smoothness","default":0}
uniform float g_CloudThreshold; // {"material":"threshold","default":0}
uniform float g_CloudFeather; // {"material":"feather","default":0.5}
uniform float g_CloudsAlpha; // {"material":"alpha","default":2}
uniform float g_Distortion; // {"material":"distortion","default":1}
uniform vec3 g_Color1; // {"material":"colorstart","default":"1 0.25 0"}
uniform vec3 g_Color2; // {"material":"colorend","default":"1 0.8 0"}
varying vec4 v_Layer;

float vividCloudAt(vec2 uv) {
    return texSample2DLod(g_Texture2, uv, g_CloudLOD).r;
}

float vividAdvection(vec2 uv, vec2 velocity, float clock) {
    vec2 phases = frac(clock + vec2(0.0, 0.5)) - 0.5;
    float first = vividCloudAt(uv + velocity * phases.x);
    float second = vividCloudAt(uv + velocity * phases.y);
    return mix(first, second, 2.0 * abs(phases.x));
}

void main() {
    vec2 direction = 2.0 * (texSample2D(g_Texture1, v_Layer.zw).rg - 0.498);
    float heat = pow(length(direction), 2.0);
    float clock = g_Time * g_FlowSpeed;
    vec2 uv = v_Layer.xy;
    vec2 domain = uv * g_CloudScale;
    float plume = vividAdvection(domain, g_CloudScale * direction * 0.15, clock);
#if REFRACT
    vec2 bend = mix(direction, -direction, plume) * vividCloudAt(domain + clock * 0.1);
    uv += bend * 0.5 * plume * heat * g_Distortion;
#endif
    float phase = frac(plume + clock * 0.2);
    float pulse = smoothstep(0.0, 0.5, phase) * smoothstep(1.0, 0.5, phase);
    float fuel = mix(pulse * heat, 1.0, pow(heat, 4.0));
    float alpha = smoothstep(g_CloudThreshold, g_CloudThreshold + g_CloudFeather, fuel);
    vec3 fire = mix(g_Color2, g_Color1, pulse);
    vec4 base = texSample2D(g_Texture0, uv);
    gl_FragColor = vec4(ApplyBlending(BLENDMODE, base.rgb, fire, g_CloudsAlpha * alpha), base.a);
}
