// [COMBO] {"combo":"SHADING","default":7}
// [COMBO] {"combo":"BLENDMODE","default":0}
// [COMBO] {"combo":"WRITEALPHA","default":0}
#include "common_blending.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"default":"util/clouds_256"}
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"MASK"}
uniform float g_CloudsAlpha; // {"material":"alpha","default":1}
uniform float g_CloudThreshold; // {"material":"threshold","default":0}
uniform float g_CloudFeather; // {"material":"feather","default":0.5}
uniform float g_CloudLOD; // {"material":"smoothness","default":0}
uniform vec3 g_Color1; // {"material":"colorstart","default":"1 1 1","type":"color"}
uniform vec3 g_Color2; // {"material":"colorend","default":"1 1 1","type":"color"}
varying vec4 v_Layer;
#if PERSPECTIVE == 1
uniform float g_Time;
uniform vec4 g_CloudSpeeds; // {"material":"speed","default":"0.01 0.01 -0.02 -0.02"}
uniform vec4 g_CloudScales; // {"material":"scale","default":"1.3 1.3 0.5 0.5"}
varying vec3 v_Mapped;
#else
varying vec4 v_Clouds;
#endif

void main() {
#if PERSPECTIVE == 1
    vec2 plane = v_Mapped.xy / v_Mapped.z;
    vec4 xy = (plane.xyxy + g_Time * g_CloudSpeeds) * g_CloudScales;
    vec4 uv = vec4(xy.xy, -xy.w, xy.z);
#else
    vec4 uv = v_Clouds;
#endif
    float first = texSample2DLod(g_Texture1, uv.xy, g_CloudLOD).r;
    float second = texSample2DLod(g_Texture1, uv.zw, g_CloudLOD).r;
    float density = smoothstep(g_CloudThreshold, g_CloudThreshold + g_CloudFeather, first * second);
    float coverage = density * g_CloudsAlpha;
#if PERSPECTIVE == 1
    coverage *= step(0.0, v_Mapped.z);
#endif
    vec3 cloud = mix(g_Color2, g_Color1, coverage);
#if SHADING != 0
    cloud *= first;
    cloud *= second;
#endif
#if MASK
    coverage *= texSample2D(g_Texture2, v_Layer.zw).r;
#endif
    vec4 source = texSample2D(g_Texture0, v_Layer.xy);
#if WRITEALPHA
    source.a = coverage;
#endif
    gl_FragColor = vec4(ApplyBlending(BLENDMODE, source.rgb, cloud, coverage), source.a);
}
