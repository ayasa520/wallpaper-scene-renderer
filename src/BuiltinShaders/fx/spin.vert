#include "fx/orbit.h"
#include "fx/jitter.h"
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
uniform vec4 g_Texture1Resolution;
uniform float g_Time;
uniform float g_Speed; // {"material":"speed","default":1}
uniform float g_Phase; // {"material":"phase","default":0}
uniform float g_NoiseSpeed; // {"material":"noisespeed","default":5}
uniform float g_NoiseAmount; // {"material":"noiseamount","default":1}
uniform vec2 g_Friction; // {"material":"friction","default":"1 1"}
varying vec4 v_Layer;
varying vec4 v_Orbit;

float vividSpinAngle() {
    float phase = M_PI_2 * g_Phase;
#if NOISE
    phase += g_NoiseAmount * (vividJitter(g_NoiseSpeed * g_Time, 0.0, g_Friction) - 1.0);
#endif
    return g_Speed * g_Time + phase;
}

void main() {
    float aspect = g_Texture0Resolution.z / g_Texture0Resolution.w;
    vec2 p = vividOrbitSpace(a_TexCoord, aspect);
    vec2 uv = vividOrbitUV(rotateVec2(p, vividSpinAngle()), aspect);
#if ELLIPTICAL
    p = rotateVec2(p, -g_Axis);
#endif
    v_Orbit = vec4(uv, p + g_SpinCenter);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
