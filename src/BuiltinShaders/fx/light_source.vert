uniform float g_Time;
uniform float g_NoiseSpeed; // {"material":"noisespeed","default":0.15}
uniform float g_NoiseScale; // {"material":"noisescale","default":3}
uniform vec4 g_Texture1Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Layer;
#if NOISE
varying vec4 v_Drift;
#endif

void main() {
    gl_Position = vec4(a_Position, 1.0);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
#if NOISE
    vec2 secondary = vec2(-a_TexCoord.x, a_TexCoord.y) * 0.633;
    secondary += (vec2(g_Time, -g_Time) * 0.5) * g_NoiseSpeed;
    v_Drift = vec4(a_TexCoord + g_Time * g_NoiseSpeed, secondary) * g_NoiseScale;
#endif
}
