uniform float g_Time;
uniform float g_NoiseSpeed; // {"material":"noisespeed","default":0.15}
uniform sampler2D g_Texture2; // {"default":"util/noise"}

float vividTurbulence() {
    vec2 uv = vec2(g_Time * 0.08333333, g_Time * 0.02777777) * g_NoiseSpeed;
    float phase = texSample2D(g_Texture2, uv).r * 3.141 * 2.0;
    return sin(phase) * g_NoiseAmount;
}
