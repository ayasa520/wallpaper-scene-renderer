uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture1Resolution;
uniform float g_Time;
uniform float g_FlowSpeed; // {"material":"speed","default":1}
uniform float g_PhaseFeather; // {"material":"feather","default":0.4}
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Layer;
varying vec4 v_Cycles;
varying vec2 v_Weight;

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture1Resolution.zw / g_Texture1Resolution.xy);
    float t = g_Time * g_FlowSpeed;
    vec2 pairTime = vec2(t, 0.25 + t);
    v_Cycles = frac(pairTime.xxyy + vec4(0.0, 0.5, 0.0, 0.5)) - 0.5;
    vec2 ramp = abs(v_Cycles.xz) * 2.0;
    v_Weight = smoothstep(CAST2(0.5 - g_PhaseFeather), CAST2(0.5 + g_PhaseFeather), ramp);
}
