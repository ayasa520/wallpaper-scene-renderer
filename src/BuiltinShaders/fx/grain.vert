attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform float g_Time;
uniform float g_NoiseScale; // {"material":"scale","default":10}
uniform vec4 g_Texture0Resolution;
uniform vec4 g_Texture2Resolution;
varying vec4 v_Layer;
varying vec4 v_Grain;

void main() {
    float timePart = frac(g_Time);
    vec2 zoom = vec2(g_Texture0Resolution.z / g_Texture0Resolution.w, 1.0);
    vec2 forward = (a_TexCoord + timePart) * g_NoiseScale;
    vec2 backward = (a_TexCoord - 2.5 * timePart) * g_NoiseScale * 0.52;
    v_Grain = vec4(forward * zoom, backward * zoom);
    v_Layer = vec4(a_TexCoord, a_TexCoord * g_Texture2Resolution.zw / g_Texture2Resolution.xy);
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
