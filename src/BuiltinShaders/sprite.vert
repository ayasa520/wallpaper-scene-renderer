uniform mat4 g_AltModelMatrix;
uniform mat4 g_ViewProjectionMatrix;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;

void main() {
    vec2 corner = (a_TexCoord - 0.5) * vec2(1.0, -1.0);
    vec4 world = mul(vec4(corner, 0.0, 1.0), g_AltModelMatrix);
    gl_Position = mul(world, g_ViewProjectionMatrix);
    v_Uv = a_TexCoord;
}
