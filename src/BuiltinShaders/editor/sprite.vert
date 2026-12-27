attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec3 g_ViewUp;
uniform vec3 g_ViewRight;
varying vec2 v_Uv;

void main() {
    v_Uv = a_TexCoord;
    vec2 offset = (a_TexCoord - 0.5) * vec2(0.5, -0.5);
    vec3 sprite = a_Position + (g_ViewRight * offset.x + g_ViewUp * offset.y);
    gl_Position = mul(vec4(sprite, 1.0), g_ModelViewProjectionMatrix);
}
