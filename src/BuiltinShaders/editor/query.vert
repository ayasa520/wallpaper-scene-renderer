attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform vec3 g_ViewRight;
uniform vec3 g_ViewUp;
uniform mat4 g_ModelViewProjectionMatrix;

void main() {
    vec2 d = a_TexCoord - 0.5;
    vec3 p = a_Position + 0.5 * (d.x * g_ViewRight + d.y * g_ViewUp);
    gl_Position = mul(vec4(p, 1.0), g_ModelViewProjectionMatrix);
#if !WORLDSPACE
#if REVERSEDEPTH
    gl_Position.z = 1e-7;
#else
    gl_Position.z = gl_Position.w * 0.999;
#endif
#endif
}
