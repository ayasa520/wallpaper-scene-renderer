attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
varying vec4 v_Paint;

void main() {
    v_Paint = vec4(a_Position.xy, a_TexCoord);
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
