attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform float g_Time;
varying vec2 v_Uv;
varying vec2 v_Axis;

void main() {
    float phase = frac(2.0 * g_Time) * 0.78539816339;
    v_Axis = vec2(cos(phase), sin(phase));
    v_Uv = a_TexCoord;
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
