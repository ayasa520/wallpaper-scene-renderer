attribute vec3 a_Position;
attribute vec4 a_Color;
uniform mat4 g_ModelViewProjectionMatrix;
varying vec3 v_Normal;

void main() {
    vec3 normal = normalize(2.0 * a_Color.rgb - 1.0);
    v_Normal = mul(vec4(normal, 0.0), g_ModelViewProjectionMatrix).xyz;
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
