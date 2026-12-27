uniform mat4 g_AltViewProjectionMatrix;
uniform mat4 g_ViewProjectionMatrix;
attribute vec3 a_Position;

void main() {
    vec4 world = mul(vec4(a_Position, 1.0), g_AltViewProjectionMatrix);
    gl_Position = mul(world, g_ViewProjectionMatrix);
}
