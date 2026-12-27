attribute vec3 a_Position;
uniform mat4 g_AltViewProjectionMatrix;
uniform mat4 g_ViewProjectionMatrix;
varying vec4 v_RayStart;

void main() {
#if FULLSCREEN
    v_RayStart = vec4(a_Position.xy, 0.0, 1.0);
#if REVERSEDEPTH
    v_RayStart.z = 1.0;
#endif
#else
    vec4 hull = vec4(a_Position, 1.0);
#if !POINTLIGHT
    hull.xy *= 0.99;
#endif
    vec4 world = mul(hull, g_AltViewProjectionMatrix);
    v_RayStart = mul(world, g_ViewProjectionMatrix);
#endif
    gl_Position = v_RayStart;
}
