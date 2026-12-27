attribute vec3 a_Position;
varying vec4 v_RayStart;

void main() {
#if REVERSEDEPTH
    float nearZ = 1.0;
#else
    float nearZ = 0.0;
#endif
    v_RayStart = vec4(a_Position.xy, nearZ, 1.0);
    gl_Position = v_RayStart;
}
