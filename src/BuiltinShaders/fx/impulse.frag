uniform sampler2D g_Texture0;
uniform vec4 g_PointerState;
uniform float g_Frametime;
varying vec2 v_Uv;
varying vec4 v_Path;
varying vec3 v_Brush;

void main() {
    vec4 previous = texSample2D(g_Texture0, v_Uv);
    vec2 motion = v_Path.zw - v_Path.xy;
    float extent = length(motion) + 0.0001;
    vec2 tangent = motion / extent;
    float along = dot(tangent, v_Uv - v_Path.xy);
    float activeBrush = extent <= 0.1 || (along >= 0.0 && along <= extent) ? 1.0 : 0.0;
#if PERSPECTIVE == 1
    vec4 inside = step(abs(v_Path - 0.5), CAST4(0.5));
    activeBrush *= inside.x * inside.y * inside.z * inside.w;
#endif
    vec2 nearest = v_Path.xy + tangent * (saturate(along / extent) * extent);
    vec2 local = (v_Uv - nearest) * v_Brush.xy;
    float pressure = saturate(1.0 - length(local)) * activeBrush;
    pressure *= min(g_Frametime, 1.0 / 30.0) / 0.02;
    pressure *= v_Brush.z + 5.0 * g_PointerState.z;
    gl_FragColor = previous + saturate(vec4(local, -local)) * pressure;
}
