attribute vec4 a_PositionVec4;
attribute vec4 a_Color;
#if GS_ENABLED
varying vec4 v_PointColor;
#else
in uint gl_VertexID;
uniform vec3 g_Screen;
uniform mat4 g_ModelViewProjectionMatrix;
varying vec4 v_Tint;
#endif

void main() {
#if GS_ENABLED
    v_PointColor = a_Color;
    gl_Position = a_PositionVec4;
#else
    vec4 p = mul(vec4(a_PositionVec4.xyz, 1.0), g_ModelViewProjectionMatrix);
    float r = min(1.0, 1080.0 / g_Screen.y) * a_PositionVec4.w * 0.002;
    vec2 corner = vec2((gl_VertexID & 2) ? 1.0 : -1.0, (gl_VertexID & 1) ? -1.0 : 1.0);
    gl_Position = vec4(p.xyz / p.w, 1.0);
    gl_Position.xy += corner * vec2(r / g_Screen.z, r);
    v_Tint = a_Color;
#endif
}
