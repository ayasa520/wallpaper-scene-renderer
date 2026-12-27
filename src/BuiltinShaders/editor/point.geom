uniform vec3 g_Screen;
uniform mat4 g_ModelViewProjectionMatrix;
in vec4 gl_Position;
in vec4 v_PointColor;
out vec4 gl_Position;
out vec4 v_Tint;

[maxvertexcount(4)]
void main() {
    vec4 pointData = IN[0].gl_Position;
    vec4 clip = mul(vec4(pointData.xyz, 1.0), g_ModelViewProjectionMatrix);
    float r = min(1.0, 1080.0 / g_Screen.y);
    vec2 extent = vec2(r / g_Screen.z, r) * pointData.w * 0.002;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        PS_INPUT corner;
        corner.v_Tint = IN[0].v_PointColor;
        vec2 signs = vec2(i < 2 ? -1.0 : 1.0, (i & 1) ? -1.0 : 1.0);
        corner.gl_Position = vec4(clip.xyz / clip.w, 1.0);
        corner.gl_Position.xy += extent * signs;
        OUT.Append(corner);
    }
}
