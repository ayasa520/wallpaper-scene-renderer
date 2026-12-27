// [COMBO] {"combo":"MODE","default":0}
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
uniform float g_Left; // {"material":"left","default":0}
uniform float g_Right; // {"material":"right","default":0}
uniform float g_Top; // {"material":"top","default":0}
uniform float g_Bottom; // {"material":"bottom","default":0}
uniform float g_TextureReductionScale;
uniform vec4 g_Texture0Resolution;
uniform mat4 g_ModelViewProjectionMatrix;
varying vec2 v_Uv;

void main() {
    vec2 ends = a_TexCoord.yx;
    vec2 shift = step(ends, CAST2(0.5)) * vec2(g_Top, g_Left)
               + step(CAST2(0.5), ends) * vec2(g_Bottom, g_Right);
    vec3 p = a_Position;
    v_Uv = a_TexCoord;
#if MODE == 1
    vec2 size = g_Texture0Resolution.zw;
    size *= g_TextureReductionScale;
    p.xy += size * shift;
#elif MODE == 0
    v_Uv += vec2(-shift.x, shift.y);
#endif
    gl_Position = mul(vec4(p, 1.0), g_ModelViewProjectionMatrix);
}
