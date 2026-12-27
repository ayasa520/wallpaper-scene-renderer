uniform mat4 g_EffectModelViewProjectionMatrix;
uniform mat4 g_ModelViewProjectionMatrix;
attribute vec2 a_TexCoord;
attribute vec3 a_Position;
varying vec2 v_Local;
varying vec3 v_Frame;

void main() {
    vec4 corner = vec4(a_Position, 1.0);
    // Rasterize into the layer while projecting the same corner into the
    // full frame. Perspective division must follow interpolation.
    vec4 clip = mul(corner, g_EffectModelViewProjectionMatrix);
    v_Frame = vec3(clip.x, -clip.y, clip.w);
    v_Local = a_TexCoord;
    gl_Position = mul(corner, g_ModelViewProjectionMatrix);
}
