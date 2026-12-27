// The parent projection selects a source region. Rasterize the UV rectangle
// and let the fragment shader divide by the interpolated homogeneous depth.
uniform mat4 g_ModelViewProjectionMatrix;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec4 v_Clip;
void main() {
    v_Clip = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    gl_Position = vec4(2.0 * a_TexCoord.x - 1.0, 1.0 - 2.0 * a_TexCoord.y, 0.0, 1.0);
}
