attribute vec3 a_Position;
attribute vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Resolution;
uniform float u_ResolutionScale; // {"default":0.125,"material":"resolution_scale"}
uniform vec2 u_NewResolution; // {"default":"960 540","material":"new_resolution"}
varying vec2 v_Grid;
varying vec4 v_Stride;

void main() {
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
    vec2 resolution = g_Texture0Resolution.xy;
#if MULTIPLY
    v_Grid = a_TexCoord * resolution * u_ResolutionScale;
    vec2 cells = resolution * u_ResolutionScale;
#else
    v_Grid = a_TexCoord * u_NewResolution;
    vec2 cells = u_NewResolution;
#endif
    v_Stride = 1.0 / vec4(cells, resolution);
}
