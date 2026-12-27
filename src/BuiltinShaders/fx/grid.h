uniform vec4 g_Texture0Resolution;
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
varying vec4 v_Horizontal;
varying vec4 v_Vertical;

vec4 vividNeighbors() {
    vec2 cell = 1.0 / g_Texture0Resolution.xy;
    v_Uv = a_TexCoord;
    vec2 dx = vec2(cell.x, 0.0);
    vec2 dy = vec2(0.0, cell.y);
    v_Horizontal = vec4(a_TexCoord - dx, a_TexCoord + dx);
    v_Vertical = vec4(a_TexCoord - dy, a_TexCoord + dy);
    return vec4(a_Position, 1.0);
}
