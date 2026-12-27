uniform sampler2D g_Texture0;
varying vec2 v_Uv;
varying vec4 v_Horizontal;
varying vec4 v_Vertical;

void main() {
    // Mirror the normal component at each boundary of the velocity grid.
    vec2 reflected = -texSample2D(g_Texture0, v_Uv).xy;
    float x0 = v_Horizontal.x < 0.0 ? reflected.x : texSample2D(g_Texture0, v_Horizontal.xy).x;
    float x1 = v_Horizontal.z > 1.0 ? reflected.x : texSample2D(g_Texture0, v_Horizontal.zw).x;
    float y0 = v_Vertical.y < 0.0 ? reflected.y : texSample2D(g_Texture0, v_Vertical.xy).y;
    float y1 = v_Vertical.w > 1.0 ? reflected.y : texSample2D(g_Texture0, v_Vertical.zw).y;
    gl_FragColor = vec4((x1 - x0 + y1 - y0) * 0.5, 0.0, 0.0, 1.0);
}
