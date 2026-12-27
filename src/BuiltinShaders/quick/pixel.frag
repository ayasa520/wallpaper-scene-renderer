// [COMBO] {"default":1,"combo":"POINTFILTER","material":"ui_editor_properties_point_filter"}
// [COMBO] {"default":1,"combo":"MULTIPLY","material":"ui_editor_properties_multiply"}
uniform sampler2D g_Texture0; // {"material":"framebuffer","hidden":true}
uniform vec4 g_Texture0Resolution;
varying vec2 v_Grid;
varying vec4 v_Stride;

void main() {
#if POINTFILTER
    vec2 gridUV = round(v_Grid) * v_Stride.xy;
    vec2 cell = round(gridUV * g_Texture0Resolution.xy);
    vec2 uv = cell * v_Stride.zw + v_Stride.zw * 0.5;
    gl_FragColor = texSample2D(g_Texture0, uv);
#else
    vec2 origin = floor(v_Grid) * v_Stride.xy;
    vec4 taps = vec4(origin, origin + v_Stride.xy);
    vec2 f = frac(v_Grid);
    vec2 g = 1.0 - f;
    vec4 rgb = texSample2D(g_Texture0, taps.xy) * g.x * g.y;
    rgb += texSample2D(g_Texture0, taps.xw) * g.x * f.y;
    rgb += texSample2D(g_Texture0, taps.zy) * f.x * g.y;
    rgb += texSample2D(g_Texture0, taps.zw) * f.x * f.y;
    gl_FragColor = rgb;
#endif
}
