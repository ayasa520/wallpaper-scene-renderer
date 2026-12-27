uniform sampler2D g_Texture0;
varying vec4 v_Box;
varying vec2 v_Uv;

vec4 vividBoxMean() {
    vec4 sum = texSample2D(g_Texture0, v_Box.xy);
    sum += texSample2D(g_Texture0, v_Box.zw);
    sum += texSample2D(g_Texture0, v_Box.xw);
    sum += texSample2D(g_Texture0, v_Box.zy);
    return 0.25 * sum;
}
