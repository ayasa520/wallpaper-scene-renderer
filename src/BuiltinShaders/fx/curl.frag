uniform sampler2D g_Texture0;
varying vec4 v_Horizontal;
varying vec4 v_Vertical;

void main() {
    float rotation = texSample2D(g_Texture0, v_Horizontal.zw).y - texSample2D(g_Texture0, v_Horizontal.xy).y;
    rotation -= texSample2D(g_Texture0, v_Vertical.zw).x;
    rotation += texSample2D(g_Texture0, v_Vertical.xy).x;
    gl_FragColor = vec4(rotation * 0.5, 0.0, 0.0, 1.0);
}
