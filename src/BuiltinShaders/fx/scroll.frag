varying vec4 v_Scroll;
uniform vec2 g_Scale; // {"material":"repeat","default":"1 1"}
uniform sampler2D g_Texture0;

void main() {
    vec2 tile = v_Scroll.xy + v_Scroll.zw;
    tile *= g_Scale;
    gl_FragColor = texSample2D(g_Texture0, frac(tile));
}
