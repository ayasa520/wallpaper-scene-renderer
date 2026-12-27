uniform sampler2D g_Texture0;
uniform vec2 g_HDRParams;
varying vec2 v_Uv;

void main() {
    vec4 video = texSample2D(g_Texture0, v_Uv);
    float peak = 2.0 * g_HDRParams.y;
    gl_FragColor = vec4(saturate(video.rgb / peak) * peak, video.a);
}
