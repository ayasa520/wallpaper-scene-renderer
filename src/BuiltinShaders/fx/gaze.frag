// [COMBO] {"combo":"BACKGROUND","default":0}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform vec3 g_EyeColor; // {"material":"color","default":"1 1 1"}
varying vec4 v_Layer;
varying vec2 v_Gaze;

void main() {
    vec2 shift = v_Gaze;
#if MASK
    shift *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    vec4 moved = texSample2D(g_Texture0, v_Layer.xy + shift);
#if MASK && BACKGROUND
    float coverage = texSample2D(g_Texture1, v_Layer.zw + shift).r;
    moved.rgb = mix(g_EyeColor, moved.rgb, coverage);
#endif
    gl_FragColor = moved;
}
