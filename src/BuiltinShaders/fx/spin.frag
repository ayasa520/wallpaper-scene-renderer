// [COMBO] {"combo":"REPEAT","default":1}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform vec2 g_SpinCenter; // {"material":"center","default":"0.5 0.5"}
uniform float g_Size; // {"material":"size","default":0.1}
uniform float g_Feather; // {"material":"feather","default":0.002}
varying vec4 v_Orbit;
varying vec4 v_Layer;

void main() {
    float radius = length(v_Orbit.zw - g_SpinCenter);
    float coverage = smoothstep(g_Size + g_Feather + 0.00001, g_Size - g_Feather, radius);
#if MASK
    coverage *= texSample2D(g_Texture1, v_Layer.zw).r;
#endif
    vec2 uv = v_Orbit.xy;
#if REPEAT
    uv = frac(uv);
#endif
    gl_FragColor = mix(texSample2D(g_Texture0, v_Layer.xy), texSample2D(g_Texture0, uv), coverage);
}
