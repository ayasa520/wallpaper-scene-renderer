// [COMBO] {"combo":"INVERT","default":0}
// [COMBO] {"combo":"FLATTEN","default":0}
uniform vec3 g_KeyColor; // {"material":"color","default":"1 1 1","type":"color"}
uniform float g_KeyTolerance; // {"material":"tolerance","default":0.1}
uniform float g_KeyFuzz; // {"material":"fuzziness","default":0}
uniform float g_KeyAlpha; // {"material":"alpha","default":0}
uniform sampler2D g_Texture0;
varying vec2 v_Uv;

void main() {
    vec4 pixel = texSample2D(g_Texture0, v_Uv);
    vec3 deviation = abs(pixel.rgb - g_KeyColor);
    float distanceToKey = dot(deviation, vec3(1.0, 1.0, 1.0)) - g_KeyTolerance;
    float opacity = smoothstep(0.001, g_KeyFuzz + 0.002, distanceToKey);
#if INVERT == 1
    opacity = 1.0 - opacity;
#endif
    pixel.a *= mix(g_KeyAlpha, 1.0, opacity);
#if FLATTEN == 1
    pixel.rgb *= pixel.a;
#endif
    gl_FragColor = pixel;
}
