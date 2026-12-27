uniform float g_SpecularPower; // {"material":"ripplespecularpower","default":1}
uniform float g_SpecularStrength; // {"material":"ripplespecularstrength","default":1}
uniform vec3 g_SpecularColor; // {"material":"ripplespecularcolor","default":"1 1 1","type":"color"}

void main() {
    float coverage = 1.0;
#if VIVID_HAZE
    float z = 1.0 - texSample2D(g_Texture1, v_Layer.zw).r;
    float span = g_DepthEnd - g_DepthStart;
    coverage = span == 0.0 ? step(g_DepthStart, z) :
               smoothstep(0.0, 1.0, (z - g_DepthStart) / span);
#elif MASK
    coverage = texSample2D(g_Texture1, v_Layer.zw).r;
#endif
#if PERSPECTIVE == 1
    vec4 uv = vividWaterUV(v_Mapped.xy / v_Mapped.z);
    coverage *= step(0.0, v_Mapped.z);
#else
    vec4 uv = v_Water;
#endif
    vec3 first = texSample2D(g_Texture2, uv.xy).rgb * 2.0 - 1.0;
    vec2 second = texSample2D(g_Texture2, uv.zw).xy * 2.0 - 1.0;
    vec3 normal = normalize(vec3(first.xy + second, first.z));
    vec2 offset = normal.xy * g_Strength * g_Strength * coverage;
    vec4 pixel = texSample2D(g_Texture0, v_Layer.xy + offset);
#if SPECULAR == 1
    vec2 light = normalize(vec2(0.5, 0.0) - v_Layer.xy);
    float shine = max(0.0, dot(normal.xy, light)) * max(0.0, -light.y);
    float gain = pow(shine, g_SpecularPower) * g_SpecularStrength;
#if VIVID_HAZE
    gain *= coverage;
#endif
    pixel.rgb += gain * g_SpecularColor * pixel.a;
#endif
    gl_FragColor = pixel;
}
