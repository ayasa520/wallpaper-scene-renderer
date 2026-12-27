varying vec4 v_Paint;
uniform vec4 g_BrushPosition;
uniform vec4 g_BrushSettings;
uniform vec4 g_BrushColor;

float vividFootprint(vec2 delta, float radius) {
    vec2 p = CAST2(1.0);
    if (g_BrushSettings.w > 0.0) p = g_BrushPosition.zw;
    float edge = max(0.5 * max(p.x, p.y), radius * (1.0 - g_BrushSettings.y));
    vec2 q = vec2(p.x, -p.y);
    vec4 distances = vec4(length(delta - p), length(delta + q),
                          length(delta + p), length(delta - q));
    return dot(smoothstep(distances - edge, distances + edge, CAST4(radius)), CAST4(0.25));
}

#if BLUR
uniform sampler2D g_Texture0;
uniform vec4 g_Texture0Resolution;

vec3 vividSoften(vec2 uv) {
    vec2 strideUV = 10.0 * g_BrushColor.r / g_Texture0Resolution.xy;
    float bias = 0.123317 / 0.318663;
    vec2 lo = uv - strideUV * bias;
    vec2 hi = uv + strideUV * (0.195346 / 0.318663);
    vec3 sum = texSample2D(g_Texture0, lo).rgb * 0.375791327;
    sum += texSample2D(g_Texture0, vec2(hi.x, lo.y)).rgb * 0.237226884;
    sum += texSample2D(g_Texture0, vec2(lo.x, hi.y)).rgb * 0.237226884;
    return sum + texSample2D(g_Texture0, hi).rgb * 0.149754905;
}
#endif

void main() {
    vec2 center = g_BrushPosition.xy;
    vec2 delta = (v_Paint.xy - center) * g_BrushPosition.zw;
    float diameter = g_BrushSettings.x;
    float flow = g_BrushSettings.z * vividFootprint(delta, diameter * 0.5);
    vec3 rgb = g_BrushColor.rgb;
#ifdef PINCH
    vec2 radial = delta * (2.0 * rgb.g - 1.0) / diameter;
    vec2 direction = radial / max(length(radial), 1.0);
    rgb = vec3(mix(CAST2(0.5), 0.5 * direction + 0.5, rgb.r), 0.0);
#endif
#if SPIN
    vec2 tangent = vec2(-delta.y, delta.x) / diameter;
    rgb = vec3(mix(CAST2(0.5), 0.5 * tangent + 0.5, rgb.r), 0.0);
#endif
#if BLUR
    rgb = vividSoften(v_Paint.zw);
#endif
    gl_FragColor = vec4(rgb, flow);
}
