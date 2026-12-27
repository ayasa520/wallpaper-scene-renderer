uniform sampler2D g_Texture0;
uniform float g_Intensity; // {"material":"rayintensity","default":1}
uniform vec3 g_ColorRays; // {"material":"color","default":"1 1 1","type":"color"}

// Walk from the far endpoint back to the current pixel. Repeated subtraction
// keeps the sample footprint stable for long, nearly horizontal rays.
vec4 vividRay(vec2 uv, vec2 vectorUV, float extent) {
    float magnitude = length(vectorUV);
    float reach = magnitude * extent;
    vec2 span = (vectorUV / magnitude) * reach;
    vec2 pos = uv + span;
    float last = float(VIVID_LIGHT_SAMPLES - 1);
    vec2 strideUV = span / last;
    vec4 sum = CAST4(0.0);
    for (int k = 0; k < VIVID_LIGHT_SAMPLES; ++k) {
        float tap = float(k) / last;
        vec4 emission = texSample2D(g_Texture0, pos);
        sum += emission * tap;
        pos -= strideUV;
    }
    return sum;
}

vec4 vividRadiance(vec4 integral) {
    float gain = g_Intensity * (0.1 * (30.0 / float(VIVID_LIGHT_SAMPLES)));
    return vec4(gain * (integral.rgb * g_ColorRays), saturate(integral.a * gain));
}
