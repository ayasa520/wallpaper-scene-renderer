#ifndef VIVID_WIND_INCLUDED
#define VIVID_WIND_INCLUDED

float CalcLeavesUVWeight(vec2 uv, vec2 range) {
#if LEAVESUVMODE >= 1 && LEAVESUVMODE <= 4
    float along = LEAVESUVMODE <= 2 ? uv.y : uv.x;
#if LEAVESUVMODE == 4 || LEAVESUVMODE == 1
    along = 1.0 - along;
#endif
    return saturate((along - range.x) * range.y);
#else
    return 1.0;
#endif
}

// Four harmonics describe horizontal and vertical movement in pairs.
// Couple the limits of each wave to the other axis to soften the turns.
vec4 vividWindCycle(vec4 angle, float trim) {
    vec4 wave = sin(angle);
    vec4 low = trim + wave * 0.1;
    vec4 high = (1.0 - trim) - wave.zwyx * 0.1;
    vec4 phase = wave * 0.5 + 0.5;
    return 2.0 * smoothstep(low, high, phase) - 1.0;
}

vec3 CalcFoliageAnimation(vec3 world, vec3 local, vec2 uv, float bearing, float seconds,
                          float flutterRate, float swayRate, float flutterGain, float swayGain,
                          float start, float frequency, float trim, float height, float radius,
                          vec2 range) {
    vec3 wind = vec3(cos(bearing), 0.0, sin(bearing));
    float swayTime = swayRate * seconds;
    float flex = smoothstep(0.0, height, local.y);
    float inner = min(radius, radius * radius);
    float outer = max(radius, radius * radius);
    float edge = smoothstep(inner, outer, dot(local.xz, local.xz));
    float gust = sin(dot(world, wind) + swayTime);
    float flutter = flutterGain * smoothstep(-1.2, -0.3, gust);
    flutter *= mix(edge, flex, flex) * CalcLeavesUVWeight(uv, range);

    vec4 cadence = vec4(170.0/99.0, -773.0/495.0, -1.9333, 25.0/24.0);
    vec4 drift = vec4(0.53333, -0.019841, -5.0/36.0, 5.0/2016.0);
    vec4 spatial = world.xzzy * frequency;
    vec4 leaves = vividWindCycle(start + (flutterRate * seconds) * cadence + spatial * 3.333, trim);
    vec4 stem = vividWindCycle(start + swayTime * drift + world.xyyx * frequency, trim * 0.6666);
    vec4 amplitudes = vec2(flutter, flex * swayGain).xxyy;
    vec3 delta = wind * dot(amplitudes, vec4(leaves.xy, stem.xy));
    delta.y += dot(amplitudes, vec4(leaves.zw, stem.zw));
    return delta;
}
#endif
