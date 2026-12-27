varying vec4 v_Layer;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#else
varying vec4 v_Water;
#endif

vec4 vividWaterUV(vec2 uv) {
    vec2 drift = rotateVec2(vec2(0.0, 1.0), g_Direction) * g_ScrollSpeed * g_ScrollSpeed * VIVID_WAVE_TIME;
    float phase = VIVID_WAVE_TIME * g_AnimationSpeed * g_AnimationSpeed;
    vec4 source = vec4(uv + phase, uv * 1.333 - phase) + drift.xyxy;
    vec2 shape = vec2(g_Texture0Resolution.x / g_Texture0Resolution.y, g_Ratio);
    return source * g_Scale * shape.xyxy;
}
