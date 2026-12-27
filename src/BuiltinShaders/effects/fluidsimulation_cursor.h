#ifndef VIVID_FLUID_CURSOR
#define VIVID_FLUID_CURSOR
uniform vec2 g_PointerPosition;
uniform vec2 g_PointerPositionLast;
uniform mat4 g_EffectTextureProjectionMatrixInverse;
uniform float u_CursorInfluence; // {"material":"cursorinfluence","default":1}

// Keep homogeneous coordinates until both endpoints have been projected.
// A stroke crossing the eye plane cannot be represented by a finite segment.
vec3 FluidCursorUV(vec2 uv) {
    vec2 screen = (uv * 2.0 - 1.0) * vec2(1.0, -1.0);
    vec4 pos = mul(vec4(screen, 0.0, 1.0), g_EffectTextureProjectionMatrixInverse);
    return vec3((pos.ww + vec2(pos.x, -pos.y)) * 0.5, pos.w);
}

void GetFluidCursorStroke(out vec2 fromUV, out vec2 toUV) {
    vec3 first = FluidCursorUV(g_PointerPositionLast);
    vec3 last = FluidCursorUV(g_PointerPosition);
#if PERSPECTIVE == 1
    mat3 mapping = inverse(squareToQuad(g_Point0, g_Point1, g_Point2, g_Point3));
    first = mul(first, mapping);
    last = mul(last, mapping);
#endif
    fromUV = CAST2(0.0);
    toUV = CAST2(0.0);
    if (u_CursorInfluence > 0.0 && first.z * last.z > 0.0) {
        toUV = last.xy / last.z;
        fromUV = first.xy / first.z;
#if PERSPECTIVE == 1
        vec4 bounds = vec4(fromUV, toUV);
        if (any(bounds < 0.0) || any(bounds > 1.0)) fromUV = toUV;
#endif
    }
}

vec2 FluidCursorRadiusScale(vec2 size) {
    float scale = 60.0 / max(u_CursorInfluence, 0.0001);
    return vec2(scale, (size.y / size.x) * scale);
}
#endif
