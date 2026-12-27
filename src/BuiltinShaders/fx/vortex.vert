// [COMBO] {"combo":"CURSORDISTANCEFALLOFF","default":0}
#include "fx/grid.h"
#include "fx/quad.h"
#include "effects/fluidsimulation_cursor.h"
uniform vec4 g_PointerState;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif
#if INTERACTIVE
varying vec4 v_Path;
varying vec3 v_Brush;
#if VIVID_LEGACY_EFFECTS
vec2 vividLegacyCursor(vec2 mouse) {
    vec2 position = vec2(mouse.x, 1.0 - mouse.y) * 2.0 - 1.0;
    vec4 layer = mul(vec4(position, 0.0, 1.0), g_EffectTextureProjectionMatrixInverse);
    vec2 uv = (layer.xy * 0.5) / layer.w + 0.5;
    uv.y = 1.0 - uv.y;
#if PERSPECTIVE == 1
    vec3 projected = mul(vec3(uv, 1.0), inverse(vividQuad()));
    uv = projected.xy / projected.z;
#endif
    return uv;
}
#endif
#endif

void main() {
    gl_Position = vividNeighbors();
#if PERSPECTIVE == 1
#if VIVID_LEGACY_EFFECTS
    v_Mapped = mul(vec3(a_TexCoord, 1.0), inverse(inverse(vividQuad())));
#else
    v_Mapped = mul(vec3(a_TexCoord, 1.0), vividQuad());
#endif
#endif
#if INTERACTIVE
#if VIVID_LEGACY_EFFECTS
    vec2 a = vividLegacyCursor(g_PointerPositionLast);
    vec2 b = vividLegacyCursor(g_PointerPosition);
#else
    vec2 a;
    vec2 b;
    GetFluidCursorStroke(a, b);
#endif
    float speed = length(g_PointerPosition - g_PointerPositionLast);
    float force = 0.5 + speed * 10.0 * u_CursorInfluence + g_PointerState.z;
#if CURSORDISTANCEFALLOFF && !VIVID_LEGACY_EFFECTS
    force *= min(speed / 0.01, 1.0);
#endif
    v_Path = vec4(a, b);
    v_Brush = vec3(FluidCursorRadiusScale(g_Texture0Resolution.xy), force);
#endif
}
