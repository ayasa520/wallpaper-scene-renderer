#include "fx/quad.h"
attribute vec3 a_Position;
attribute vec2 a_TexCoord;
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif
#if DYE && INTERACTIVE && !VIVID_LEGACY_EFFECTS
#include "effects/fluidsimulation_cursor.h"
uniform vec4 g_Texture0Resolution;
uniform float u_CursorClearing; // {"material":"cursorclearing","default":0.95}
varying vec2 v_FromCursor;
varying vec4 v_Stroke;
#endif

void main() {
    gl_Position = vec4(a_Position, 1.0);
    v_Uv = a_TexCoord;
#if PERSPECTIVE == 1
    v_Mapped = mul(vec3(a_TexCoord, 1.0), vividQuad());
#endif
#if DYE && INTERACTIVE && !VIVID_LEGACY_EFFECTS
    vec2 a;
    vec2 b;
    GetFluidCursorStroke(a, b);
    vec2 radius = FluidCursorRadiusScale(g_Texture0Resolution.xy);
    vec2 delta = (b - a) * radius;
    float span = length(delta);
    float removal = (span > 0.0 && u_CursorInfluence > 0.0) ? u_CursorClearing : 0.0;
    v_FromCursor = (a_TexCoord - a) * radius;
    v_Stroke = vec4(delta / max(span, 0.000001), span, removal);
#endif
}
