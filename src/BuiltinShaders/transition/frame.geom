#include "transition/common.h"
in vec4 gl_Position;
in vec2 v_Uv;
out vec4 gl_Position;
out vec2 v_Uv;

#if FADEEFFECT == 16
[maxvertexcount(112)]
#else
[maxvertexcount(4)]
#endif
void main() {
#if FADEEFFECT == 16
    const int tileCount = 28;
    const vec2 extent = vec2(0.333334, 0.125);
#else
    const int tileCount = 1;
    const vec2 extent = CAST2(1.0);
#endif
    for (int tile = 0; tile < tileCount; ++tile) {
        vec2 center = CAST2(0.0);
        vec2 origin = center;
        float angle = 0.0;
#if FADEEFFECT == 16
        // A pair of staggered rows consists of three full bricks followed
        // by four offset bricks, two of which straddle the screen edges.
        int column = tile % 7;
        float x = column < 3 ? float(column * 2 + 1) : float((column - 3) * 2);
        float y = float((tile / 7) * 4 + (column < 3 ? 1 : 3));
        center = vec2(x, y) * extent - 1.0;
        vec2 delay = center * 0.5 + 0.5;
        float fall = vividSquare(smoothstep(0.0, 0.3, 1.45 * g_Progress - delay.y - delay.x * 0.2));
        origin = center + fall * vec2(center.x * 0.333, -(delay.y + 0.2) * 2.6);
        angle = -3.0 * fall * center.x;
#endif
        [unroll]
        for (int i = 0; i < 4; ++i) {
            vec2 p = extent * vec2(i < 2 ? -1.0 : 1.0, (i & 1) ? 1.0 : -1.0);
            vec2 local = p;
#if FADEEFFECT == 16
            local = vividTurn(p * vividAspect(), angle) / vividAspect();
#endif
            PS_INPUT corner;
            corner.v_Uv = vec2(0.5, -0.5) * (center + p) + 0.5;
            corner.gl_Position = vec4(origin + local, 0.0, 1.0);
            OUT.Append(corner);
        }
        OUT.RestartStrip();
    }
}
