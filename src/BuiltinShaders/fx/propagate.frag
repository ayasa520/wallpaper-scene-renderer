// [COMBO] {"combo":"REFLECTION","default":1}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform vec4 g_Texture0Resolution;
uniform float g_Frametime;
uniform float g_RippleSpeed; // {"material":"ripplespeed","default":1}
uniform float g_RippleDecay; // {"material":"rippledecay","default":1}
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif

vec4 vividWave(vec2 d) {
    return texSample2D(g_Texture0, v_Uv + d);
}

void main() {
    vec2 cell = 1.0 / g_Texture0Resolution.xy;
    vec2 d = cell * 100.0 * g_RippleSpeed * min(g_Frametime, 1.0 / 30.0);
    vec2 dx = vec2(1.61 * d.x, 0.0);
    vec2 dy = vec2(0.0, 1.61 * d.y);

    // Each direction takes the peak across a three-sample wave front.
    // Diagonal samples belong to both adjacent directions.
    vec4 nw = vividWave(-d);
    vec4 ne = vividWave(vec2(d.x, -d.y));
    vec4 sw = vividWave(vec2(-d.x, d.y));
    vec4 se = vividWave(d);
    vec4 north = max(vividWave(-dy), max(nw, ne));
    vec4 south = max(vividWave(dy), max(sw, se));
    vec4 west = max(vividWave(-dx), max(nw, sw));
    vec4 east = max(vividWave(dx), max(ne, se));
    vec4 flow = vec4(north.x + south.x + west.x, north.y + west.y + east.y,
                     north.z + south.z + east.z, south.w + west.w + east.w) * (1.0 / 3.0);
#if MASK
    vec2 uv = v_Uv;
#if PERSPECTIVE == 1
    uv = v_Mapped.xy / v_Mapped.z;
#endif
    float water = 1.0 - step(0.5, texSample2D(g_Texture1, uv).r);
#endif
#if REFLECTION
    vec4 wall = vec4(step(v_Uv, cell), step(1.0 - cell, v_Uv));
#if MASK
    wall += water * vec4(texSample2D(g_Texture1, uv - dx).r, texSample2D(g_Texture1, uv - dy).r,
                         texSample2D(g_Texture1, uv + dx).r, texSample2D(g_Texture1, uv + dy).r);
    wall = step(CAST4(0.5), wall);
#endif
    flow = mix(flow, flow.zwxy, wall);
#endif
    flow -= max(1.001 / 255.0, (1.5 / 255.0) * (g_Frametime / 0.02) * g_RippleDecay);
#if MASK
    flow *= water;
#endif
    gl_FragColor = flow;
}
