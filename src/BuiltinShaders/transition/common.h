#ifndef VIVID_TRANSITION_INCLUDED
#define VIVID_TRANSITION_INCLUDED
uniform float g_Progress;
uniform float g_AspectRatio;
uniform float g_Hash;
uniform float g_Hash2;
uniform float g_Width;
uniform float g_Height;

float vividSquare(float x) { return x * x; }
vec2 vividAspect() { return vec2(g_AspectRatio, 1.0); }

vec2 vividTurn(vec2 p, float angle) {
    return p * cos(angle) + vec2(-p.y, p.x) * sin(angle);
}

float vividDither(vec2 seed) {
    float phase = dot(seed, vec2(12.9898, 78.233));
    return frac(43758.5453 * sin(phase));
}
#endif
