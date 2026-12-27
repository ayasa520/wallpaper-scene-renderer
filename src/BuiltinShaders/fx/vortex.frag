// [COMBO] {"combo":"AMBIENTMOTION","default":0}
#include "fx/emitters.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2; // {"default":"util/noise"}
uniform float u_Curl; // {"material":"curl","default":30}
uniform vec4 g_Texture2Resolution;
uniform float u_AmbientMotionStrength; // {"material":"ambientmotionstrength","default":8}
uniform float u_AmbientMotionNoiseScale; // {"material":"ambientmotionnoisescale","default":2}
uniform float u_AmbientMotionAnimationSpeed; // {"material":"ambientmotionanimationspeed","default":1}
uniform float m_EmitterAngle0; // {"material":"emitterAngle0","default":0,"conversion":"rad2deg"}
uniform float m_EmitterSpeed0; // {"material":"emitterSpeed0","default":100}
uniform float m_EmitterAngle1; // {"material":"emitterAngle1","default":0,"conversion":"rad2deg"}
uniform float m_EmitterSpeed1; // {"material":"emitterSpeed1","default":100}
uniform float m_EmitterAngle2; // {"material":"emitterAngle2","default":0,"conversion":"rad2deg"}
uniform float m_EmitterSpeed2; // {"material":"emitterSpeed2","default":100}
uniform float m_EmitterAngle3; // {"material":"emitterAngle3","default":0,"conversion":"rad2deg"}
uniform float m_EmitterSpeed3; // {"material":"emitterSpeed3","default":100}
uniform float m_LineEmitterAngle0; // {"material":"lineEmitterAngle0","default":0,"conversion":"rad2deg"}
uniform float m_LineEmitterSpeed0; // {"material":"lineEmitterSpeed0","default":100}
uniform float m_LineEmitterAngle1; // {"material":"lineEmitterAngle1","default":0,"conversion":"rad2deg"}
uniform float m_LineEmitterSpeed1; // {"material":"lineEmitterSpeed1","default":100}
uniform float m_LineEmitterAngle2; // {"material":"lineEmitterAngle2","default":0,"conversion":"rad2deg"}
uniform float m_LineEmitterSpeed2; // {"material":"lineEmitterSpeed2","default":100}
varying vec4 v_Horizontal;
varying vec4 v_Vertical;
#if INTERACTIVE
varying vec4 v_Path;
varying vec3 v_Brush;

vec2 vividStroke() {
    vec2 delta = v_Path.zw - v_Path.xy;
    float span = length(delta) + 0.0001;
    vec2 axis = delta / span;
    float t = dot(axis, v_Uv - v_Path.xy);
    float gate = span <= 0.1 || (t >= 0.0 && t <= span) ? 1.0 : 0.0;
#if VIVID_LEGACY_EFFECTS && PERSPECTIVE
    if (any(abs(v_Path - 0.5) > 0.5)) gate = 0.0;
#endif
    vec2 center = v_Path.xy + axis * (saturate(t / span) * span);
    float weight = saturate(1.0 - length((v_Uv - center) * v_Brush.xy)) * gate;
    return axis * (weight * v_Brush.z) * 300.0;
}
#endif

#if AMBIENTMOTION && !VIVID_LEGACY_EFFECTS
// Differentiate the interpolated scalar field and rotate its gradient
// through a quarter turn to produce a divergence-free acceleration.
vec2 vividEddy(vec2 pos) {
    vec2 grid = 1.0 / g_Texture2Resolution.xy;
    vec2 origin = (floor(pos) + 0.5) * grid;
    float nw = texSample2D(g_Texture2, origin).r;
    float ne = texSample2D(g_Texture2, origin + vec2(grid.x, 0.0)).r;
    float sw = texSample2D(g_Texture2, origin + vec2(0.0, grid.y)).r;
    float se = texSample2D(g_Texture2, origin + grid).r;
    vec2 local = frac(pos);
    vec2 weight = local * local * (3.0 - 2.0 * local);
    vec2 slopes = mix(vec2(ne - nw, sw - nw), vec2(se - sw, se - ne), weight.yx);
    vec2 gradient = (6.0 * local * (1.0 - local)) * slopes;
    return vec2(gradient.y, -gradient.x);
}

vec2 vividDrift() {
    vec2 resolution = g_Texture0Resolution.xy;
    vec2 p = v_Uv * resolution / min(resolution.x, resolution.y);
    p *= u_AmbientMotionNoiseScale;
    float phase = g_Time * u_AmbientMotionAnimationSpeed;
    vec2 large = p * 5.0 + vec2(17.3, 73.1) + phase * vec2(0.041, 0.027);
    vec2 rotated = vec2(p.x + p.y, p.y - p.x);
    vec2 small = rotated * 6.5 + vec2(61.7, 29.4) + phase * vec2(-0.035, 0.024);
    vec2 fine = vividEddy(small);
    return u_AmbientMotionStrength * (vividEddy(large) + 0.18 * vec2(fine.x - fine.y, fine.x + fine.y));
}
#endif

float vividCurlChange(vec4 pairUV) {
    return abs(texSample2D(g_Texture1, pairUV.zw).x) - abs(texSample2D(g_Texture1, pairUV.xy).x);
}

vec2 vividImpulse(vec2 delta, float radius, float angle, float speed, vec2 gate) {
    float amount = step(length(delta), radius) * g_Frametime * speed;
    return vec2(sin(angle), -cos(angle)) * amount * gate;
}

void main() {
    float spin = texSample2D(g_Texture1, v_Uv).x;
    vec2 perpendicular = vec2(vividCurlChange(v_Vertical), vividCurlChange(v_Horizontal)) * 0.5;
    vec2 normal = perpendicular / (length(perpendicular) + 0.0001);
    vec2 force = normal * (u_Curl * spin) * vec2(1.0, -1.0);
#if AMBIENTMOTION && !VIVID_LEGACY_EFFECTS
    force += vividDrift();
#endif
    vec2 prev = texSample2D(g_Texture0, v_Uv).xy;
    vec2 velocity = clamp(prev + force * min(0.05, g_Frametime), -1000.0, 1000.0);
    vec2 uv = vividEmitterUV();
#if LINEEMITTER
    vec2 gate = step(CAST2(0.5), texSample2D(g_Texture2, uv * 0.1 + g_Time * 0.01).rg);
#endif
#if POINTEMITTER >= 1
    velocity += vividImpulse(m_EmitterPos0 - uv, m_EmitterSize0,
                              m_EmitterAngle0, m_EmitterSpeed0, CAST2(1.0));
#endif
#if POINTEMITTER >= 2
    velocity += vividImpulse(m_EmitterPos1 - uv, m_EmitterSize1,
                              m_EmitterAngle1, m_EmitterSpeed1, CAST2(1.0));
#endif
#if POINTEMITTER >= 3
    velocity += vividImpulse(m_EmitterPos2 - uv, m_EmitterSize2,
                              m_EmitterAngle2, m_EmitterSpeed2, CAST2(1.0));
#endif
#if POINTEMITTER >= 4
    velocity += vividImpulse(m_EmitterPos3 - uv, m_EmitterSize3,
                              m_EmitterAngle3, m_EmitterSpeed3, CAST2(1.0));
#endif
#if LINEEMITTER >= 1
    velocity += vividImpulse(vividFromLine(uv, m_LineEmitterPosA0, m_LineEmitterPosB0), m_LineEmitterSize0,
                              m_LineEmitterAngle0, m_LineEmitterSpeed0, gate);
#endif
#if LINEEMITTER >= 2
    velocity += vividImpulse(vividFromLine(uv, m_LineEmitterPosA1, m_LineEmitterPosB1), m_LineEmitterSize1,
                              m_LineEmitterAngle1, m_LineEmitterSpeed1, gate);
#endif
#if LINEEMITTER >= 3
    velocity += vividImpulse(vividFromLine(uv, m_LineEmitterPosA2, m_LineEmitterPosB2), m_LineEmitterSize2,
                              m_LineEmitterAngle2, m_LineEmitterSpeed2, gate);
#endif
#if INTERACTIVE
    velocity += vividStroke();
#endif
    gl_FragColor = vec4(velocity, 0.0, 1.0);
}
