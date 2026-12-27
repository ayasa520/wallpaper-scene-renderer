// [COMBO] {"combo":"RENDERING","default":0}
// [COMBO] {"combo":"AMBIENTDENSITY","default":0}
#include "fx/emitters.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture2;
uniform sampler2D g_Texture3; // {"combo":"COLLISIONMASK","mode":"opacitymask"}
uniform sampler2D g_Texture4; // {"combo":"DYEEMITTER","mode":"rgbmask"}
#if !VIVID_LEGACY_EFFECTS
uniform sampler2D g_Texture5; // {"default":"util/noise"}
#endif
uniform float u_Dissipation; // {"material":"dissipationfactor","default":1}
uniform float u_Viscosity; // {"material":"viscosityfactor","default":1}
uniform float m_Dissipation; // {"material":"dissipation","default":1}
uniform float u_Lifetime; // {"material":"lifetime","default":0.1}
uniform float u_Saturation; // {"material":"saturation","default":1}
uniform float u_ConstantVelocityAngle; // {"material":"forcedirection","default":3.141593,"conversion":"rad2deg"}
uniform float u_ConstantVelocityStrength; // {"material":"forcestrength","default":0}

#if DYE
uniform vec3 m_EmitterColor0; // {"material":"emitterColor0","default":"1 0 0","type":"color"}
uniform vec3 m_EmitterColor1; // {"material":"emitterColor1","default":"0 1 0","type":"color"}
uniform vec3 m_EmitterColor2; // {"material":"emitterColor2","default":"0 0 1","type":"color"}
uniform vec3 m_EmitterColor3; // {"material":"emitterColor3","default":"1 1 0","type":"color"}
uniform vec3 m_LineEmitterColor0; // {"material":"lineEmitterColor0","default":"0 1 1","type":"color"}
uniform vec3 m_LineEmitterColor1; // {"material":"lineEmitterColor1","default":"1 1 0","type":"color"}
uniform vec3 m_LineEmitterColor2; // {"material":"lineEmitterColor2","default":"1 0 1","type":"color"}
#if INTERACTIVE && !VIVID_LEGACY_EFFECTS
varying vec2 v_FromCursor;
varying vec4 v_Stroke;
#endif

vec4 vividInject(vec4 ink, vec2 uv, float amount, vec3 tint) {
#if RENDERING == 2
    return mix(ink, texSample2D(g_Texture2, uv), amount);
#elif RENDERING == 1
    vec4 dose = vec4(tint * amount, amount);
    vec4 limit = max(CAST4(1.0), dose);
    dose.rgb *= mix(g_Frametime, 1.0, u_Saturation);
    return min(ink + dose, limit);
#else
    return min(ink + amount, CAST4(1.0));
#endif
}

vec4 vividDye(vec4 ink, vec2 uv, vec2 delta, float radius, vec3 tint, float aspect) {
    float distanceUV = length(delta * vec2(1.0, aspect));
    return vividInject(ink, uv, smoothstep(radius, 0.0, distanceUV), tint);
}

#if AMBIENTDENSITY && !VIVID_LEGACY_EFFECTS
uniform vec4 g_Texture5Resolution;
uniform vec4 g_Texture1Resolution;
uniform float u_AmbientDensity; // {"material":"ambientdensitystrength","default":0.55}
uniform float u_AmbientDensityNoiseScale; // {"material":"ambientdensitynoisescale","default":2}
uniform float u_AmbientDensityAnimationSpeed; // {"material":"ambientdensityanimationspeed","default":10}

float vividDensity(vec3 p) {
    vec3 f = frac(p);
    vec3 smoothUV = f * f * (3.0 - 2.0 * f);
    vec2 texel = 1.0 / g_Texture5Resolution.xy;
    vec2 jump = vec2(37.0, 17.0) * texel;
    float z = frac(floor(p.z) * texel.x) * g_Texture5Resolution.x;
    vec2 first = frac(floor(p.xy) * texel) + z * jump + (smoothUV.xy + 0.5) * texel;
    return mix(texSample2D(g_Texture5, first).r, texSample2D(g_Texture5, first + jump).r, smoothUV.z);
}

vec4 vividReplenish(vec4 ink, vec4 original, float dt) {
    vec2 size = g_Texture0Resolution.xy;
    vec2 uv = v_Uv * size / min(size.x, size.y);
    vec3 p = vec3(uv * (4.0 * u_AmbientDensityNoiseScale), g_Time * (0.01 * u_AmbientDensityAnimationSpeed));
    vec3 q = vec3(dot(p, vec3(0.80, 0.0, -0.60)), dot(p, vec3(-0.36, 0.80, -0.48)),
                  dot(p, vec3(0.48, 0.60, 0.64)));
    float fine = vividDensity(q.yzx * 2.13 + vec3(23.7, 91.2, 55.8));
    float mask = smoothstep(0.18, 0.80, mix(vividDensity(q), fine, 0.25));
    float desired = u_AmbientDensity * mix(0.08, 1.0, mask);
    ink = mix(ink, original, saturate(desired / max(original.a, 0.0001)));
    float change = max(0.0, desired - ink.a) * (1.0 - exp(-dt * 0.8));
    if (change > 0.0) ink = vividInject(ink, v_Uv, change, CAST3(1.0));
    return ink;
}
#endif

vec4 vividSources(vec4 ink, vec2 uv, float aspect) {
#if POINTEMITTER >= 1
    ink = vividDye(ink, uv, m_EmitterPos0 - uv,
                   m_EmitterSize0, m_EmitterColor0, aspect);
#endif
#if POINTEMITTER >= 2
    ink = vividDye(ink, uv, m_EmitterPos1 - uv,
                   m_EmitterSize1, m_EmitterColor1, aspect);
#endif
#if POINTEMITTER >= 3
    ink = vividDye(ink, uv, m_EmitterPos2 - uv,
                   m_EmitterSize2, m_EmitterColor2, aspect);
#endif
#if POINTEMITTER >= 4
    ink = vividDye(ink, uv, m_EmitterPos3 - uv,
                   m_EmitterSize3, m_EmitterColor3, aspect);
#endif
#if LINEEMITTER >= 1
    ink = vividDye(ink, uv, vividFromLine(uv, m_LineEmitterPosA0, m_LineEmitterPosB0),
                   m_LineEmitterSize0, m_LineEmitterColor0, aspect);
#endif
#if LINEEMITTER >= 2
    ink = vividDye(ink, uv, vividFromLine(uv, m_LineEmitterPosA1, m_LineEmitterPosB1),
                   m_LineEmitterSize1, m_LineEmitterColor1, aspect);
#endif
#if LINEEMITTER >= 3
    ink = vividDye(ink, uv, vividFromLine(uv, m_LineEmitterPosA2, m_LineEmitterPosB2),
                   m_LineEmitterSize2, m_LineEmitterColor2, aspect);
#endif
#if DYEEMITTER
    vec4 source = texSample2D(g_Texture4, v_Uv);
    source.rgb *= source.a;
    float opacity = saturate(dot(source.rgb, CAST3(g_Frametime)) * source.a);
    ink = min(CAST4(1.0), ink + vec4(source.rgb * u_Saturation, opacity));
#endif
#if INTERACTIVE && !VIVID_LEGACY_EFFECTS
    if (v_Stroke.w > 0.0) {
        float t = clamp(dot(v_FromCursor, v_Stroke.xy), 0.0, v_Stroke.z);
        vec2 local = v_FromCursor - v_Stroke.xy * t;
        float coverage = 1.0 - smoothstep(0.25, 1.0, dot(local, local));
        ink *= 1.0 - v_Stroke.w * coverage;
    }
#endif
#if AMBIENTDENSITY && !HDR && !VIVID_LEGACY_EFFECTS
    vec2 cell = floor(v_Uv * g_Texture1Resolution.xy);
    float hash = frac(dot(cell, vec2(0.06711056, 0.00583715)));
    float grain = frac(52.9829189 * hash + frac(g_Time * 37.17));
    ink += (grain - 0.5) / 255.0;
#endif
    return ink;
}
#endif

void main() {
    float dt = min(0.05, g_Frametime);
    vec2 stepUV = 1.0 / g_Texture0Resolution.xy;
    vec2 origin = v_Uv - dt * texSample2D(g_Texture0, v_Uv).xy * stepUV;
    vec4 previous = texSample2D(g_Texture1, origin);
    float cutoff = step(length(previous.rgb), u_Lifetime) * 0.5;
#if DYE
    float rate = u_Dissipation;
    vec2 inBounds = step(CAST2(0.0), origin) * step(origin, CAST2(1.0));
    previous *= inBounds.x * inBounds.y;
#else
    float rate = u_Viscosity;
#endif
    float attenuation = 1.0 + rate * m_Dissipation * dt;
    vec4 next = previous / (attenuation + cutoff);
    float aspect = g_Texture0Resolution.y / g_Texture0Resolution.x;
#if DYE
#if AMBIENTDENSITY && !VIVID_LEGACY_EFFECTS
    next = vividReplenish(next, previous, dt);
#endif
    next = vividSources(next, vividEmitterUV(), aspect);
#else
    float angle = u_ConstantVelocityAngle;
    vec2 push = vec2(sin(angle), -cos(angle)) * u_ConstantVelocityStrength;
    push.y *= aspect;
    next.xy += push * g_Frametime;
#if COLLISIONMASK
    vec4 barrier = texSample2D(g_Texture3, vividEmitterUV());
    next.xy = mix(next.xy, CAST2(0.0), barrier.r * barrier.a);
#endif
#endif
    gl_FragColor = next;
}
