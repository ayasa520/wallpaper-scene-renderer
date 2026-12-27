// [COMBO] {"combo":"POINTEMITTER","default":1}
// [COMBO] {"combo":"LINEEMITTER","default":0}
// [COMBO] {"combo":"INTERACTIVE","default":1}
uniform float g_Frametime;
uniform float g_Time;
uniform vec4 g_Texture0Resolution;
varying vec2 v_Uv;
#if PERSPECTIVE == 1
varying vec3 v_Mapped;
#endif
uniform vec2 m_EmitterPos0; // {"material":"emitterPos0","default":"0.5 0.5"}
uniform float m_EmitterSize0; // {"material":"emitterSize0","default":0.05}
uniform vec2 m_EmitterPos1; // {"material":"emitterPos1","default":"0.5 0.7"}
uniform float m_EmitterSize1; // {"material":"emitterSize1","default":0.05}
uniform vec2 m_EmitterPos2; // {"material":"emitterPos2","default":"0.7 0.7"}
uniform float m_EmitterSize2; // {"material":"emitterSize2","default":0.05}
uniform vec2 m_EmitterPos3; // {"material":"emitterPos3","default":"0.7 0.5"}
uniform float m_EmitterSize3; // {"material":"emitterSize3","default":0.05}
uniform vec2 m_LineEmitterPosA0; // {"material":"lineEmitterPosA0","default":"0.1 0.1"}
uniform vec2 m_LineEmitterPosB0; // {"material":"lineEmitterPosB0","default":"0.4 0.1"}
uniform float m_LineEmitterSize0; // {"material":"lineEmitterSize0","default":0.02}
uniform vec2 m_LineEmitterPosA1; // {"material":"lineEmitterPosA1","default":"0.1 0.2"}
uniform vec2 m_LineEmitterPosB1; // {"material":"lineEmitterPosB1","default":"0.4 0.2"}
uniform float m_LineEmitterSize1; // {"material":"lineEmitterSize1","default":0.02}
uniform vec2 m_LineEmitterPosA2; // {"material":"lineEmitterPosA2","default":"0.1 0.3"}
uniform vec2 m_LineEmitterPosB2; // {"material":"lineEmitterPosB2","default":"0.4 0.3"}
uniform float m_LineEmitterSize2; // {"material":"lineEmitterSize2","default":0.02}

vec2 vividEmitterUV() {
#if PERSPECTIVE == 1
    return v_Mapped.xy / v_Mapped.z;
#else
    return v_Uv;
#endif
}

vec2 vividFromLine(vec2 uv, vec2 a, vec2 b) {
    float span = length(b - a) + 0.0001;
    vec2 tangent = (b - a) / span;
    float along = clamp(dot(tangent, uv - a), 0.0, span);
    return uv - (a + tangent * along);
}
