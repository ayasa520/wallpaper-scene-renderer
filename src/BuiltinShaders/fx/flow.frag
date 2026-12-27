uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"flowmask","default":"util/noflow"}
uniform sampler2D g_Texture2;
uniform float g_FlowAmp; // {"material":"strength","default":1}
uniform float g_FlowPhaseScale; // {"material":"phasescale","default":2}
varying vec4 v_Layer;
varying vec4 v_Cycles;
varying vec2 v_Weight;

vec4 vividFlowPair(vec2 stepUV, vec2 phases, float amount) {
    vec4 a = texSample2D(g_Texture0, v_Layer.xy + stepUV * phases.x);
    vec4 b = texSample2D(g_Texture0, v_Layer.xy + stepUV * phases.y);
    return mix(a, b, amount);
}

void main() {
    vec2 field = (texSample2D(g_Texture1, v_Layer.zw).rg - 0.498) * 2.0;
    vec2 delta = field * g_FlowAmp * 0.1;
    vec4 early = vividFlowPair(delta, v_Cycles.xy, v_Weight.x);
    vec4 late = vividFlowPair(delta, v_Cycles.zw, v_Weight.y);
    float phase = texSample2D(g_Texture2, v_Layer.xy * g_FlowPhaseScale).r;
    vec4 moved = mix(early, late, smoothstep(0.2, 0.8, phase));
    gl_FragColor = mix(texSample2D(g_Texture0, v_Layer.xy), moved, length(field));
}
