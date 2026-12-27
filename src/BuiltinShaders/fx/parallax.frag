// [COMBO] {"combo":"QUALITY","default":1}
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"depth","default":"util/black"}
uniform sampler2D g_Texture2; // {"mode":"opacitymask","combo":"MASK"}
uniform vec2 g_Scale; // {"material":"scale","default":"1 1"}
uniform float g_Sensitivity; // {"material":"sens","default":1}
uniform float g_Center; // {"material":"center","default":0.3}
uniform float g_Zoom; // {"material":"zoom","default":1}
varying vec4 v_Layer;
varying vec2 v_EyeUV;
#if MASK
varying vec2 v_Mask;
#endif

#if QUALITY
vec2 vividDepthIntersection(vec2 xy, vec2 slope) {
#if QUALITY == 2
    const int layers = 64;
#else
    const int layers = 24;
#endif
    float stepZ = 1.0 / float(layers);
    vec2 stepUV = slope * g_Scale * 0.1 / float(layers);
    float z = 1.0;
    float surface = texSample2D(g_Texture1, xy).r;
    for (int i = 0; i < layers && z > surface; ++i) {
        xy -= stepUV;
        z -= stepZ;
        surface = texSample2D(g_Texture1, xy).r;
    }
    vec2 prior = xy + stepUV;
    float below = surface - z;
    float above = texSample2D(g_Texture1, prior).r - z - stepZ;
    float fraction = below / (below - above);
    return prior * fraction + xy * (1.0 - fraction);
}
#endif

void main() {
    float weight = 1.0;
#if MASK
    weight = texSample2D(g_Texture2, v_Mask).r;
#endif
#if QUALITY == 0
    vec2 delta = vec2(v_Layer.z, 1.0 - v_Layer.w) - v_EyeUV;
    vec2 offset = delta * vec2(2.0, -2.0) * g_Scale * -0.04;
    float height = texSample2D(g_Texture1, v_Layer.zw).r * 2.0 - 1.0;
    vec2 sourceUV = v_Layer.xy + height * offset * weight;
#else
    float positive = step(0.0, g_Sensitivity);
    float amount = saturate(g_Sensitivity) + step(0.0001, -g_Sensitivity);
    vec2 eye = mix(v_EyeUV, 1.0 - v_EyeUV, positive);
#if VIVID_LEGACY_EFFECTS
    vec2 cropped = (v_Layer.xy - 0.5) / (1.0 + g_Sensitivity * 0.2) + 0.5;
    vec2 base = mix(v_Layer.xy, cropped, positive);
#else
    float zoom = mix(1.0, 1.0 + g_Sensitivity * 0.2, positive);
    zoom = max(0.1, zoom * (1.0 + (g_Zoom - 1.0) * 0.5));
    vec2 base = (v_Layer.xy - 0.5) / zoom + 0.5;
#endif
    vec2 shift = (eye * 2.0 - 1.0) * g_Center * vec2(-0.05, 0.05) * g_Scale;
    base -= shift * mix(-1.0, -g_Sensitivity, amount);
    vec2 flat = vec2(1.0 - eye.x, eye.y) - 0.5;
    vec2 radial = (vec2(1.0 - v_Layer.z, v_Layer.w) - eye) * vec2(g_Sensitivity, -g_Sensitivity);
    vec2 sourceUV = vividDepthIntersection(base, mix(flat, radial, amount) * weight);
#endif
    gl_FragColor = texSample2D(g_Texture0, sourceUV);
}
