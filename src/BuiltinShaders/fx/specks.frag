uniform sampler2D g_Texture0; // {"material":"framebuffer"}
uniform sampler2D g_Texture1; // {"default":"util/perlin_256"}
uniform float g_Time;
uniform float g_Speed; // {"material":"speed","default":1}
uniform float g_Density; // {"material":"density","default":0.5}
varying vec2 v_Seed;

float vividTwinkle(float phase, float width) {
    float fadeIn = smoothstep(0.5 - width, 0.5, phase);
    float fadeOut = smoothstep(0.5 + width, 0.5, phase);
    float strength = smoothstep(0.5, 1.0, fadeIn * fadeOut);
    return strength * strength;
}

void main() {
    vec2 seed = texSample2D(g_Texture1, v_Seed).rg;
    float offset = seed.x * (1.0 - seed.y);
    float duty = g_Density * g_Density;
    float pulse = frac(100.0 * offset + g_Time * g_Speed * duty);
    gl_FragColor = vec4(CAST3(vividTwinkle(pulse, 0.5 * duty)), 1.0);
}
