uniform sampler2D g_Texture0;
uniform vec4 g_Texture0Resolution;
uniform float u_Depth; // {"material":"depth","default":0.5}
varying vec2 v_Uv;

void main() {
    vec2 stepUV = 1.0 / g_Texture0Resolution.xy;
    float base = texSample2D(g_Texture0, v_Uv).a;
    vec2 adjacent = vec2(texSample2D(g_Texture0, v_Uv + vec2(stepUV.x, 0.0)).a,
                         texSample2D(g_Texture0, v_Uv + vec2(0.0, stepUV.y)).a);
    vec2 slope = clamp((adjacent - base) * (25.0 * u_Depth), -1.0, 1.0) * base;
    float z = sqrt(saturate(1.0 - slope.x * slope.x - slope.y * slope.y));
    vec3 n = vec3(-slope.x, slope.y, z);
    gl_FragColor = vec4(n * 0.5 + 0.5, 1.0);
}
