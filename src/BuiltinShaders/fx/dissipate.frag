uniform sampler2D g_Texture0;
varying vec3 v_Decay;

void main() {
    gl_FragColor = texSample2D(g_Texture0, v_Decay.xy) * v_Decay.z;
}
