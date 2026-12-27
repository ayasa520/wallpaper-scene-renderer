// The exit depth is sampled from a color attachment in the next pass.
void main() {
    gl_FragColor = vec4(gl_FragCoord.zzz, 1.0);
}
