varying vec4 v_Bounds;
varying vec2 v_Grid;

void main() {
    vec2 delta = max(v_Bounds.xy - v_Grid, v_Grid - v_Bounds.zw);
    float outside = max(delta.x, delta.y);
    float stripe = abs(sin((v_Grid.y - v_Grid.x) * 0.035));
    vec4 stripes = vec4(1.0, 1.0, 0.0, 0.2) * smoothstep(0.7, 0.8, stripe);
    vec4 border = vec4(1.0, 1.0, 0.0, 0.5);
    gl_FragColor = step(0.0, outside) * (outside <= 10.0 ? border : stripes);
}
