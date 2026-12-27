vec3 vividRead(vec2 uv) {
    return texSample2DLod(g_Texture0, uv, 0.0).rgb;
}

vec3 vividSplit(vec2 uv, vec2 offset, float mip) {
    float r = texSample2DLod(g_Texture0, uv, mip).r;
    float g = texSample2DLod(g_Texture0, uv + offset, mip).g;
    float b = texSample2DLod(g_Texture0, uv - offset, mip).b;
    return vec3(r, g, b);
}

vec4 vividCover(vec3 rgb, float opacity) {
    return vec4(rgb * opacity, opacity);
}
