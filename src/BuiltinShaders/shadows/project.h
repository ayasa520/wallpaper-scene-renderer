uniform mat4 g_ViewportViewProjectionMatrices[6];
#if HLSL
in uint gl_InstanceID;
varying uint gl_ViewportIndex;
#else
uniform vec4 g_ViewportShadowRect[6];
varying vec4 v_Bounds;
#endif

mat4 vividShadowProjection() {
    return g_ViewportViewProjectionMatrices[gl_InstanceID];
}

void vividPlaceShadow(vec4 world) {
    gl_Position = mul(world, vividShadowProjection());
#if HLSL
    gl_ViewportIndex = gl_InstanceID;
#else
    v_Bounds = g_ViewportShadowRect[gl_InstanceID];
#endif
}
