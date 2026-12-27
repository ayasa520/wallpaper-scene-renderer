// [COMBO] {"combo":"PHOTO_DEPTH_CLIP","hidden":true,"default":0}
uniform mat4 g_ModelViewProjectionMatrix;
uniform float u_FogRelief; // {"hidden":true,"material":"fogrelief"}
uniform sampler2D g_Texture0;
varying vec4 v_Back;
varying vec4 v_Observer;
varying vec3 v_Anchor;
varying vec4 v_Surface;
varying vec3 v_Path;
varying vec3 v_Project;
varying vec4 v_Photo;

float vividDet(vec2 p, vec2 q) {
    return p.x * q.y - p.y * q.x;
}

vec2 vividSolve(vec2 value, vec2 a, vec2 b, float determinant) {
    return vec2(vividDet(value, b), vividDet(a, value)) / determinant;
}

float vividFogMap(vec3 coord) {
    vec2 uv = coord.xy / max(1e-6, coord.z);
    return texSample2DLod(g_Texture0, uv, 0.0).r;
}

vec3 vividProjectFog(vec4 clipPos) {
#if PHOTO_DEPTH_CLIP
    vec4 origin = mul(vec4(0.0, 0.0, 0.0, 1.0), g_ModelViewProjectionMatrix);
    return clipPos.xyw / max(12.0, origin.w);
#else
    return clipPos.xyw;
#endif
}
