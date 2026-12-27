attribute vec3 a_Position;
attribute vec4 a_TexCoordVec4;
attribute uvec4 a_BlendIndices;
uniform mat4 g_ModelViewProjectionMatrix;
#ifndef BLENDROWCOUNT
#define BLENDROWCOUNT 1
#endif
uniform vec4 g_BlendMap[BLENDROWCOUNT];
uniform vec4 g_Texture1Resolution;
varying vec4 v_Uvs;
varying float v_Mix;

void main() {
    uint channel = a_BlendIndices.x;
    v_Mix = g_BlendMap[channel >> 2][channel & 3u];
    v_Uvs = a_TexCoordVec4;
    v_Uvs.zw *= g_Texture1Resolution.zw / g_Texture1Resolution.xy;
    gl_Position = mul(vec4(a_Position, 1.0), g_ModelViewProjectionMatrix);
}
