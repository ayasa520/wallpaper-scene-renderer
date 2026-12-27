#include "common_vertex.h"
uniform mat4 g_ViewProjectionMatrix;
uniform mat4 g_ModelMatrix;
uniform vec3 g_EyePosition;
uniform vec3 g_LightsPosition[4];
uniform vec3 g_LightAmbientColor;
uniform vec3 g_LightSkylightColor;
attribute vec3 a_Position;
attribute vec3 a_Normal;
#if LIGHTMAP
attribute vec4 a_TexCoordVec4;
#else
attribute vec2 a_TexCoord;
#endif
#if NORMALMAP
attribute vec4 a_Tangent4;
#else
varying vec3 v_Surface;
#endif
varying vec4 v_Uvs;
varying vec3 v_Sky;
varying vec3 v_Camera;
varying vec3 v_Key;
varying vec3 v_Fill;
varying vec3 v_Accent;
varying vec3 v_Back;
#if REFLECTION
varying vec3 v_Clip;
#endif

void main() {
    vec4 world = mul(vec4(a_Position, 1.0), g_ModelMatrix);
    gl_Position = mul(world, g_ViewProjectionMatrix);
#if LIGHTMAP
    v_Uvs = a_TexCoordVec4;
#else
    v_Uvs = a_TexCoord.xyxy;
#endif
#if REFLECTION
    v_Clip = gl_Position.xyw;
#endif
    mat3 basis = CAST3X3(g_ModelMatrix);
    vec3 up = normalize(mul(a_Normal, basis));
    v_Sky = mix(g_LightSkylightColor, g_LightAmbientColor, 0.5 * up.y + 0.5);

    // Interpolate a complete light vector per light in the space of the
    // fragment normal. The second UV set samples the key light's visibility.
#if NORMALMAP
    mat3 frame = BuildTangentSpace(basis, a_Normal, a_Tangent4);
#define VIVID_DIRECTION(origin) mul(frame, (origin) - world.xyz)
#else
    v_Surface = up;
#define VIVID_DIRECTION(origin) ((origin) - world.xyz)
#endif
    v_Camera = VIVID_DIRECTION(g_EyePosition);
    v_Key = VIVID_DIRECTION(g_LightsPosition[0]);
    v_Fill = VIVID_DIRECTION(g_LightsPosition[1]);
    v_Accent = VIVID_DIRECTION(g_LightsPosition[2]);
    v_Back = VIVID_DIRECTION(g_LightsPosition[3]);
}
