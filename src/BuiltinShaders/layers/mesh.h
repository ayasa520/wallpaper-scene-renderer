#include "layers/interface.h"
#include "models/puppet.h"
#include "common_vertex.h"

uniform mat4 g_ModelViewProjectionMatrix;
#if VIVID_PATH
uniform vec2 g_PathDeformationUVScale; // {"hidden":true,"material":"pathdeformationuvscale","default":"1 1"}
#if !PRELIGHTING
attribute vec2 a_TexCoordC1;
#endif
#endif
#if PRELIGHTINGDUALVERTEX
attribute vec3 a_PositionC1;
#endif
#if VERTEXCOLOR && VIVID_LAYER_VERSION >= 3
attribute vec4 a_Color;
#endif
#if PBRMASKS
uniform vec4 g_Texture2Resolution;
#endif
#if VIVID_HAZE || VIVID_LIT
uniform vec3 g_EyePosition;
#if VIVID_LIT && PRELIGHTING
uniform mat4 g_AltModelMatrix;
uniform mat3 g_AltNormalModelMatrix;
uniform mat4 g_AltViewProjectionMatrix;
#define VIVID_MODEL g_AltModelMatrix
#define VIVID_NORMAL g_AltNormalModelMatrix
#define VIVID_CAMERA g_AltViewProjectionMatrix
#else
uniform mat4 g_ModelMatrix;
uniform mat3 g_NormalModelMatrix;
uniform mat4 g_ViewProjectionMatrix;
#define VIVID_MODEL g_ModelMatrix
#define VIVID_NORMAL g_NormalModelMatrix
#define VIVID_CAMERA g_ViewProjectionMatrix
#endif
#endif

#if VIVID_LIT
#if VIVID_LAYER_VERSION >= 3 && (VIVID_PATH || SKINNING)
attribute vec3 a_Normal;
#if NORMALMAP
attribute vec4 a_Tangent4;
#endif
#endif
#if VIVID_LAYER_VERSION == 2 && LIGHTING
uniform vec3 g_LightsPosition[4];
#endif

void vividLayerFrame(vec3 world) {
    vec3 n = vec3(0.0, 0.0, 1.0);
    vec4 t = vec4(1.0, 0.0, 0.0, 1.0);
#if VIVID_LAYER_VERSION >= 3 && (VIVID_PATH || SKINNING)
    n = a_Normal;
#if NORMALMAP
    t = a_Tangent4;
#endif
#endif
#if SKINNING && !VIVID_PATH
    mat3 pose = CAST3X3(vividPose());
#if NORMALMAP || VIVID_LAYER_VERSION == 2
    n = mul(n, pose);
#endif
    t.xyz = mul(t.xyz, pose);
#endif
#if NORMALMAP
#if VIVID_PATH
    // A stretched strip can have a non-uniform model scale. Transport the
    // tangent with the strip and recover the handedness after projection.
    mat3 linearPart = CAST3X3(VIVID_MODEL);
    v_Normal = normalize(mul(n, VIVID_NORMAL));
    v_U = normalize(mul(t.xyz, linearPart));
    vec3 reference = mul(t.w * cross(n, t.xyz), linearPart);
    vec3 axis = normalize(cross(v_Normal, v_U));
    v_V = dot(axis, reference) < 0.0 ? -axis : axis;
#else
    mat3 basis = BuildTangentSpace(VIVID_NORMAL, n, t);
#if VIVID_LAYER_VERSION == 2
    v_U = basis[0] * vec3(1.0, -1.0, 1.0);
    v_V = basis[1] * vec3(1.0, -1.0, 1.0);
#else
    basis = transpose(basis);
    v_U = normalize(basis[0]);
    v_V = normalize(basis[1]);
#endif
    v_Normal = normalize(basis[2]);
#endif
#else
    v_Normal = mul(n, VIVID_NORMAL);
#if VIVID_LAYER_VERSION == 2
    v_Normal = normalize(v_Normal);
#endif
#endif
#if VIVID_LAYER_VERSION == 2 && LIGHTING
    vec3 deltas[4];
    [unroll] for (int i = 0; i < 4; ++i) {
        vec3 delta = g_LightsPosition[i] - world;
#if NORMALMAP
        delta = mul(basis, delta);
#endif
        deltas[i] = delta;
    }
    v_LampA = vec4(deltas[0], deltas[3].x);
    v_LampB = vec4(deltas[1], deltas[3].y);
    v_LampC = vec4(deltas[2], deltas[3].z);
#elif VIVID_LAYER_VERSION >= 3
    v_World = world;
#endif
}
#endif

void main() {
    vec3 initial = vividPuppetOrigin();
    float opacity;
    vec3 local = vividPuppetPose(initial, opacity);
#if MORPHING || SKINNING_ALPHA
    v_Opacity = opacity;
#endif
#if VERTEXCOLOR && VIVID_LAYER_VERSION >= 3
    v_Paint = a_Color;
#endif
    vec2 uv = a_TexCoord;
#if VIVID_PATH
    uv *= g_PathDeformationUVScale;
#if !PRELIGHTING
    v_Arc = a_TexCoordC1.x;
#endif
#endif
    v_Uv = vec4(vividPuppetUv(uv), a_TexCoord);
#if PBRMASKS
    v_Uv.zw = (a_TexCoord * g_Texture2Resolution.zw) / g_Texture2Resolution.xy;
#endif
#if VIVID_LIT || VIVID_HAZE
    vec4 world = mul(vec4(local, 1.0), VIVID_MODEL);
#if VIVID_HAZE || VIVID_LAYER_VERSION >= 3
    v_Sight = vec4(g_EyePosition - world.xyz, world.y);
#endif
#if VIVID_LIT
    vividLayerFrame(world.xyz);
#endif
#if VIVID_RECEIVER
    float bias = 0.0;
#if SKINNING
    vec4 height = vec4(0.0, 0.0, g_PuppetShadowHeightScale, 0.0);
    bias = 0.025 * length(mul(height, VIVID_MODEL).xyz);
#endif
    vec3 receiver = vividPuppetShadow(local);
    v_Receiver = vec4(mul(vec4(receiver, 1.0), VIVID_MODEL).xyz, bias);
#endif
#endif
#if LIGHTING
    gl_Position = mul(world, VIVID_CAMERA);
#elif REFLECTION && PRELIGHTING
    gl_Position = mul(vec4(local, 1.0), mul(VIVID_MODEL, VIVID_CAMERA));
#else
    gl_Position = mul(vec4(local, 1.0), g_ModelViewProjectionMatrix);
#endif
#if VIVID_SCREEN
    v_Projected = gl_Position.xyw;
#endif
#if PRELIGHTING
    // Lighting uses the deformed mesh in world space. Its intermediate
    // target instead uses the original sheet or the second position stream.
#if VIVID_PATH
    initial = vec3(a_TexCoord, 0.0);
#elif PRELIGHTINGSHEETUV
    initial.xy = a_TexCoord;
#elif PRELIGHTINGDUALVERTEX
    initial = a_PositionC1;
#endif
    gl_Position = mul(vec4(initial, 1.0), g_ModelViewProjectionMatrix);
#endif
#if VIVID_LAYER_VERSION == 2 && BLENDMODE
    v_Composite = gl_Position.xyw;
#endif
}
