#ifndef VIVID_MESH_LINKS_INCLUDED
#define VIVID_MESH_LINKS_INCLUDED
varying vec2 v_Uv;
varying vec4 v_EyeHeight;
#if VIVID_BILLBOARD && PBRMASKS
varying vec2 v_MaskUv;
#endif
#if LIGHTING || REFLECTION || VIVID_CHROMA
varying vec3 v_Normal;
varying vec3 v_World;
#if NORMALMAP
varying vec3 v_Tangent;
varying vec3 v_Bitangent;
#endif
#endif
#if VERTEXCOLOR || LIGHTING || FOLIAGEDEBUG
varying vec4 v_Ambient;
#endif
#if REFLECTION || SCENESSAO || VIVID_CHROMA
varying vec3 v_Projected;
#endif
#if SOFTBLENDING
varying vec4 v_Depth;
#endif
#if VIVID_FUR
varying float v_Shell;
#endif
#endif
