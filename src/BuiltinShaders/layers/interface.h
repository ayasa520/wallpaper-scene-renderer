#ifndef VIVID_LAYER_INTERFACE
#define VIVID_LAYER_INTERFACE
#define VIVID_PATH (VIVID_LAYER_VERSION >= 4 && PATHDEFORMATION)
#define VIVID_HAZE (VIVID_LAYER_VERSION >= 4 && FOG_COMPUTED && (FOG_DIST || FOG_HEIGHT))
#define VIVID_RECEIVER (VIVID_LAYER_VERSION >= 4 && LIGHTING && LIGHTS_SHADOW_MAPPING_QUALITY && PUPPET_VIRTUAL_DEPTH)
#define VIVID_MIRROR (REFLECTION && NORMALMAP)
#define VIVID_SCREEN (VIVID_MIRROR || BLENDMODE || CLIPPINGUVS || CLIPPINGTARGET || CLIPPINGCOMPOSE)
#define VIVID_LIT (LIGHTING || REFLECTION)

varying vec4 v_Uv;
#if VIVID_PATH && !PRELIGHTING
varying float v_Arc;
#endif
#if VERTEXCOLOR && VIVID_LAYER_VERSION >= 3
varying vec4 v_Paint;
#endif
#if MORPHING || SKINNING_ALPHA
varying float v_Opacity;
#endif
#if VIVID_SCREEN
varying vec3 v_Projected;
#endif
#if VIVID_LAYER_VERSION == 2 && BLENDMODE
varying vec3 v_Composite;
#endif
#if VIVID_HAZE || (VIVID_LAYER_VERSION >= 3 && VIVID_LIT)
varying vec4 v_Sight;
#endif
#if VIVID_LIT
varying vec3 v_Normal;
#if NORMALMAP
varying vec3 v_U;
varying vec3 v_V;
#endif
#if VIVID_LAYER_VERSION >= 3
varying vec3 v_World;
#elif LIGHTING
varying vec4 v_LampA;
varying vec4 v_LampB;
varying vec4 v_LampC;
#endif
#endif
#if VIVID_RECEIVER
varying vec4 v_Receiver;
#endif
#endif
