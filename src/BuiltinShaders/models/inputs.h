// [COMBO] {"combo":"LIGHTING","default":1}
// [COMBO] {"combo":"REFLECTION","default":0}
// [COMBO] {"combo":"RIMLIGHTING","default":0}
// [COMBO] {"combo":"SHADINGGRADIENT","default":0}
#include "base/model_fragment_v1.h"
#include "models/links.h"
uniform sampler2D g_Texture0; // {"default":"util/white","material":"albedo"}
uniform sampler2D g_Texture1; // {"format":"normalmap","formatcombo":true,"combo":"NORMALMAP"}
uniform float g_Brightness; // {"material":"brightness","default":1}
uniform vec3 g_TintColor; // {"material":"color","type":"color","default":"1 1 1"}
uniform float g_TintAlpha; // {"material":"alpha","default":1}
uniform float g_RimAmount; // {"material":"rimamount","default":2}
uniform float g_RimExponent; // {"material":"rimexponent","default":4}
#define RIM_LIGHTING_AMOUNT g_RimAmount
#define RIM_LIGHTING_EXPONENT g_RimExponent
#if SHADINGGRADIENT
uniform sampler2D g_Texture4; // {"default":"gradient/gradient_toon_smooth","formatcombo":true,"require":{"SHADINGGRADIENT":1}}
#define GRADIENT_SAMPLER g_Texture4
#endif
#if REFLECTION
uniform sampler2D g_Texture3; // {"default":"_rt_MipMappedFrameBuffer","hidden":true}
uniform float g_Texture3MipMapInfo;
uniform float g_Reflectivity; // {"default":1,"material":"reflectivity"}
#endif
#if VIVID_BILLBOARD || VIVID_CHROMA
uniform vec3 g_SpecularTint; // {"default":"1 1 1","material":"speculartint","type":"color"}
#endif
