// [COMBO] {"combo":"FOG","default":1}
#include "models/inputs.h"
#include "models/environment.h"
#include "common_scene_ssao.h"
uniform float g_Metallic; // {"default":0,"material":"metallic"}
uniform float g_Roughness; // {"default":0.7,"material":"roughness"}
#if SHADERVERSION < 70
#include "vivid_light_resources.h"
#endif
#include "common_pbr_2.h"
#include "vivid_surface_maps.h"
#if LIGHTING
#require LightingV1
#endif
