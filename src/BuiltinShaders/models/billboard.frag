// [COMBO] {"combo":"RECEIVESHADOWS","default":0}
#define VIVID_BILLBOARD 1
uniform vec4 g_RenderVar0;
#define LIGHTING_NORMAL_FACTOR saturate(g_RenderVar0.x)
#if SPRITE
uniform vec4 g_Color4;
#endif
#include "models/standard.h"
#include "models/pbr.h"
#include "models/shade.h"
