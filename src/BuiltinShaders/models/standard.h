// [COMBO] {"combo":"MATERIALFOG","default":0}
// [COMBO] {"combo":"SOFTBLENDING","default":0}
// [COMBO] {"combo":"TINTMASKALPHA","default":0}
#if SOFTBLENDING
uniform sampler2D g_Texture8; // {"default":"_rt_FullDepthBuffer","hidden":true}
#define SOFTBLEND_DEPTH_SAMPLER g_Texture8
#include "common_softblending.h"
#endif
