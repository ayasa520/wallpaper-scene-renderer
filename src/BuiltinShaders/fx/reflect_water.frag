// [COMBO] {"combo":"SPECULAR","default":0}
#include "fx/water_surface.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"combo":"MASK","mode":"opacitymask"}
uniform sampler2D g_Texture2;
uniform float g_Strength; // {"material":"ripplestrength","default":0.1}
#include "fx/water_pixel.h"
