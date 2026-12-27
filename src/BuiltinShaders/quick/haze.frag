#include "quick/haze.h"
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1; // {"mode":"depth","default":"util/black","format":"r8"}
uniform sampler2D g_Texture2;
uniform float g_Strength; // {"default":0.07,"material":"ripplestrength"}
uniform float g_DepthStart; // {"default":0.7,"material":"depthstart"}
uniform float g_DepthEnd; // {"default":1,"material":"depthend"}
#include "fx/water_pixel.h"
