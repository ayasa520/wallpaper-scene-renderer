#include "common.h"
uniform vec4 g_Texture0Resolution;
uniform float g_Time;
uniform float g_SpeedMultiplier; // {"default":1,"material":"speedmultiplier"}
uniform float g_Ratio; // {"default":2,"material":"ratio"}
uniform float g_Direction; // {"default":0,"material":"scrolldirection","conversion":"rad2deg"}
#define VIVID_WAVE_TIME (g_Time * g_SpeedMultiplier)
#include "fx/water_motion.h"
