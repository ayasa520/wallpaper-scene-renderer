#include "common.h"
uniform vec4 g_Texture0Resolution;
uniform float g_Time;
uniform float g_AnimationSpeed; // {"material":"animationspeed","default":0.15}
uniform float g_Scale; // {"material":"scale","default":1}
uniform float g_ScrollSpeed; // {"material":"scrollspeed","default":0}
uniform float g_Direction; // {"material":"scrolldirection","default":0,"conversion":"rad2deg"}
uniform float g_Ratio; // {"material":"ratio","default":1}
#define VIVID_WAVE_TIME g_Time
#include "fx/water_motion.h"
