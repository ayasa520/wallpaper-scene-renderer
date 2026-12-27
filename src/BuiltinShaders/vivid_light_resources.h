#if LIGHTING && LIGHTS_COOKIE
uniform sampler2D g_Texture7; // {"default":"_alias_lightCookie","hidden":true}
#define COOKIE_SAMPLER g_Texture7
#endif
#if LIGHTING && LIGHTS_SHADOW_MAPPING
uniform sampler2DComparison g_Texture6; // {"default":"_rt_shadowAtlas","hidden":true}
uniform vec4 g_Texture6Texel;
#define SHADOW_ATLAS_SAMPLER g_Texture6
#define SHADOW_ATLAS_TEXEL g_Texture6Texel
#endif
