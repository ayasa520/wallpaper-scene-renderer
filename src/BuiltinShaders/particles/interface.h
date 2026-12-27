#if VIVID_EMIT
#define VIVID_FIELD out
out vec4 gl_Position;
#else
#define VIVID_FIELD varying
#endif
VIVID_FIELD vec4 v_Color;
#if SPRITESHEET && !VIVID_STRIP
VIVID_FIELD vec4 v_Frames;
VIVID_FIELD vec2 v_MixFade;
#else
VIVID_FIELD vec3 v_TexFade;
#endif
#if REFRACT || SOFTBLENDING
VIVID_FIELD vec4 v_Screen;
#endif
#if REFRACT && NORMALMAP
VIVID_FIELD vec4 v_Bend;
#endif
#if LIGHTING || FOG_HEIGHT || FOG_DIST
VIVID_FIELD vec4 v_Eye;
#endif
#if LIGHTING
VIVID_FIELD vec3 v_World;
VIVID_FIELD vec3 v_Width;
#endif
#undef VIVID_FIELD
