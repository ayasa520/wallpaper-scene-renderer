varying vec2 v_Uv;
varying vec3 v_Eye;
varying vec3 v_Lamps[4];
varying vec3 v_Ambient;
#if !NORMALMAP
varying vec3 v_Normal;
#endif
#if REFLECTION
varying vec3 v_Clip;
#endif
