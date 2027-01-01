# Vulkan upscaling shaders

CMake runs `compile.py` and `cunny.py` with glslang. The former translates
the MIT-licensed inputs below and embeds the SPIR-V and layer tables in
`UpscaleShaders.inc`. CuNNy shaders are separate files. No download or model
conversion happens at playback. Keep the accompanying notices and license
files when packaging the renderer.

| Input | Upstream version | Vulkan adaptation |
| --- | --- | --- |
| Anime4K | [v4.0.1 GLSL release](https://github.com/bloc97/Anime4K/releases/tag/v4.0.1) | Restore, Restore Soft, Upscale and Upscale Denoise convolutions. A shared 5×5 luma maximum implements Clamp Highlights. |
| ArtCNN | [0837e53](https://github.com/Artoriuz/ArtCNN/tree/0837e5326e710f49e2ab0a8d995da0708047442e) | C4F16, C4F16 DS and C4F32 with BT.709 luma, FP32 arithmetic and packed RGBA16F feature maps. |
| FidelityFX Super Resolution | [FSR 1.0.2](https://github.com/GPUOpen-Effects/FidelityFX-FSR/tree/a21ffb8f6c13233ba336352bdff293894c706575) | FP32 EASU and optional RCAS from `ffx_a.h` and `ffx_fsr1.h`. |
| NVIDIA Image Scaling | [SDK 1.0.3](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling/tree/35e13ba316c98eeecf16f37eae70ce88019911f6) | NVScaler with the two coefficient banks embedded from `NIS_Config.h`, combined samplers and a 32×12 tile. |

The Anime4K pass order follows the Linux [Fast](https://github.com/bloc97/Anime4K/blob/7684e9586f8dcc738af08a1cdceb024cc184f426/md/Template/GLSL_Mac_Linux_Low-end/input.conf)
and [HQ](https://github.com/bloc97/Anime4K/blob/7684e9586f8dcc738af08a1cdceb024cc184f426/md/Template/GLSL_Mac_Linux_High-end/input.conf)
templates. `Upscale::Target` evaluates the AutoDownscalePre conditions.
`Upscale::Impl::anime` schedules the passes and preserves the source alpha.
The final depth-to-space kernel can also clamp the highlights when no
further resize or restoration is needed.

## CuNNy2 and CuNNy DS

The nine NVL models use the original [CuNNy checkpoints](https://github.com/funnyplanter/CuNNy/tree/906031b/pretrained).
The preset names follow the [CuNNy2 family](https://github.com/Blinue/Magpie/pull/1147).
`cunny.py` reads the tensor names and float buffers without executing pickle
constructors. It generates 3×3 convolutions with RGBA8 intermediate planes and
combines the final convolution and 2×2 pixel shuffle. The three fast models
process luma. The remaining models process RGB. All preserve the sampled alpha.

The nine [DS shaders](https://github.com/funnyplanter/CuNNy/tree/906031b/mpv/ds)
in `CuNNyDS` contain the upstream convolution weights and activations. The
generator replaces mpv's shared tile reads with band-local reads and stores
feature planes in RGBA16F. All DS models reconstruct BT.709 luma at 2×.
The last pass adds the predicted luma residual to the bilinearly sampled
RGB and preserves alpha. Scaling and cropping are handled by the renderer.

Build the `wpUpscale` target to regenerate the shaders in the Video build
directory's `CuNNy2` subdirectory. The runtime looks for the selected model's
`*.spv` files there by default. Set `WP_CUNNY_DIR` at CMake configuration
time to select a shared installation directory. A relocatable package can
override this path via the `WP_CUNNY_DIR` environment variable at startup.
The same files work in both renderers. See `CuNNy2-NOTICE.txt`,
`CuNNy2-LICENSE.txt` and `CuNNy2-GPL.txt`.
