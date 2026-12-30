"""Build the bundled Anime4K restoration and upscaling CNNs as Vulkan compute shaders."""

import pathlib
import re
import struct
import subprocess
import sys
import tempfile

PREFIX = """#version 450
layout(local_size_x=8, local_size_y=8) in;
layout(binding=0) uniform sampler2D inputs[8];
layout(push_constant) uniform Band { int origin; int first; int end; int width; int height; } band;
#define contentSize ivec2(band.width, band.height)
#define invocation ivec2(gl_GlobalInvocationID.xy)
"""

# Apply the learned residual only to color. In particular, the alpha of an
# imported layer must stay identical to the linearly resampled source.
SHUFFLE = """
layout(binding=1, rgba8) uniform writeonly image2D dst;
void main() {
    ivec2 p = invocation + ivec2(0, 2 * band.first);
    if (p.x >= imageSize(dst).x || p.y >= 2 * band.end) return;
    vec2 uv = (vec2(p) + 0.5) / vec2(imageSize(dst));
    vec4 base = textureLod(inputs[0], uv, 0);
#ifdef RESTORED
    base.a = textureLod(inputs[2], uv, 0).a;
#endif
    if (all(lessThan(p / 2, contentSize))) {
        vec4 residual = texelFetch(inputs[1], p / 2 - ivec2(0, band.origin), 0);
        base.rgb += residual[(p.y % 2) * 2 + (p.x % 2)];
    }
    imageStore(dst, p, base);
}
"""


def convolution(block, *, finish=False, fmt="rgba16f"):
    # MAIN and the stage output use full-frame coordinates. Feature maps
    # include the overlap between bands and start at band.origin in the frame.
    code = f"layout(binding=1, {fmt}) uniform writeonly image2D dst;\n"
    if finish:
        code += """
#define globalPixel (invocation + ivec2(0, band.first))
#define localPixel (globalPixel - ivec2(0, band.origin))
"""
    else:
        code += """
#define localPixel invocation
#define globalPixel (localPixel + ivec2(0, band.origin))
"""
    for i, name in enumerate(re.findall(r"^//!BIND (\w+)", block, re.M)):
        pixel = "globalPixel" if name == "MAIN" else "localPixel"
        extent = "contentSize" if name == "MAIN" else f"textureSize(inputs[{i}], 0)"
        code += f"""
#define {name}_texOff(d) texelFetch(inputs[{i}], clamp({pixel} + ivec2(d), ivec2(0), {extent} - 1), 0)
#define {name}_tex(uv) texelFetch(inputs[{i}], {pixel}, 0)
"""
    code += block[block.index("#define"):]
    if finish:
        return code + """
void main() {
    if (globalPixel.x >= imageSize(dst).x || globalPixel.y >= band.end) return;
    if (all(lessThan(globalPixel, contentSize)))
        imageStore(dst, globalPixel, hook());
    else
        imageStore(dst, globalPixel, texelFetch(inputs[0], globalPixel, 0));
}
"""
    return code + """
void main() {
    if (all(lessThan(localPixel, imageSize(dst)))) imageStore(dst, localPixel, hook());
}
"""


def compile_shader(source, name, directory):
    binary = directory / "kernel.spv"
    subprocess.run([sys.argv[1], "--stdin", "-S", "comp", "-V", "-Os", "-o", binary],
                   input=PREFIX + source, text=True, check=True)
    words = struct.iter_unpack("<I", binary.read_bytes())
    return "static constexpr uint32_t " + name + "[] = {\n" + ",".join(
        hex(word) for (word,) in words) + "\n};\n"


def generate(directory):
    code = compile_shader(SHUFFLE, "shuffle", directory)
    code += compile_shader("#define RESTORED\n" + SHUFFLE, "shuffleRestored", directory)
    for model, filename, count in [
        ("S", "Upscale_CNN_x2_S", 4),
        ("M", "Upscale_CNN_x2_M", 8),
        ("Soft", "Restore_CNN_Soft_M", 7),
        ("Restore", "Restore_CNN_M", 7),
    ]:
        path = pathlib.Path(__file__).with_name(f"Anime4K_{filename}.glsl")
        blocks = path.read_text().split("//!DESC")[1:]
        restore = filename.startswith("Restore")
        if len(blocks) != count + 1 or ("Depth-to-Space" in blocks[-1]) == restore:
            raise ValueError(f"Unexpected kernel layout in {path}")
        names = []
        for i, block in enumerate(blocks[:-1]):
            name = f"conv{model}{i}"
            code += compile_shader(convolution(block), name, directory)
            names.append(name)
        if restore:
            # Keep the full signed result when it feeds another CNN. Native
            # resolution playback can write the final UNORM target directly.
            for fmt in ("rgba16f", "rgba8"):
                code += compile_shader(convolution(blocks[-1], finish=True, fmt=fmt),
                                       f"finish{model}_{fmt}", directory)
        code += f"static constexpr Kernel model{model}[] = {{" + ", ".join(names) + "};\n"
    return code


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        pathlib.Path(sys.argv[2]).write_text(generate(pathlib.Path(scratch)))
