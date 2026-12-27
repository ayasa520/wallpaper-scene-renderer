"""Build the bundled Anime4K v3.2 CNN kernels as Vulkan compute shaders."""

import pathlib
import re
import struct
import subprocess
import sys
import tempfile

PREFIX = """#version 450
layout(local_size_x=8, local_size_y=8) in;
layout(binding=0) uniform sampler2D inputs[7];
#define pixel ivec2(gl_GlobalInvocationID.xy)
"""

# Apply the learned residual only to color. In particular, the alpha of an
# imported layer must stay identical to the linearly resampled source.
SHUFFLE = """
layout(binding=1, rgba8) uniform writeonly image2D dst;
void main() {
    ivec2 p = pixel;
    if (any(greaterThanEqual(p, imageSize(dst)))) return;
    vec4 base = textureLod(inputs[0], (vec2(p) + 0.5) / vec2(imageSize(dst)), 0);
    vec4 residual = texelFetch(inputs[1], p / 2, 0);
    base.rgb += residual[(p.y % 2) * 2 + (p.x % 2)];
    imageStore(dst, p, base);
}
"""


def convolution(block):
    code = "layout(binding=1, rgba16f) uniform writeonly image2D dst;\n"
    for i, name in enumerate(re.findall(r"^//!BIND (\w+)", block, re.M)):
        code += f"""
#define {name}_texOff(d) texelFetch(inputs[{i}], clamp(pixel + ivec2(d), ivec2(0), textureSize(inputs[{i}], 0) - 1), 0)
#define {name}_tex(uv) texelFetch(inputs[{i}], pixel, 0)
"""
    return code + block[block.index("#define"):] + """
void main() {
    if (all(lessThan(pixel, imageSize(dst)))) imageStore(dst, pixel, hook());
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
    for model, count in [("S", 4), ("M", 8)]:
        path = pathlib.Path(__file__).with_name(f"Anime4K_Upscale_CNN_x2_{model}.glsl")
        blocks = path.read_text().split("//!DESC")[1:]
        if len(blocks) != count + 1 or "Depth-to-Space" not in blocks[-1]:
            raise ValueError(f"Unexpected kernel layout in {path}")
        names = []
        for i, block in enumerate(blocks[:-1]):
            name = f"conv{model}{i}"
            code += compile_shader(convolution(block), name, directory)
            names.append(name)
        code += f"static constexpr Kernel model{model}[] = {{" + ", ".join(
            names + ["shuffle"]) + "};\n"
    return code


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        pathlib.Path(sys.argv[2]).write_text(generate(pathlib.Path(scratch)))
