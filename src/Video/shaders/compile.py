"""Translate the upstream CNN graphs and compile all upscalers for Vulkan."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).parent
PREFIX = """#version 450
#extension GL_GOOGLE_include_directive : require
layout(local_size_x=8, local_size_y=8) in;
layout(binding=0) uniform sampler2D inputs[15];
layout(push_constant) uniform Band {
    int origin, first, end, width, height, rows;
    float stops;
} band;
#define invocation ivec2(gl_GlobalInvocationID.xy)
#define bandSize ivec2(band.width, band.rows)
#define contentSize ivec2(band.width, band.height)
"""


# Layer zero names the source image on reads and the stage destination on
# writes. Other indices describe reusable scratch slots, not shader bindings.
def schedule(blocks):
    inputs = [re.findall(r"^//!BIND (\w+)", b, re.M) for b in blocks]
    live = {"MAIN": 0, "LUMA": 0}
    last = {name: i for i, names in enumerate(inputs) for name in names}
    for i, (block, names) in enumerate(zip(blocks, inputs)):
        reads = [live[name] for name in names]
        if len(reads) > 15:
            raise ValueError("Too many sampled images")
        if i == len(blocks) - 1:
            yield names, reads, 0
            return
        save = re.search(r"^//!SAVE (\w+)", block, re.M)[1]
        # A dispatch cannot overwrite one of its inputs. Release its dead
        # tensors only after assigning the output a distinct image.
        slot = next(s for s in range(1, 18) if s not in live.values())
        live[save] = slot
        for name in names:
            if last[name] == i:
                del live[name]
        yield names, reads, slot


def anime(block, names, finish):
    if "Depth-to-Space" in block:
        if len(names) not in (2, 4):
            raise ValueError("Unknown subpixel layout")
        define = "#define RGB_RESIDUAL\n" if len(names) == 4 else ""
        return define + (ROOT / "shuffle.comp").read_text()
    # MAIN addresses the whole input of this network. All other maps are
    # local to the current band. Unused rows in a shared allocation must
    # never participate in convolution, even at the bottom of a short band.
    code = "layout(binding=1, rgba16f) uniform writeonly image2D dst;\n"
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
    for i, name in enumerate(names):
        pixel = "globalPixel" if name == "MAIN" else "localPixel"
        extent = "contentSize" if name == "MAIN" else "bandSize"
        code += f"""
#define {name}_texOff(d) texelFetch(inputs[{i}], clamp({pixel} + ivec2(d), ivec2(0), {extent} - 1), 0)
#define {name}_tex(uv) texelFetch(inputs[{i}], {pixel}, 0)
"""
    code += block[block.index("#define"):]
    if finish:
        return code + """
void main() {
    if (globalPixel.x < band.width && globalPixel.y < band.end)
        imageStore(dst, globalPixel, hook());
}
"""
    return code + """
void main() {
    if (all(lessThan(localPixel, bandSize))) imageStore(dst, localPixel, hook());
}
"""


def art(block, names, finish, pack_y):
    if finish:
        return "#define ARTCNN\n" + (ROOT / "shuffle.comp").read_text()
    # FP32 arithmetic works without shaderFloat16. Each logical feature
    # pixel spans 2x2 or 2x4 RGBA16F texels. Repack C4F32's 4x2 footprint
    # so no intermediate is wider than the final doubled image.
    code = """
#define V4 vec4
#define M4 mat4
#define F float
layout(binding=1, rgba16f) uniform writeonly image2D out_image;
"""
    code += block[block.index("const ivec2 ksize"):].replace("void hook()", "void main()")
    logical = "(base + ivec2(x,y) - offset)"
    if names == ["LUMA"]:
        code = code.replace(logical, "clamp(" + logical +
                            " + ivec2(0, band.origin), ivec2(0), contentSize - 1)")
        code = code.replace("LUMA_mul * texelFetch(LUMA_raw, input_base + ivec2(0, 0), 0).x",
                            "dot(texelFetch(inputs[0], input_base, 0).rgb, vec3(0.2126, 0.7152, 0.0722))")
    else:
        code = code.replace(logical, "clamp(" + logical + ", ivec2(0), bandSize - 1)")
        for i, name in enumerate(names):
            code = code.replace(name + "_mul * ", "").replace(name + "_raw", f"inputs[{i}]")
    if pack_y == 4:
        def repack(match):
            k = int(match[2]) + 4 * int(match[3])
            return f"{match[1]} + ivec2({k % 2}, {k // 2})"
        code = code.replace("* ivec2(4, 2)", "* ivec2(2, 4)")
        code = re.sub(r"((?:input|output)_base) \+ ivec2\((\d), (\d)\)", repack, code)
    # All lanes must reach the upstream workgroup barrier before any exit.
    store = code.index("    imageStore(")
    return code[:store] + "    if (any(greaterThanEqual(invocation, bandSize))) return;\n" + code[store:]


def network(name, filename, shaders, pack_y=1):
    blocks = (ROOT / (filename + ".glsl")).read_text().split("//!DESC")[1:]
    layers = []
    slots = 0
    is_art = pack_y > 1
    direct = "{}"
    for i, (names, reads, slot) in enumerate(schedule(blocks)):
        kernel = name + str(i)
        block = blocks[i]
        source = art(block, names, not slot, pack_y) if is_art else anime(block, names, not slot)
        if is_art and not slot:
            reads.insert(0, 0)  # RGB and alpha for reconstruction
        if "Depth-to-Space" in block:
            direct = "directRGB" if len(names) == 4 else "directLuma"
            shaders[direct] = PREFIX + "#define DIRECT\n" + source
        shaders[kernel] = PREFIX + source
        slots = max(slots, slot)
        layers.append(f"    {{ {kernel}, {slot}, {{ " + ", ".join(map(str, reads)) + " } },\n")
    scale = 1 if "Restore" in filename else 2
    return (f"static constexpr Layer {name}Layers[] = {{\n" + "".join(layers) + "};\n"
            f"static constexpr Network {name} {{ {name}Layers, {slots}, {scale}, "
            f"{2 if is_art else 1}, {pack_y}, {direct} }};\n")


def nis_shader():
    # Keep the SDK's filter data and scaler implementation as upstream inputs.
    # Adapt the GLSL texture macros to our combined sampler and embed the two
    # static 64-phase banks, so no coefficient upload is needed per texture.
    config = (ROOT / "NIS_Config.h").read_text()
    tables = []
    for name, array in [("coef_scale", "coef_scaler"), ("coef_usm", "coef_usm")]:
        block = config.split(f"float {name}[", 1)[1].split("};", 1)[0]
        values = re.findall(r"-?\d+\.\d+f", block)
        if len(values) != 512:
            raise ValueError("Unexpected NVScaler filter table")
        taps = ["vec4(" + ",".join(values[i:i+4]) + ")" for i in range(0, 512, 4)]
        tables.append(f"const vec4 {array}[128] = vec4[](" + ",\n".join(taps) + ");")
    sdk = (ROOT / "NIS_Scaler.h").read_text()
    sdk = sdk.replace("texelFetch(sampler2D(x, samplerLinearClamp), pos, 0)",
                      "x[(pos)[1] * 2 + (pos)[0]]").replace("sampler2D(x, sampler)", "x")
    # The first tile samples negative offsets. Unsigned promotion would
    # wrap these into the opposite edge before the sampler can clamp them.
    for axis in "xy":
        sdk = sdk.replace(f"srcBlockStart{axis.upper()} + p{axis} +",
                          f"srcBlockStart{axis.upper()} + int(p{axis}) +")
    sdk = sdk.replace("NVTEX_STORE(out_texture, dstCoord, NVCLAMP(op));",
                      "if (dstX < int(kOutputViewportWidth) && dstY < int(kOutputViewportHeight)) "
                      "NVTEX_STORE(out_texture, dstCoord, NVCLAMP(op));")
    return ((ROOT / "nis.comp").read_text().replace("// NIS_TABLES", "\n".join(tables))
            .replace('#include "NIS_Scaler.h"', sdk))


def compile_spirv(source, binary):
    compiler = sys.argv[1]
    command = [compiler, "-Os", "-I" + str(ROOT), "-o", binary]
    if Path(compiler).stem == "glslc":
        command.extend(["-fshader-stage=compute", "-"])
    else:
        command.extend(["--stdin", "-S", "comp", "-V"])
    result = subprocess.run(command, input=source, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{binary.name}: {result.stdout}{result.stderr}")


def compile_shader(job):
    name, source, directory = job
    binary = directory / (name + ".spv")
    compile_spirv(source, binary)
    words = struct.iter_unpack("<I", binary.read_bytes())
    return "static constexpr uint32_t " + name + "[] = {\n" + ",".join(
        hex(word) for (word,) in words) + "\n};\n"


def generate(directory):
    shaders = {}
    networks = []
    for model in ("S", "M", "VL"):
        for prefix, file in (("up", "Upscale_CNN_x2_"), ("restore", "Restore_CNN_"),
                             ("soft", "Restore_CNN_Soft_"), ("denoise", "Upscale_Denoise_CNN_x2_")):
            if prefix == "denoise" and model == "S":
                continue
            networks.append(network(prefix + model, "Anime4K_" + file + model, shaders))
    for model in ("C4F16", "C4F16_DS", "C4F32"):
        networks.append(network("art" + model, "ArtCNN_" + model, shaders,
                                4 if model == "C4F32" else 2))
    for name in ("crop", "highlights", "resize", "publish", "clampHighlights", "easu", "rcas"):
        shaders[name] = PREFIX + f"#define PASS_{name}\n" + (ROOT / "spatial.comp").read_text()
    resolve = (ROOT / "resolve.comp").read_text()
    for taps in (6, 8):
        shaders[f"resolve{taps}"] = f"#version 450\n#define TAPS {taps}\n" + resolve
    shaders["nis"] = nis_shader()
    with ThreadPoolExecutor(max_workers=4) as pool:
        binaries = list(pool.map(compile_shader, ((k, v, directory) for k, v in shaders.items())))
    return "".join(binaries + networks)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        Path(sys.argv[2]).write_text(generate(Path(scratch)))
