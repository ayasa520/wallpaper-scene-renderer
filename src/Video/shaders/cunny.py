"""Compile CuNNy2 checkpoints and CuNNy DS shaders to Vulkan compute passes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickletools
import re
import struct
import sys

from compile import PREFIX, ROOT, compile_spirv


def tensors(path):
    # Only the names and raw little-endian float32 buffers in these checkpoints
    # are needed. Never unpickle a model or execute its object constructors.
    arrays = {}
    name = None
    for op, arg, _ in pickletools.genops(path.read_bytes()):
        if op.name == "SHORT_BINUNICODE" and arg.endswith((".weight", ".bias")):
            name = arg
        elif op.name == "BYTEARRAY8":
            if not name or name in arrays:
                raise ValueError(f"Unexpected tensor in {path}")
            arrays[name] = struct.unpack(f"<{len(arg)//4}f", arg)
            name = None
    return arrays


def vec4(values):
    return "vec4(" + ",".join(f"{v:.3e}" for v in values) + ")"


def begin_layer(first, last, ds=False):
    # NVL quantizes features to UNORM. DS uses floating-point activations,
    # including values above one in the faster and fast networks.
    fmt = "rgba16f" if ds and not last else "rgba8"
    luma = "0.2126, 0.7152, 0.0722" if ds else "0.299, 0.587, 0.114"
    code = [PREFIX, f"layout(binding=1, {fmt}) uniform writeonly image2D dst;",
            f"#define LUMA_COEFFS vec3({luma})", "void main() {"]
    if last:
        code.extend(["ivec2 p = invocation + ivec2(0, band.first);",
                     "if (p.x >= band.width || p.y >= band.end) return;",
                     "ivec2 q = p - ivec2(0, band.origin);"])
    else:
        code.append("if (any(greaterThanEqual(invocation, bandSize))) return;")
        code.append("ivec2 q = invocation + ivec2(0, band.origin);" if first else "ivec2 q = invocation;")
    return code


def convolution(weights, bias, channels, count, first, last):
    # One invocation predicts one feature pixel or the four subpixels of an
    # output quad. Store groups of four channels in consecutive RGBA8 planes.
    code = begin_layer(first, last)
    for out in range(0, count, 4):
        initial = vec4(bias[out:out+4]) if bias else "vec4(0.0)"
        code.append(f"vec4 r{out//4} = {initial};")
    for start in range(0, channels, 4):
        for tap in range(9):
            offset = f"ivec2({tap%3-1}, {tap//3-1})"
            size = "contentSize" if first else "bandSize"
            code.append(f"{{ ivec2 t = clamp(q + {offset}, ivec2(0), {size} - 1);")
            if not first:
                code.append(f"t.y += {start//4} * band.rows;")
            code.append("vec4 v = texelFetch(inputs[0], t, 0);")
            if channels == 1:
                code.append("v.x = dot(v.rgb, LUMA_COEFFS);")
            for ch in range(start, min(start + 4, channels)):
                for out in range(0, count, 4):
                    coeff = vec4(weights[((out+i)*channels+ch)*9+tap] for i in range(4))
                    r = f"r{out//4}"
                    code.append(f"{r} = fma(vec4(v[{ch%4}]), {coeff}, {r});")
            code.append("}")
    if last:
        if count == 12:
            code.append("#define RGB_RESIDUAL")
        code.append((ROOT / "cunny-output.glsl").read_text())
    else:
        # UNORM storage applies the quantized rectifier between convolutions.
        for i in range(count // 4):
            code.append(f"imageStore(dst, invocation + ivec2(0, {i} * band.rows), r{i});")
    code.append("}")
    return "\n".join(code)


def nvl_layers(model):
    data = tensors(ROOT / "CuNNy2" / (model + ".pickle"))
    channels = len(data["cout.bias"]) // 4
    layers = [k[:-7] for k in data if k.endswith(".weight")]
    if channels not in (1, 3) or layers[0] != "cin" or layers[-1] != "cout":
        raise ValueError(f"Unexpected {model} network")
    for i, layer in enumerate(layers):
        weights = data[layer + ".weight"]
        count, remainder = divmod(len(weights), channels * 9)
        bias = data.get(layer + ".bias")
        if remainder or not count or count % 4 or (bias and len(bias) != count):
            raise ValueError(f"Invalid shape for {model} {layer}")
        source = convolution(weights, bias, channels, count, i == 0, i == len(layers) - 1)
        yield source, count // 4
        channels = count


def ds_layers(model):
    # Keep the mpv convolution expressions, including biases and activation
    # functions. Replace its shared tile with clamped reads from our band.
    # Plane i holds ri regardless of the upstream texture's gather layout.
    blocks = (ROOT / "CuNNyDS" / f"CuNNy-{model}.glsl").read_text().split("//!DESC")[1:]
    planes = 1
    for i, block in enumerate(blocks):
        first, last = i == 0, i == len(blocks) - 1
        code = begin_layer(first, last, ds=True)
        code.extend(["#define V4 vec4", "#define M4 mat4", "#define F float"])
        body = block.split("barrier();", 1)[1]

        def fetch(match):
            plane, y, x = map(int, match.groups())
            if plane >= planes:
                raise ValueError(f"Invalid input plane for {model} layer {i}")
            size = "contentSize" if first else "bandSize"
            pos = f"clamp(q + ivec2({x-1}, {y-1}), ivec2(0), {size} - 1)"
            if first:
                return f"dot(texelFetch(inputs[0], {pos}, 0).rgb, LUMA_COEFFS)"
            return f"texelFetch(inputs[0], {pos} + ivec2(0, {plane} * band.rows), 0)"

        body, reads = re.subn(r"G\[(\d+)\]\[xy\.y\+([012])\]\[xy\.x\+([012])\]", fetch, body)
        if reads != 9 * planes:
            raise ValueError(f"Unexpected convolution for {model} layer {i}")
        if last:
            # The four luma residuals are ordered TL, TR, BL, BR. Sample the
            # original RGB and alpha once per output pixel, just as for NVL.
            body = body[:body.index("vec2 opt =")] + (ROOT / "cunny-output.glsl").read_text() + "}"
        else:
            body, planes = re.subn(
                r"imageStore\(out_image, opos \+ ivec2\(\d+, \d+\), vec4\(r(\d+)\)\);",
                r"imageStore(dst, invocation + ivec2(0, \1 * band.rows), r\1);", body)
            if not planes:
                raise ValueError(f"No output planes for {model} layer {i}")
        yield "\n".join([*code, body]), planes


def generate(models, header):
    folder = header.parent / "CuNNy2"
    folder.mkdir(parents=True, exist_ok=True)
    tables, nets = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for model in models:
            ds = model.endswith("-DS")
            layers = list(ds_layers(model) if ds else nvl_layers(model))
            table = "cunny_" + model.replace("-", "_")
            tables.append(f"static constexpr Layer {table}[] = {{")
            previous, planes = 0, 0
            for i, (source, count) in enumerate(layers):
                last = i == len(layers) - 1
                filename = f"{model}-{i}.spv"
                jobs.append(pool.submit(compile_spirv, source, folder / filename))
                slot = 0 if last else 1 + i % 2
                if not last:
                    planes = max(planes, count)
                tables.append(f'    {{ {{}}, {slot}, {{ {previous}, 0 }}, "{filename}" }},')
                previous = slot
            tables.append("};")
            fmt = "feature_format" if ds else "result_format"
            nets.append(f"    {{ {table}, 2, 2, 1, {planes}, {{}}, true, {fmt} }},")
        for job in jobs:
            job.result()
    tables.extend(["static constexpr Network cunny[] = {", *nets, "};", ""])
    header.write_text("\n".join(tables))


if __name__ == "__main__":
    generate(sys.argv[3:], Path(sys.argv[2]))
