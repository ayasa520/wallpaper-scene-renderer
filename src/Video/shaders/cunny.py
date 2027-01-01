"""Compile the nine CuNNy2 NVL models to replaceable Vulkan compute shaders."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickletools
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


def convolution(weights, bias, channels, count, first, last):
    # One invocation predicts one feature pixel or the four subpixels of an
    # output quad. Store groups of four channels in consecutive RGBA8 planes.
    code = [PREFIX, "layout(binding=1, rgba8) uniform writeonly image2D dst;", "void main() {"]
    if last:
        code.extend(["ivec2 p = invocation + ivec2(0, band.first);",
                     "if (p.x >= band.width || p.y >= band.end) return;",
                     "ivec2 q = p - ivec2(0, band.origin);"])
    else:
        code.append("if (any(greaterThanEqual(invocation, bandSize))) return;")
        code.append("ivec2 q = invocation + ivec2(0, band.origin);" if first else "ivec2 q = invocation;")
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
                code.append("v.x = dot(v.rgb, vec3(0.299, 0.587, 0.114));")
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


def generate(models, header):
    folder = header.parent / "CuNNy2"
    folder.mkdir(parents=True, exist_ok=True)
    tables, nets = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for model in models:
            data = tensors(ROOT / "CuNNy2" / (model + "-NVL.pickle"))
            channels = len(data["cout.bias"]) // 4
            layers = [k[:-7] for k in data if k.endswith(".weight")]
            if channels not in (1, 3) or layers[0] != "cin" or layers[-1] != "cout":
                raise ValueError(f"Unexpected {model} network")
            table = f"cunny_{model}"
            tables.append(f"static constexpr Layer {table}[] = {{")
            previous, planes = 0, 0
            for i, layer in enumerate(layers):
                first, last = i == 0, i == len(layers) - 1
                weights = data[layer + ".weight"]
                count, remainder = divmod(len(weights), channels * 9)
                bias = data.get(layer + ".bias")
                if remainder or not count or count % 4 or (bias and len(bias) != count):
                    raise ValueError(f"Invalid shape for {model} {layer}")
                source = convolution(weights, bias, channels, count, first, last)
                filename = f"{model}-NVL-{i}.spv"
                jobs.append(pool.submit(compile_spirv, source, folder / filename))
                slot = 0 if last else 1 + i % 2
                if not last:
                    planes = max(planes, count // 4)
                tables.append(f'    {{ {{}}, {slot}, {{ {previous}, 0 }}, "{filename}" }},')
                previous, channels = slot, count
            tables.append("};")
            nets.append(f"    {{ {table}, 2, 2, 1, {planes}, {{}}, true }},")
        for job in jobs:
            job.result()
    tables.extend(["static constexpr Network cunny[] = {", *nets, "};", ""])
    header.write_text("\n".join(tables))


if __name__ == "__main__":
    generate(sys.argv[3:], Path(sys.argv[2]))
