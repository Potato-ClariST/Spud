"""Independent completeness checks for the linked model x format x operation grid."""
from collections import Counter
from pathlib import Path
import re
from runpy import run_path

HERE = Path(__file__).resolve().parent
FORMATS = run_path(str(HERE.parent / "shared/shapes/contracts.py"))["FORMATS"]
PLAIN = {"F32", "F16", "BF16"}
NATIVE = PLAIN | {"IQ1_M", "Q8_K", "Q1_0", "Q2_0", "TQ1_0", "TQ2_0"}
BASE = "embedding row_dot multi_row_dot prompt short_prompt half half_tail"
EXPERT = {
    "Muse": "",
    "Qwen4": "routed_gate_up routed_down window_gate_up window_down expert_half down_half gate_up_half",
    "Nano": "slot_up slot_down group_up group_down slot_half_up slot_half_down",
}
LINK = "model format operation symbol abi module lds_bytes".split()
CASES = [(1, False), (4, False), (128, False), (128, True)]
MODES = [(1, False), (2, False), (5, False), (259, True), (259, False)]
HALF_OPERANDS = {
    "F32": ("p16_any_0", "project_wide_f32"),
    "F16": ("p16_any_1", "project_wide_f16"),
    "BF16": ("p16_any_2", "project_wmma_bf16"),
}


def precision_cases():
    """Operand, row and packing boundaries exercised by the direct GPU sweep."""
    floats = [f"[(BF16, {n})]" for n in (24, 72, 128, 256, 512)]
    floats += ["[(F32, 4)]", "[(F32, 512)]", "[(Q8_0, 4096), (BF16, 256), (BF16, 256)]"]
    for shape in floats:
        for t in (1, 4, 31, 32, 127, 128, 129):
            yield "3072", str(t), "true", shape
        yield "3072", "128", "false", shape
    for fmt in ("IQ3_S", "IQ3_XXS"):
        for t in (1, 127, 128, 129, 511, 512, 513):
            yield "1536", str(t), "true", f"[({fmt}, 3072)]"
    for t in (128, 129):
        yield "3072", str(t), "true", "[(IQ3_S, 9216)]"
    for k, n in ((3072, 768), (768, 3072)):
        for t in (7, 8, 63, 64, 65, 127, 128, 129):
            yield str(k), str(t), str(t < 128).lower(), f"[(Q8_0, {n})]"


def shared_projections(rows):
    """Require the same kernel only for matching operand representations."""
    complete(((fmt, n, h) for fmt, n, h, *_ in rows),
             ((fmt, *case) for fmt in FORMATS for case in CASES), "shared projections")
    for fmt, n, half, direct, layer, rel in rows:
        pair = HALF_OPERANDS.get(fmt) if half and n == 128 else None
        if pair is not None:
            if (direct, layer) != pair:
                raise ValueError(f"changed activation precision for {fmt} at T={n}")
        elif not direct or direct != layer or ((half or n < 8) and float(rel) != 0):
            raise ValueError(f"shared projection mismatch {fmt} T={n} half={half}")


def transcript(path):
    # In a merged stdout/stderr stream, libtest can leave its name and
    # progress marker on the same line as the first diagnostic.
    text = path.read_text(encoding="utf-8")
    return re.sub(r"^test \S+ \.\.\. ", "", text, flags=re.M)


def expected():
    for model, extra in EXPERT.items():
        for fmt in FORMATS:
            ops = BASE.split() + extra.split()
            ops.append("float_input" if fmt in PLAIN else "gate_up")
            if fmt not in NATIVE:
                ops.append("mmq")
            for op in ops:
                yield model, fmt, op


def complete(rows, wanted, label):
    actual, reference = Counter(rows), Counter(wanted)
    if actual != reference:
        raise ValueError(f"{label} missing {list((reference-actual).items())[:4]}, "
                         f"extra {list((actual-reference).items())[:4]}")


def linked(rows):
    complete((tuple(row[:3]) for row in rows), expected(), "model/format/operation")
    symbols = {}
    for model, fmt, op, symbol, abi, module, lds in rows:
        if not symbol or not re.fullmatch("[pquif]+", abi) or module not in ("Core", "Quants", "Mmq"):
            raise ValueError((model, fmt, op, symbol, abi, module))
        if not 0 <= int(lds) <= 65536:
            raise ValueError(f"{symbol} LDS {lds}")
        key, value = (fmt, op), (symbol, abi, module, int(lds))
        if symbols.setdefault(key, value) != value:
            raise ValueError(f"{model} uses a private variant for {key}")
