"""Audit dense routing against GPU coverage. Timing evidence is separate from kernel presence."""
from pathlib import Path
import csv
import re
import sys

from stats import save

root = Path(__file__).resolve().parents[3]/"crates/spud"
folder = Path(sys.argv[1])
names = (root/"src/resident/weights/quant/kernels.rs").read_text(encoding="utf8")
symbols = dict(re.findall(r'(\w+) => symbol!\(\$prefix, "(\w+)"\)', names))
mapping = (root/"kernels/shared/quant/formats.hpp").read_text(encoding="utf8")
inputs = list(csv.DictReader((folder/"coverage-K.csv").open()))
if len(inputs) != 29 or set(symbols) != {r["encoding"] for r in inputs}:
    raise ValueError("format registry and actual operator tests differ")

objects=Path(sys.argv[2])
image=b"".join(path.read_bytes() for path in objects.glob("*.hsaco"))
registry=set(re.findall(r'b"(\w+)"',(objects/"kernels.rs").read_text()))
def require_kernel(key):
    if key not in registry or (b"\0"+key.encode()+b"\0") not in image:
        raise ValueError("missing HIP symbol: "+key)
    return key


tiles=names.split("fn tile_kernel(",1)[1].split("Ok(if wide",1)[0]
dispatch={q:re.findall(r'c"(\w+)"',expr)
          for q,expr in re.findall(r"^        (\w+) => \[(.+)\],",tiles,re.MULTILINE)}
extra=names.split("fn cache_extension(",1)[1].split("return None;",1)[0]
enabled=set(re.findall(r"\b[A-Z][A-Z0-9_]+\b",extra))|{"Q4_K","Q5_K"}
if not enabled<=set(symbols):
    raise ValueError("unknown cache format")

rows = []
for item in inputs:
    q = item["encoding"]
    tag = symbols[q]
    if "X("+tag+", " not in mapping:
        raise ValueError(q)
    flt = q in {"F32","F16","BF16"}
    tile_symbols=dispatch.get(q) or ["prompt_"+tag]
    mmq=all(name.startswith("mmq_") for name in tile_symbols)
    prompt = ("整磚特化" if q in {"Q4_K","Q5_K","Q6_K","Q8_0","IQ4_XS"}
              else "共用")
    row = dict(encoding=q, operator_test="dense/Qwen4/Nano", t1="op_float" if flt else "mmvq_"+tag,
               pair="不適用" if flt else "pair_"+tag, mmq="共用" if mmq else "不適用",
               fp16=prompt, single_row_trial="未加特化", dual_wmma="未加特化",
               measurements="N/A")
    if q in {"IQ3_XXS","IQ3_S","IQ2_S"}:
        row.update(single_row_trial="原碼特化", fp16="串流特化", measurements="Muse 分段")
    if q=="IQ3_XXS":
        row.update(dual_wmma="R1 分磚特化")
    if q in {"IQ2_S","Q4_K","IQ3_XXS"}:
        row["single_row_trial"]="部分特化及共用投影"
        row["measurements"]="Muse 合併投影整組"
    if q=="Q5_K":
        row["measurements"]="Muse LM head 分段"
    if q=="Q8_K":
        row.update(mmq="專用八列")
    for name, col in [("wave","single_row_trial"), ("wave-all","single_row_trial"), ("dual","dual_wmma")]:
        source=folder/name/"times.csv"
        if not source.exists():
            continue
        experiments={r["encoding"] for r in csv.DictReader(source.open())}
        if q in experiments:
            row[col] += " / L0"
            row["measurements"] = ("" if row["measurements"]=="N/A" else row["measurements"]+" ")+name
    row["default_build"] = "試驗限定" if q in {"Q1_0","Q2_0","TQ1_0","TQ2_0"} else "支援"
    row["routed_cache"]="不適用" if flt else "Gate/Up 及 Down" if q in enabled else "原路徑"
    row["qwen_prompt_symbols"]=" / ".join(map(require_kernel,tile_symbols))
    row["expert_symbols"]=" / ".join(require_kernel(prefix+tag) for prefix in
        ("expert_up_","expert_down_","expert_tile_up_","expert_tile_down_"))
    require_kernel(row["t1"])
    if not flt:
        require_kernel(row["pair"])
    if q in enabled:
        for prefix in ("window_gu_cache_","window_down_cache_"):
            require_kernel(prefix+tag)
    row["wave_trial"] = {
        "IQ1_M":"N4096 T1",
        "Q4_0":"N4096/12288 T1",
        "Q4_1":"N4096/12288 T8",
        "TQ1_0":"四碼解包 N4096/12288 T1/4/8 及 Gate/Up T1",
        "TQ2_0":"四碼解包 N4096/12288 單投影及 Gate/Up T1",
        "IQ4_XS":"N4096 T1/8",
        "Q6_K":"N4096 T8、N12288 T1/8",
        "Q8_K":"N4096/12288 T4/8、N12288 Gate/Up T1",
    }.get(q,"保留原路徑")
    row["dual_trial"] = ("原有特化" if q=="IQ3_XXS" else
        "T≥384、受尾段限制" if q in {"IQ2_S","IQ3_S"} else
        "T≥128、受尾段限制" if q in {"IQ4_XS","Q4_K","Q5_K","Q6_K","Q8_0"} else
        "不適用" if flt else "未特化")
    if q in {"IQ1_M","Q4_0","Q4_1","TQ1_0","TQ2_0"}:
        row["measurements"]+=" / wave-trit"
    if row["wave_trial"]!="保留原路徑":
        if q=="Q4_1":
            row["single_row_trial"]="單列保留原路徑 / T8 特化"
        elif q=="Q8_K":
            row["single_row_trial"]="Gate/Up DOT4 特化 / L0"
        elif q in {"TQ1_0","TQ2_0"}:
            row["single_row_trial"]="四碼解包特化 / L0"
        else:
            row["single_row_trial"]="按形狀特化 / L0"
        expected={"IQ1_M":["mv4"],"Q4_0":["mv4"],"Q4_1":["vr2"],"IQ4_XS":["mv4","vr2"],
                  "TQ1_0":["gl2","mv4","vr2"],"TQ2_0":["gl2","mv4"],"Q6_K":["mv4","vr2"],"Q8_K":["gl2","vr2"]}
        for prefix in expected[q]:
            require_kernel(prefix+"_"+tag)
    rows.append(row)
save(folder/"formats.csv", rows)
