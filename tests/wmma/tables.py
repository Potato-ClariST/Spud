"""Build a reviewable summary from completed replay pairs. Keep raw prompts and paths private."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re

from report import PRIMARY, TASKS, dispatch, load, sha, write

MODELS = {"gs": "Qwen4 IQ3", "iq4": "Qwen4 IQ4", "q4": "Qwen4 Q4", "muse": "Muse", "nano": "Nano"}
HEADINGS = {
    "Auto": "Strata Auto 同 Spud Auto",
    "Strata DFlash-2 / Spud Auto": "Strata DFlash-2 同 Spud Auto",
    "DFlash-2": "Strata DFlash-2 同 Spud 指定草稿",
    "Spud N-gram / tlwu Q8": "Spud N-gram 同 Spud tlwu Q8",
    "Fixed OFF": "固定配置關閉推測解碼，Strata 同 Spud",
}
LABELS = dict(story="寫作", math="數學", code="編程", inventory="庫存", rust="Rust", holdout="獨立長文")


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cell(r):
    if not r or not int(r["n"]):
        return "N/A"
    a, b = (float(r[k + "_median"]) for k in "ab")
    pct = float(r["median_delta_pct"])
    return f"{a:.2f} / {b:.2f} ({pct:+.2f}%，{r['decision']})"


def report_lines(pairs, observations):
    index = {(r["run"], r["task"]): r for r in observations}
    groups = defaultdict(dict)
    for r in pairs:
        key = r["comparison"], r["variant"], r["task"]
        groups[key][r["metric"]] = r
    yield "# gfx1201 逐題配對"
    yield ""
    yield "每格依次列標題左方 A、右方 B 嘅中位數，括號係逐對 (B−A)/A 嘅中位數同速度判讀。吞吐量愈高愈快，TTFT 愈低愈快。輸出係有效 token 數範圍。有效對數依 prefill、decode、TTFT 排列。"
    yield ""
    yield "方向、波動、交替次序、版本或推測計數未符合[量度規則](../../rdna4-trial.md)就列未能分辨。跨引擎生成長度同草稿可以唔同。呢度唔判定內容正確或品質驗收。"
    yield ""
    yield "[完整統計同逐對差值](pairs.csv)包括 min、max、CV、wall、P50、P95、P99。可由 runs 對照[每次量度](measurements/README.md)。同一個程序嘅結果會畀多項對照引用，唔可以加埋當成新樣本。"
    for name in dict.fromkeys([*HEADINGS, *(key[0] for key in groups)]):
        if not any(key[0] == name for key in groups):
            continue
        yield ""
        yield "## " + HEADINGS.get(name, name)
        yield ""
        yield "| 模型 | 題目 | 輸入 | 輸出 A / B | 對數 | prefill tok/s | decode tok/s | TTFT s |"
        yield "|---|---|---:|---:|---:|---:|---:|---:|"
        for model, pretty in MODELS.items():
            for task in TASKS:
                data = groups.get((name, model, task))
                if not data:
                    continue
                rows = [data.get(metric, {}) for metric in PRIMARY]
                counts = "/".join(str(r.get("n", 0)) for r in rows)
                source = max(rows, key=lambda r: int(r.get("n", 0)))
                prompts, lengths = set(), [[], []]
                if int(source.get("n", 0)):
                    for pair in json.loads(source["runs"]):
                        for j, run in enumerate(pair):
                            obs = index[run, task]
                            prompts.add(int(obs["prompt"]))
                            if obs["delivered"] != "N/A":
                                lengths[j].append(int(obs["delivered"]))
                amount = ", ".join(map(str, sorted(prompts))) or "N/A"
                extent = " / ".join("N/A" if not a else str(min(a)) if min(a) == max(a)
                                    else f"{min(a)}–{max(a)}" for a in lengths)
                yield "| " + " | ".join([pretty, LABELS.get(task, task), amount, extent, counts,
                                          *map(cell, rows)]) + " |"


def safe_copy(source, destination):
    text = source.read_text(encoding="utf-8-sig")
    if re.search(r"(?i)\b[A-Z]:[\\/]|\\\\|/home/|/users/|api[_-]?key", text):
        raise ValueError(f"remove local paths and credentials before exporting {source.name}")
    destination.write_text(text, encoding="utf8", newline="\n")


def publish_parts(path, limit=950_000):
    """Split at CSV record boundaries without changing quoting, order or values."""
    text = path.read_text(encoding="utf8")
    lines = text.splitlines(keepends=True)
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    next(reader)
    start = reader.line_num
    header = "".join(lines[:start]).encode()
    parts = [bytearray(header)]
    counts = [0]
    for _ in reader:
        entry = "".join(lines[start:reader.line_num]).encode()
        start = reader.line_num
        if len(entry) + len(header) > limit:
            raise ValueError(f"Oversized CSV record in {path}")
        if len(parts[-1]) + len(entry) > limit:
            parts.append(bytearray(header))
            counts.append(0)
        parts[-1].extend(entry)
        counts[-1] += 1
    original = text.encode()
    if header + b"".join(p[len(header):] for p in parts) != original:
        raise ValueError(f"CSV split changed {path}")
    folder = path.with_suffix("")
    folder.mkdir(exist_ok=True)
    index = [f"# {path.name}", "",
             f"共 {sum(counts):,} 行數據。按下列次序合併，只保留第一份嘅欄名，用 UTF-8 同 LF 換行。", "",
             f"原表 SHA-256 `{hashlib.sha256(original).hexdigest()}`", ""]
    for i, (part, count) in enumerate(zip(parts, counts), 1):
        name = f"part-{i:02d}.csv"
        (folder/name).write_bytes(part)
        index.append(f"* [{name}]({name})　{count:,} 行")
    (folder/"README.md").write_text("\n".join(index)+"\n", encoding="utf8", newline="\n")


def gates(root):
    for folder in sorted(root.glob("*gate*")):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("check-*/gate.json")):
            data = load(path)
            if not data.get("reference") or not data.get("candidate"):
                continue
            original = data["reference"]
            candidate = data["candidate"]
            key = path.parent.name.removeprefix("check-")
            control = root/"initial"/"speed-gate"/(key+".json")
            refreshed = folder.name in ("v35-original-gate", "v35-local-gate",
                                        "v35-retry-i8-gate", "v35-retry-i8p-gate")
            if refreshed:
                control = folder/("seed-"+key+"-state.json")
            saved = folder/(key+".json")
            held = path.parent/"holdout.json"
            long = load(held) if held.exists() else {}
            observed = None
            if refreshed:
                probe = "i8p" if folder.name in ("v35-local-gate","v35-retry-i8p-gate") else "i8"
                log = (path.parent/"worker.log").read_text(encoding="utf8", errors="replace")
                observed = dispatch(dict(code_probe=probe,window_fp8="verify"), log)
                if observed["dispatch_kernels"] and not observed["dispatch_confirmed"]:
                    raise ValueError(f"unexpected kernel {folder.name}/{key}")
            if folder.name.startswith("code-gate-"):
                log = (path.parent/"worker.log").read_text(encoding="utf8", errors="replace")
                observed = dispatch(dict(code_probe=folder.name.split("-")[-1],window_fp8="verify"),log)
                if not observed["dispatch_confirmed"]:
                    raise ValueError(f"unverified gate dispatch {folder.name}/{key}")
            unchanged = sha(saved)==sha(control) if control.exists() and saved.exists() else None
            if data["decision"]=="regression" and unchanged is False:
                raise ValueError("gate changed despite regression")
            for task,values in data.get("changes_pct",{}).items():
                repeat = data["repeat_pct"].get(task,{})
                for name,value in values.items():
                    yield dict(setup=folder.name,model=key,decision=data["decision"],task=task,metric=name,
                               old=original["tasks"][task][name],current=candidate["tasks"][task][name],
                               improvement_pct=value,repeat_pct=repeat.get(name),
                               gain=task+"."+name in data["gains"],regression=task+"."+name in data["regressions"],
                               reference_unchanged=unchanged,exe_sha256=candidate["exe_sha256"],
                               profile=candidate["profile_key"],original_exe=original["exe_sha256"],
                               kernel=observed["dispatch_kernels"] if observed else None,
                               dispatch_confirmed=observed["dispatch_confirmed"] if observed else None,
                               long_input=long.get("worker",{}).get("prompt"),
                               cached=long.get("worker",{}).get("cached"),exact=long.get("score",{}).get("exact"))


def public_rows(root):
    """Use public CLI errors and API fields only. Text chunks cannot establish delivered IDs."""
    for record in sorted(root.glob("*/run-public.json")):
        folder = record.parent
        item = load(record)
        args = item["cmd"]
        public = (folder/"public.log").read_text(encoding="utf8", errors="replace")
        startup = load(folder/"start.json") if (folder/"start.json").is_file() else {}
        def option(flag):
            return args[args.index(flag)+1] if flag in args else None
        meta = dict(run=folder.name, engine="RustingStrata",
                    version="1.9.1" if folder.name.startswith("rs191-") else "1.7.0",
                    exe_sha256=item["sha256"], backend_requested=option("--backend"),
                    mtp_requested=option("--mtp"),ctx=option("--ctx"),kv=option("--kv"),
                    list_models_ready_s=startup.get("ready_s"))
        for task in ("warm","story","math","code"):
            measured, request = folder/(task+".json"), folder/(task+"-request.json")
            if not measured.is_file():
                if not request.exists() and task!="warm":
                    continue
                status="無法載入 HIP" if "no HIP runtime" in public else (
                    "記憶體不足" if "out of memory" in public.lower() else "未完成")
                yield dict(meta,task=task,status=status)
                continue
            row=load(measured)
            usage=row.get("usage") or {}
            events=row.get("reported_timings") or []
            m=events[0] if len(events)==1 else {}
            cache=(usage.get("prompt_tokens_details") or {}).get("cached_tokens",m.get("cache_n"))
            if cache is not None and cache!=m.get("cache_n",cache):
                raise ValueError(f"public cache counts disagree in {folder.name}/{task}")
            draft=m.get("draft_n")
            if draft:
                status="有提議計數"
            elif option("--mtp")=="0":
                status="指定 OFF，無提議計數"
            elif "decode without drafts" in public and "ignored" in public:
                status="不支援，忽略指定草稿而回落"
            else:
                status="未確認驗證"
            yield dict(meta,task=task,status=status,
                       request_sha256=sha(request),prompt=usage.get("prompt_tokens"),cached=cache,
                       completion=usage.get("completion_tokens"),finish=row.get("finish"),
                       streamed_chunks=row.get("streamed_chunks"),wall_s=row["wall_s"],
                       first_chunk_s=row["first_chunk_s"],last_chunk_s=row["last_chunk_s"],
                       token_identity=row["token_identity"],ttft_s=None,decode_tps=None,
                       prefill_reported=m.get("prompt_per_second"),decode_reported=m.get("predicted_per_second"),
                       predicted_n=m.get("predicted_n"),reported_prompt_n=m.get("prompt_n"),
                       proposed=draft,accepted=m.get("draft_n_accepted"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.root.resolve() == args.out.resolve():
        parser.error("use a separate output folder")
    args.out.mkdir(parents=True, exist_ok=True)
    public=list(public_rows(args.root))
    if public:
        write(args.out/"public-api.csv",public)
    write(args.out/"gates.csv",list(gates(args.root)))
    from widths import observations
    sized = list(observations(args.root))
    if sized:
        local = args.root/"v35-widths.csv"
        write(local, sized)
        safe_copy(local, args.out/local.name)
    if (args.root/"selected"/"quality-done.txt").is_file():
        from code_summary import diagnostic
        for model in ("v35-q4", "v35-iq3s"):
            data = args.root/"selected"/(model+"-numeric")
            diagnostic(data)
            for name in ("code-quality.csv", "code-layers.csv"):
                safe_copy(data/name, args.out/(model+"-"+name))
    assessments = args.root/"balanced-v1"/"balanced-observations.csv"
    if assessments.is_file():
        # No task bodies, targets or generated text. Keep delivery and cache evidence.
        sample = [x for x in read_csv(assessments) if x["group"] in ("archive", "speed")]
        local = assessments.with_name("balanced-timing.csv")
        write(local, sample)
        safe_copy(local, args.out/local.name)
    for name in ("measurements.csv", "pairs.csv", "bounds.csv", "intervals.csv"):
        safe_copy(args.root / name, args.out / name)
    for name in ("weights.csv", "trunk.csv", "split-check.csv", "verify.csv", "verify-kernels.csv", "nano-profile.csv",
                 "muse-kernels.csv", "muse-profile.csv", "tasks-comparisons.csv", "tasks-match-comparisons.csv",
                 "tasks-elastic-comparisons.csv", "tasks-code-comparisons.csv", "numeric-development.csv"):
        if (args.root / name).exists():
            safe_copy(args.root / name, args.out / name)
    for folder in ("L0-retime", "L0-window"):
        if (args.root / folder / "summary.csv").exists():
            safe_copy(args.root / folder / "summary.csv", args.out / (folder + ".csv"))
    for lab in ("panels","reuse"):
        folder=args.root/("L0-"+lab+"-focus")
        if (folder/"done.txt").is_file():
            safe_copy(folder/(lab+".csv"),args.out/(lab+"-focus.csv"))
    for sub,prefix in (("tiles2","v2-"),("routed3","lds-"),("active","active-")):
        folder=args.root/("L0-"+sub)
        names=(("tiles-isa.csv","tiles-edge.csv","tiles-fit.csv","tiles-check.csv","development-plan.json")
               if sub=="tiles2" else ("routed-isa.csv","routed.csv"))
        for name in names:
            if (folder/name).is_file():
                safe_copy(folder/name,args.out/(prefix+name))
    for folder,names in (
        ("L0-codes", ("code-summary.csv", "code-cross.csv", "codes-isa.csv")),
        ("L0-panels", ("panels.csv", "panels-isa.csv")),
        ("L0-reuse", ("reuse.csv", "reuse-isa.csv")),
        ("L0-tiles", ("tiles-isa.csv", "tiles-edge.csv", "tiles-fit.csv", "tiles-check.csv",
                      "development-plan.json")),
        ("unsloth", ("v35-inventory.csv", "v35-split-check.csv", "v35-trunk.csv")),
        ("code-dev", ("code-quality.csv", "code-layers.csv", "code-contrasts.csv")),
        ("balanced-v1", ("balanced-decisions.csv", "balanced-numeric.csv",
                         "balanced-routing.csv", "balanced-pairs.csv")),
        ("balanced-v1/supplement", ("extra-decisions.csv", "extra-observations.csv")),
    ):
        for name in names:
            if (args.root / folder / name).exists():
                safe_copy(args.root / folder / name, args.out / name)
    overlap = args.root / "L0-retime" / "overlap.jsonl"
    if overlap.exists():
        rows = [json.loads(line) for line in overlap.read_text().splitlines()]
        keys = ("shape", "fmt", "mode", "r", "k", "t", "scenario", "order", "calls", "us",
                "transfer_bytes", "measured_copy_gb_s", "staging_bytes")
        write(args.out / "overlap.csv", [{k: row[k] for k in keys} for row in rows])
    for name in ("L0-retime", "measurements", "panels", "reuse"):
        path = args.out / (name + ".csv")
        if path.exists():
            publish_parts(path)
    lines = report_lines(read_csv(args.out / "pairs.csv"), read_csv(args.out / "measurements.csv"))
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
