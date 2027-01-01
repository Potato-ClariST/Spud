"""Paired indexed MTP-2 vocabulary probes. Each arm starts with a private profile."""
import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gate import configure, environment, q4, save, sha
from bench_long_tasks import body_for, digest, tokens
from bench_spud_long import measure
from muse.serve import open_worker, require

MODES = ("adaptive", "compose16", "compose32", "compose48","compose64","compose92", "rank32", "rank48", "alias48", "hybrid", "full")


def sample(out):
    """Tiny, independent development corpus. Never ingest tests or user files."""
    corpus = []
    sources = {}
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for pattern in ("scripts/*.py", "tools/spud-gui/*.cs", "crates/spud-chat/src/*.rs",
                    "crates/spud/src/resident/serve/chat.js", "crates/spud/*.hpp"):
        paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", head,
                                         pattern.split("*")[0].rsplit("/", 1)[0]], text=True)
        parts = []
        for name in paths.splitlines():
            if not Path(name).match(pattern) or "test" in name or "/vendor/" in name:
                continue
            blob = subprocess.check_output(["git", "show", f"{head}:{name}"])
            parts.append(blob.decode("utf8").split("#[cfg(test)]")[0])
            if sum(map(len, parts)) >= 64000:
                break
        sources[pattern] = len(parts)
        corpus.append("\n".join(parts)[:64000])
    path = out / "code.txt"
    path.write_bytes("\n".join(corpus).encode())
    require(path.stat().st_size > 0, "empty code sample")
    return dict(head=head, groups=sources, sha256=sha(path))


def prompts(stage, limit):
    # Independent synthetic development tasks, no gate or holdout text.
    if stage == "long":
        from check_dynamic_experts import FIXTURE, request
        return {"warm": dict(body_for("warm", True, None), max_tokens=16),
                "code": dict(body_for("code", True, None), max_tokens=limit),
                "rust70": request(FIXTURE)}
    if stage == "explore":
        schema = "\n".join(f"    {k}: {t}," for k, t in (
            ("subscription_key", "String"), ("pending_acknowledgements", "Vec<u64>"),
            ("message_watermark", "u64"), ("retries_remaining", "u8"),
            ("resume_after", "Option<u64>"), ("closed", "bool")))
        cases = {
            "rust": f"""Implement this Rust module. Return only Rust code including imports,
a public EventBuffer with exactly the following fields and a complete impl.
{schema}
Implement new, enqueue, acknowledge, retry, drain_confirmed, close and resume.
Acknowledge only contiguous sequences. Ignore duplicates. Do not panic on overflow.
Add at least five unit tests. No unsafe or external dependencies.""",
            "python": """Write the complete Python source of a typed asyncio LRU with
get_or_create, invalidate, get_many, a monotonic TTL, async context manager and
per-key coalescing. Cancellation by a client must not stop the shared task.
Include imports, annotations, docstrings and pytest tests for failures and retries.
Output only code beginning with imports.""",
            "ts": """Refactor these TypeScript declarations into a complete working module.
export type RevalidationState = { latestFetchRevision: number; pendingRequests: Map<string, Promise<Response>>; }
export type CacheRecord = { checkedAtMillis: number; responseBody: Uint8Array; entityTag?: string; }
Write a generic conditional fetch cache with fetchOrRevalidate, invalidateAll,
lookupFresh, abortPending, and deterministic handling of stale requests.
Include runnable tests. Return TypeScript only.""",
        }
    else:
        cases = {
            "go": """Generate a complete Go package implementing a thread safe ordered
priority queue of scheduled jobs with timeouts and context cancellation. Implement
Push, Peek, Pop, Cancel, Run and Close, an example and a test file. Use standard
library heap.Interface. Return Go source only. Begin with package scheduler.""",
            "cpp": """Provide only modern C++20 source including headers. Build a generic
interval map with paint, remove and lookup methods. Merge adjacent equal ranges,
support non-default-constructible mapped types and strong exception safety.
Show deterministic tests for nested overlap, split and erasure at the end.""",
            "js": """Create a streaming incremental UTF-8 CSV parser as an ES module.
Use a TextDecoder, quoted fields including escaped quotes, BOM stripping, CRLF
split across chunks and empty trailing fields. Export parseRecords, CsvError,
readHeaders, normalizeRecord and parseChunks. Supply tests with node:test.
Start with export class CsvError and respond only with JavaScript.""",
        }
    warm = dict(body_for("warm", True, None), max_tokens=16)
    bodies = {"warm": warm}
    for task, prompt in cases.items():
        b = dict(body_for("warm", True, None), max_tokens=limit, reasoning_effort="off")
        b["messages"][0]["content"] = prompt
        bodies[task] = b
    if stage in ("check", "direct"):
        # Different from the standard speed gate. Keep planning tokens visible.
        code = "\n".join(
            f"    EventKind.{name.upper()}: Rule(key='{name}_id', ttl={20+i}, "
            f"retries={i%4}, channel=Channel.{channel}),"
            for i, (name, channel) in enumerate(
                (f"{entity}_{op}", channel)
                for entity, channel in [("order","SALES"),("item","STOCK"),("cart","SALES"),
                                        ("shipment","MAIL"),("refund","MONEY"),("payment","MONEY"),
                                        ("account","USERS"),("invoice","MAIL")]
                for op in ("created","updated","cancelled","archived")))
        b = dict(body_for("warm", True, None), max_tokens=limit)
        b["messages"][0]["content"] = """Review this Python event dispatcher and return
a multi-file patch. Keep its public interface, ensure exactly one retry timer per key,
evict expired entries and include tests proving errors don't block other channels.
Use only the standard library. Show the implementation after a concise explanation.

# rules.py
RULES = {
""" + code + """
}
# queue.py
from rules import RULES
active = {}
def submit(event, now, emit):
    rule = RULES[event.kind]
    key = event.data[rule.key]
    if key in active: return False
    active[key] = (event, now + rule.ttl)
    emit(rule.channel, event)
    return True
"""
        bodies["patch"] = b
        # Exact saved short benchmark body, scored only after selection.
        # This standalone measurement does not replace the isolated speed gate.
        bodies["code"] = body_for("code", True, None)
    if stage == "direct":
        return {"warm":warm, **{k:dict(bodies[k],reasoning_effort="off") for k in ("patch","code")}}
    return bodies


def trial(a, cfg, cmd, profile, local, inputs, pair, side, rows):
    dest = a.out / f"{pair}-{side}"
    private = dest / "private"
    clone = private / profile.relative_to(local)
    clone.parent.mkdir(parents=True)
    shutil.copyfile(profile, clone)
    env = dict(SPUD_BENCH_TOKEN_EVENTS="1", SPUD_BENCH_MTP_VOCAB=side)
    if side.startswith(("rank", "alias")):
        env["SPUD_BENCH_MTP_CODE"] = str(a.out/"code.txt")
    configure(env, private)
    print(pair, side, "loading", flush=True)
    start = time.time()
    with q4.sensors(cfg, dest), open_worker(cmd, dest/"worker", keep_profiles=True) as worker:
        save(dest/"startup.json", dict(start=start, seconds=time.time()-start, env=env))
        log = (dest/"worker/worker.log").read_text(encoding="utf8", errors="replace")
        require("gfx1201 wave32" in log and "Using mtp-2 profile" in log, "profile/device")
        for task, (body, ids) in inputs.items():
            events = {}
            phase = {} if a.stage == "long" else None
            data, answer = measure(worker, "Qwen4", body, token_arrivals=events, phase=phase)
            if phase is not None:
                data["phase"] = phase
            save(dest/(task+".json"), dict(data, arrivals=events, input_sha256=digest(ids), text=answer))
            w = data["worker"]
            m = w["mtp"]
            require(w["prompt"] == len(ids) and w["gpu_experts"] == 3200 and
                    w["speculation"] == "mtp-2", "configuration mismatch")
            if task == "warm":
                continue
            n = w["generated"]
            natural = a.stage == "long" and data["finish"] == "stop"
            # Server usage and the output digest include the final EOS. The
            # EOS is never sent as a token event. Do not time that final gap.
            if natural and m["observed_tokens"] == n - 1:
                n -= 1
                require(n > 1 and 1 in events and n in events, "missing last nonterminal event")
                data["client_ttft_s"] = events[1]
                data["client_decode_tps"] = (n-1)/(events[n]-events[1])
                save(dest/(task+".json"), dict(data, arrivals=events, input_sha256=digest(ids),
                     delivered=n, text=answer))
            require((natural or n == body["max_tokens"]) and len(events) == n and w["tokens_sha256"], "delivery endpoints")
            core = m.get("composition", {}).get("core")
            policy = side if side in ("full", "hybrid") else "adaptive"
            require(m["vocab_policy"] == policy and m["proposed"] and m["verified_rows"] and
                    (core == int(side[-2:])*1024 and m["indexed_steps"] if side.startswith(("compose","rank","alias"))
                     else core is None), "inactive draft mode")
            if side in ("hybrid", "full"):
                require(m[side+"_steps"] == m["draft_steps"], "inactive fixed head")
            elif side == "adaptive":
                require(m["indexed_steps"] and core is None, "inactive Adaptive index")
            require(m["first_proposed"]+m["second_proposed"] == m["proposed"], "proposal accounting")
            gaps = sorted(1000*(events[j]-events[j-1]) for j in range(2, n+1))
            acc = m["accepted"]
            accepted = sum(i*x for i, x in enumerate(acc))
            # Natural stop may also verify the terminal ID. It isn't delivered.
            require(sum(acc)+accepted == w["generated"]-1, "verification accounting")
            row = dict(pair=pair, side=side, task=task, input=len(ids), output=n,
                       input_hash=digest(ids), output_hash=w["tokens_sha256"], cached=w["cached"],
                       decode=data["client_decode_tps"], prefill=data["timings"]["prefill_tps"],
                       ttft=data["client_ttft_s"], wall=data["client_s"],
                       proposed=m["proposed"], accepted=accepted, pct=100*accepted/m["proposed"],
                       per_window=(n-1)/sum(acc), first=sum(acc[1:]), first_n=m["first_proposed"],
                       second=acc[2], second_n=m["second_tested"], absent1=m["unavailable"][0],
                       absent2=m["unavailable"][1], draft=m["draft_s"], verify=m["verify_s"],
                       catchup=m["catchup_s"], steps=m["draft_steps"], indexed=m["indexed_steps"],
                       **{f"p{p}_ms": gaps[math.ceil(len(gaps)*p/100)-1] for p in (50,95,99)})
            print(pair, side, task, "tok/s %.2f accept %.2f absent %d/%d" %
                  (row["decode"], row["pct"], row["absent1"], row["absent2"]), flush=True)
            rows.append(row)
            with (a.out/"rows.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
                writer.writerows(rows)
    require(sha(profile) == sha(clone), "profile mutated")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "exe", "out"):
        p.add_argument(key, type=lambda value: Path(value).resolve())
    p.add_argument("--limit", type=int, default=192)
    p.add_argument("--stage", choices=("explore", "check", "direct", "long"), default="explore")
    p.add_argument("--pairs", type=int, default=1)
    p.add_argument("--arms", nargs="+", choices=MODES, default=MODES)
    a = p.parse_args()
    require(len(set(a.arms)) == len(a.arms) and a.pairs >= 1, "duplicate arms/invalid pairs")
    cfg, case, _, _, profile, local = environment(a.root, "iq3")
    cmd = case["cmd"].copy()
    cmd[0] = str(a.exe)
    cmd[5] = str((a.root.parents[1]/cmd[5]).resolve(strict=True))
    a.out.mkdir(parents=True)
    model=Path(cmd[5]).stat()
    order = [a.arms if i % 2 == 0 else a.arms[::-1] for i in range(a.pairs)]
    plan = dict(argv=sys.argv, cmd=cmd, order=order, exe=sha(a.exe), profile=sha(profile),
                model_bytes=model.st_size, model_mtime_ns=model.st_mtime_ns,
                head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                script=sha(Path(__file__)), start=time.time(),
                primary="Paired delivered tok/s and accepted/proposed per task. No cached tokens.",
                rule="Fixed blocks, report all. Require >=3 pairs, equal ID hashes, consistent signs "
                     "and median speed delta exceeding max(1%, 2 MAD) for speed claims. "
                     "Rerun only invalid blocks, keep divergences. Private profile, no initial history.")
    if any(x.startswith(("rank", "alias")) for x in a.arms):
        plan["sample"] = sample(a.out)
    save(a.out/"plan.json", plan)
    rows = []
    try:
        inputs = {k: (b, tokens(cmd[0], cmd[5], b)) for k, b in prompts(a.stage, a.limit).items()}
        save(a.out/"inputs.json", inputs)
        for i, arms in enumerate(order, 1):
            for arm in arms:
                trial(a, cfg, cmd, profile, local, inputs, i, arm, rows)
        plan["equal_ids"] = {k: len({r["output_hash"] for r in rows if r["task"] == k}) == 1
                             for k in inputs if k != "warm"}
        print(plan["equal_ids"])
    finally:
        save(a.out/"plan.json", dict(plan, end=time.time()))


if __name__ == "__main__":
    main()
