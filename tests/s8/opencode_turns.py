"""Exercise a real OpenCode client against an isolated loopback Spud server."""
import argparse
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from threading import Thread
import time
from urllib.request import Request, urlopen

sys.path.append(str(Path(__file__).resolve().parents[1]))
from bench_sources import recorded_kernels
from check_context_limit import logged_kernels


CODING = [
    ("implement merge_ranges(ranges) for scheduling. Accept unsorted (start, end) tuples, "
     "skip empty or reversed ranges (start >= end), merge touching or overlapping ranges, and return "
     "a sorted list of tuples without mutating input",
     ["assert merge_ranges([]) == []",
      "a = [(8,12),(2,4),(3,5),(9,10),(7,7),(5,6),(11,4)]",
      "assert merge_ranges(a) == [(2,6),(8,12)] and a[0] == (8,12)",
      "assert merge_ranges([(0,3),(-4,0),(2,4)]) == [(-4,4)]"]),
    ("switch to HTTP text processing. Implement parse_headers(lines) returning a dict from "
     "lowercase names to lists of values in arrival order. Split on the first colon, trim "
     "both sides, keep empty values, skip malformed lines and empty names",
     ["assert parse_headers([]) == {}",
      "assert parse_headers([' X : a:b ', 'bad', ': no', 'X:']) == {'x':['a:b','']}",
      "assert parse_headers(['A:1','B: 2','a: 3']) == {'a':['1','3'],'b':['2']}"]),
    ("switch to dependency graphs. Implement build_order(deps) for a dict mapping task names "
     "to lists of prerequisites. Include prerequisite-only names, always choose the smallest "
     "currently available name alphabetically, ignore duplicate edges, return None on cycles "
     "and don't mutate input",
     ["assert build_order({}) == []",
      "assert build_order({'z':[], 'b':['a','a'], 'd':['b']}) == ['a','b','d','z']",
      "assert build_order({'a':['b'],'b':['a'],'c':[]}) is None",
      "assert build_order({'a':['a']}) is None"]),
    ("change parse_headers only. Also skip lines starting with a hash after trimming whitespace, "
     "even if they contain a colon",
     ["assert parse_headers(['  # note: ignore','Y: #ok']) == {'y':['#ok']}"]),
    ("implement decode_ms(report). Use the read tool on ./routes.rs in the current directory "
     "for the actual Spud report format. "
     "Return a dict of total decode host milliseconds per token by operator, summing across "
     "layers, excluding group.* intervals. Return {} for zero tokens. Keep all existing functions",
     ["assert decode_ms({'profile':{'decode':{'tokens':0,'operators':{}}}}) == {}",
      "ops = {'1':{'q':{'host_us':200},'group.a':{'host_us':550}},"
      "'2':{'q':{'host_us':400},'k':{'host_us':800}}}",
      "assert decode_ms({'profile':{'decode':{'tokens':2,'operators':ops}}}) == {'q':0.3,'k':0.4}"]),
]

CODING_CHECK = """import ast, builtins
from pathlib import Path
module = ast.parse(Path('calc.py').read_text())
assert all(isinstance(n, ast.FunctionDef) and not n.decorator_list for n in module.body)
for node in ast.walk(module):
    assert not isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef))
    if isinstance(node, ast.Attribute):
        assert node.attr in 'append extend pop insert sort split partition strip lower startswith items keys values get setdefault add discard remove update copy difference union issubset'.split(), node.attr
    if isinstance(node, ast.Name):
        assert not node.id.startswith('_' * 2)
allowed = {k: vars(builtins)[k] for k in
           'list tuple dict set len sorted min max range enumerate any all zip reversed sum'.split()}
scope = {'__builtins__': allowed}
exec(compile(module, 'calc.py', 'exec'), scope)
globals().update({k:v for k,v in scope.items() if not k.startswith('_')})
"""


def tool_outcomes(events_by_turn, wall, *, require_routes=False):
    turns = []
    sessions = set()
    for i, (events, seconds) in enumerate(zip(events_by_turn, wall, strict=True)):
        calls = [e["part"] for e in events if e["type"] == "tool_use"]
        sessions.update(e["sessionID"] for e in events if e["type"] == "tool_use")
        tools = [call["tool"] for call in calls]
        exits = [call["state"]["metadata"]["metadata"]["exit"] for call in calls
                 if call["tool"] == "shell" and call["state"]["status"] == "completed"]
        if not {"read", "edit"}.issubset(tools) or len(exits) < 2 or exits[0] == 0 or exits[-1] != 0:
            raise ValueError(f"missing test failure, edit or passing retry on turn {i}")
        if require_routes and i == len(events_by_turn) - 1 and not any(
            call["tool"] == "read" and call["state"]["status"] == "completed"
            and Path(call["state"]["input"]["path"]).name == "routes.rs" for call in calls
        ):
            raise ValueError("missing successful routes.rs read on the report turn")
        turns.append(dict(wall_s=seconds, tools=tools, exits=exits,
                          errors=sum(call["state"]["status"] == "error" for call in calls),
                          retries=sum(e["type"] == "retry" for e in events)))
    if len(sessions) != 1:
        raise ValueError("expected one continued OpenCode session")

    return turns


def summarize(folder, turns, bounds=None):
    # The client can send a separate title request. Only the configured
    # 1,024-token main requests belong to the inference totals.
    pattern = (r"Prompt (\d+), cached (\d+), limit 1024\nFirst token after ([\d.]+)s\n"
               r"Generated (\d+), total ([\d.]+)s")
    log = (folder / "server.log").read_text(encoding="utf8")
    requests = [dict(prompt=int(p), cached=int(c), ttft_s=float(f), generated=int(n), total_s=float(s))
                for p, c, f, n, s in re.findall(pattern, log)]
    metrics = [json.loads(line[8:]) for line in log.splitlines() if line.startswith("Metrics ")]
    if metrics:
        requests = [r for r in metrics if r["limit"] == 1024]
    elif bounds:
        raise ValueError("coding measurements require a server with request metrics")
    cached = [r["ttft_s"] for r in requests if r["cached"]]
    if not cached:
        raise ValueError("no resumed main requests in server log")
    tokens = sum(r["generated"] for r in requests)
    decode = sum(r["total_s"] - r["ttft_s"] for r in requests)
    summary = dict(turns=turns, client_s=sum(t["wall_s"] for t in turns), main_requests=requests, generated=tokens,
                   median_cached_ttft_s=median(cached), server_s=sum(r["total_s"] for r in requests),
                   decode_tps=(tokens - len(requests)) / decode)
    if metrics:
        steps = tokens - len(requests)
        summary.update(
            cached_requests=len(cached), prompt=sum(r["prompt"] for r in requests),
            cached=sum(r["cached"] for r in requests), median_ttft_s=median(r["ttft_s"] for r in requests),
            mapped_triples_per_step=sum(r["mapped_triples"] for r in requests) / steps,
            mapped_bytes_per_step=sum(r["mapped_bytes"] for r in requests) / steps,
            refreshed=sum(r["refreshed"] for r in requests),
            refresh_s=sum(r["refresh_s"] for r in requests),
            reused_copies=sum(r["copies"]["reused"] for r in requests),
            placement_s=sum(r["placement_s"] for r in requests),
            auxiliary_requests=[r for r in metrics if r["limit"] != 1024],
            min_host_free=min(r["min_host_free"] for r in metrics),
            min_dxgi_margin=min(r["min_dxgi_margin"] for r in metrics),
            peak_dxgi=max(r["peak_dxgi"] for r in metrics),
            peak_commit=max(r["peak_commit"] for r in metrics),
            peak_working_set=max(r["peak_working_set"] for r in metrics))
        if bounds:
            for turn, (start, end) in zip(turns, bounds, strict=True):
                subset = [r for r in metrics[start:end] if r["limit"] == 1024]
                turn.update(prompt=subset[0]["prompt"], cached=subset[0]["cached"],
                            ttft_s=subset[0]["ttft_s"], generated=sum(r["generated"] for r in subset),
                            decode_tps=sum(r["generated"] - 1 for r in subset) /
                            sum(r["total_s"] - r["ttft_s"] for r in subset))
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


@contextmanager
def launch(server, log, *, draft_first=False, appdata=None):
    backend = os.environ.copy()
    if appdata is not None:
        backend["LOCALAPPDATA"] = str(appdata)
    backend.pop("SPUD_API_KEY", None)
    if draft_first:
        backend["SPUD_TEST_DRAFT_FIRST"] = "1"
    with log.open("wb") as output, subprocess.Popen(server, stderr=output, env=backend) as worker:
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if worker.poll() is not None:
                    raise RuntimeError(log.read_text())
                lines = log.read_text().splitlines()
                if lines and lines[-1].startswith("Serving spud on "):
                    yield lines[-1].split()[-1] + "/v1"
                    return
                time.sleep(.1)
            raise TimeoutError("server load")
        finally:
            worker.terminate()
            worker.wait(timeout=15)


def chat_request(url, body):
    return Request(url + "/chat/completions", data=body, headers={"Content-Type": "application/json"})


def normalized_reply(data):
    # IDs and creation times differ on each call. Preserve text, tool
    # names and arguments, finish reasons, token counts and prefix hits.
    events = [s[6:] for s in data.splitlines() if s.startswith(b"data: ")]
    if events:
        if events.pop() != b"[DONE]" or not events:
            raise ValueError("incomplete test stream")
        frames = [json.loads(s) for s in events]
    else:
        frames = [json.loads(data)]
    for frame in frames:
        frame.pop("id", None)
        frame.pop("created", None)
        for choice in frame["choices"]:
            message = choice.get("delta", choice.get("message", {}))
            for call in message.get("tool_calls", []):
                call.pop("id", None)
    return frames


def placement_match(body, expected, actual):
    """Compare normalized streams separately from cache usage. Keep only hashes and flags."""
    def digest(frames):
        return hashlib.sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest()

    def choices(frames):
        for f in frames:
            if "choices" not in f or "error" in f:
                raise ValueError("invalid placement replay")
        return [c for f in frames for c in f["choices"]]

    return dict(input_hash=hashlib.sha256(body).hexdigest(),
                reference_hash=digest(expected), output_hash=digest(actual),
                choices_match=choices(expected) == choices(actual), exact=expected == actual)


@contextmanager
def record_chats(url, records, *, transform=None):
    if records is None:
        yield url
        return

    # Only the disposable test client's JSON requests, in memory. Never
    # retain headers or forward to an address supplied by the caller.
    class Recorder(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if self.path != "/v1/chat/completions" or not 0 < size <= 2 << 20:
                self.send_error(400)
                return
            body = self.rfile.read(size)
            if transform is not None:
                body = transform(body)
            with urlopen(chat_request(url, body), timeout=300) as response:
                data = bytearray()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", response.headers["Content-Type"])
                    self.end_headers()
                    for line in response:
                        data.extend(line)
                        self.wfile.write(line)
                except ConnectionError:
                    # A disposable client can exit before its title completes.
                    # Replay needs the full server-side request sequence.
                    data.extend(response.read())
                records.append((body, normalized_reply(bytes(data))))

    with HTTPServer(("127.0.0.1", 0), Recorder) as listener:
        thread = Thread(target=listener.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{listener.server_port}/v1"
        finally:
            listener.shutdown()
            thread.join()


def check_replay(log, command, count, *, check_router=False):
    """Equal answers alone cannot detect a silent fallback to plain decode."""
    def option(name):
        return command[command.index(name) + 1]

    depth = next((f"mtp-{d}" for d in [1, 2] if f"--mtp-{d}" in command), "off")
    kv = option("--kv-v") if "--kv-v" in command else "q8"
    policy = option("--mtp-vocab") if "--mtp-vocab" in command else (
        "adaptive" if "--mtp-adaptive-vocab" in command else
        "shortlist" if "--mtp-shortlist" in command else "full")
    shortlist = {"shortlist": True, "full": False}.get(policy)
    lines = log.read_text(encoding="utf8").splitlines()
    if check_router:
        prefix = "Kernel settings "
        *_, kernels = [json.loads(line[len(prefix):]) for line in lines if line.startswith(prefix)]
        if (not kernels["stream_experts"] or kernels["compact_routing"] != ("--compact-routing" in command)
                or kernels.get("gpu_prompt_groups", False) != ("--gpu-prompt-groups" in command)
                or kernels.get("gpu_prompt_softmax", False) != ("--gpu-prompt-softmax" in command)
                or logged_kernels(lines) != "q8"):
            raise ValueError(f"{log.name}: unexpected prompt router")
    rows = [json.loads(line[8:]) for line in lines if line.startswith("Metrics ")]
    if not count or len(rows) != count:
        raise ValueError(f"{log.name}: expected {count} metrics, got {len(rows)}")
    for i, r in enumerate(rows):
        actual = depth if r["greedy"] else "off"
        if (r["configured_depth"] != depth or r["speculation"] != actual
                or (r["limit"] == 1024 and not r["greedy"])
                or bool(r["mtp"]) != (actual != "off")
                or (r["mtp"] and r["mtp"]["shortlist"] is not shortlist)
                or (r["mtp"] and r["mtp"].get("vocab_policy", policy if shortlist is not None else None) != policy)
                or r["ctx"] != int(option("--ctx")) or r["gpu_experts"] != int(option("--gpu-experts"))
                or r["prefill_tile"] != int(option("--prefill-chunk"))
                or (r["kv_k"], r["kv_v"]) != ("nvfp4" if kv == "nvfp4" else "q8", kv)
                or r["elastic"] != ("--elastic-experts" in command)):
            raise ValueError(f"{log.name}: unexpected mode or placement at request {i}")


def large_project(work):
    """Build a deterministic module index for a longer, isolated repository session."""
    directory = work / "reports"
    directory.mkdir()
    index = ["# Reporting project", "The following is a read-only module catalog for reference.",
             "The editable calculation functions live in calc.py.", ""]
    for i in range(512):
        metric = ("latency", "throughput", "retries", "memory")[i % 4]
        name = f"{metric}_{i:04}"
        key = f"{metric}.{i:04}"
        source = (f"def {name}(rows):\n"
                  f"    return sum(row.get('{key}', 0) for row in rows)\n")
        (directory / f"{name}.py").write_text(source, encoding="utf8")
        index.append(f"- reports/{name}.py provides {name}(rows) for the sum of {key} "
                     f"across samples in partition {i}. Missing samples contribute zero.")
    catalog = "\n".join(index) + "\n"
    (work / "AGENTS.md").write_bytes(catalog.encode())
    return hashlib.sha256(catalog.encode()).hexdigest()


def client_turns(url, root, ctx, timeout, log, *, coding=True, out=None, large=False, first_only=False):
    """Exercise the same isolated tool loop, keeping client events in memory unless out is set."""
    wall, bounds, events = [], [], []
    cli = shutil.which("opencode-cli.exe")
    if not cli:
        raise FileNotFoundError("opencode-cli.exe")
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENCODE_")}
    for key in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
                "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        directory = root / key
        directory.mkdir()
        env[key] = str(directory)
    env["OPENCODE_DISABLE_AUTOUPDATE"] = "1"
    work = root / "workspace"
    work.mkdir()
    if large:
        print("Catalog SHA-256", large_project(work), flush=True)
    config = root / "XDG_CONFIG_HOME/opencode"
    config.mkdir()
    calc = work / "calc.py"
    calc.write_text("def add(a,b):\n    return a - b\n")
    model = dict(name="Spud", limit=dict(output=1024, context=ctx),
                 compatibility=dict(reasoningField="reasoning_content"),
                 capabilities=dict(reasoning=dict(supported=True, effort=["off", "low", "high", "xhigh"])))
    provider = dict(package="@opencode/ai/providers/openai-compatible", name="Spud",
                    models=dict(spud=model), settings=dict(baseURL=url))
    settings = dict(providers=dict(spud=provider), autoupdate=False, permissions=[
        dict(effect="deny", resource="*", action="*"),
        dict(effect="allow", resource="*calc.py", action="read"),
        dict(effect="allow", resource="*calc.py", action="edit"),
        dict(effect="allow", resource="python check.py", action="shell")])
    if coding:
        shutil.copyfile(Path(__file__).resolve().parents[2] / "tools/spud-bench/src/native/report/routes.rs",
                        work / "routes.rs")
        settings["permissions"].append(dict(effect="allow", resource="*routes.rs", action="read"))
        # Expose failing assertions without granting arbitrary shell commands.
        settings["permissions"].append(dict(effect="allow", resource="*check.py", action="read"))
    (config / "opencode.json").write_text(json.dumps(settings))
    tests = ["assert add(2,3)==5", "assert add(-5,3)==-2"]
    turns = [
        ("fix add(a,b) to return the sum", []),
        ("also implement double(x) returning twice x", ["assert double(6)==12"]),
        ("also implement triple(x) returning three times x", ["assert triple(7)==21"]),
    ]
    # Execute only checked function definitions in this disposable project.
    check = """import ast
from pathlib import Path
module = ast.parse(Path('calc.py').read_text())
for node in ast.walk(module):
    assert type(node) in (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
                          ast.Name, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.BinOp, ast.Constant,
                          ast.Expr, ast.UnaryOp, ast.USub), type(node)
exec(compile(module, "calc.py", "exec"), {"__builtins__": {}}, globals())
"""
    if coding:
        turns = turns[:1] + CODING
        check = CODING_CHECK
    for i, (task, extra) in enumerate(turns[:1] if first_only else turns):
        tests.extend(extra)
        checks = sum(line.startswith("assert ") for line in tests)
        (work / "check.py").write_text(check + "\n".join(tests) + f"\nprint('{checks} checks passed')\n")
        constraint = "Use plain Python, no imports or annotations." if coding else "Use simple arithmetic only."
        if coding:
            constraint += (" The only permitted shell command is python check.py. "
                           "Use read directly on calc.py, check.py or routes.rs in the current directory. "
                           "Do not list or search directories. Edit only calc.py.")
        prompt = (f"Run python check.py first. Read calc.py and {task} in that file. "
                  f"{constraint} Run python check.py again. Reply with the test result only.")
        cmd = [cli, "--standalone", "run", "-m", "spud/spud#off", "--format", "json"]
        if i:
            cmd.append("--continue")
        before = log.read_bytes().count(b"Metrics ")
        start = time.monotonic()
        proc = subprocess.run([*cmd, prompt], timeout=timeout, env=env, cwd=work, capture_output=True)
        elapsed = time.monotonic() - start
        if coding:
            after = log.read_bytes().count(b"Metrics ")
            bounds.append((before, after))
        if out is not None:
            (out / f"turn-{i}.jsonl").write_bytes(proc.stdout)
            (out / f"turn-{i}.err").write_bytes(proc.stderr)
        events.append([json.loads(s) for s in proc.stdout.splitlines()])
        wall.append(elapsed)
        result = subprocess.run([sys.executable, "-I", "check.py"], cwd=work, timeout=10,
                                capture_output=True, text=True)
        if out is not None:
            print(json.dumps(dict(turn=i, wall_s=elapsed, client=proc.returncode,
                                  check=result.returncode, result=result.stdout, error=result.stderr)), flush=True)
            shutil.copyfile(calc, out / f"turn-{i}.txt")
        else:
            print(f"live coding turn {i + 1}: {checks} checks, {elapsed:.2f}s", flush=True)
        proc.check_returncode()
        result.check_returncode()
    return tool_outcomes(events, wall, require_routes=coding and not first_only), bounds


def run(args, root):
    ctx = args.ctx or (262144 if args.coding else 16384)
    server = [args.cli.resolve(), "serve", "--ctx", str(ctx), "--gpu-mib", str(args.gpu_mib),
              "--threads", "8", "--gpu-experts", str(args.gpu_experts if args.coding else 5700),
              "--prefill-chunk", str(args.prefill_chunk or (4096 if args.coding else 512)), "--cpu-activations", "q8-k",
              "--port", "0", "--model", args.model]
    if args.trust_verified:
        server.append("--trust-verified")
    if not args.baseline:
        server.append("--stream-experts")
    if args.exact_scores:
        server.append("--exact-scores")
    if args.kv_v != "q8":
        server.extend(["--kv-k", "nvfp4" if args.kv_v == "nvfp4" else "q8", "--kv-v", args.kv_v])
    if args.wide_experts:
        server.append("--wide-experts")
    if args.compact_routing:
        server.append("--compact-routing")
    if args.gpu_prompt_groups:
        server.append("--gpu-prompt-groups")
        if args.gpu_prompt_softmax:
            server.append("--gpu-prompt-softmax")
    if args.packed_kv:
        server.append("--packed-kv")
    if args.fused_decode:
        server.append("--fused-decode")
    if args.device_routing:
        server.append("--device-routing")
    if args.elastic_experts:
        server.append("--elastic-experts")
    if args.replay_router or args.replay_groups:
        # The FP16 prompt kernels have a single way to group and normalize routes.
        server.extend(recorded_kernels(args.cli))
    plain = server.copy()
    if args.mtp:
        server.append(f"--mtp-{args.mtp}")
    vocab = []
    if args.mtp_adaptive_vocab:
        vocab = ["--mtp-adaptive-vocab"]
    elif args.mtp_shortlist:
        vocab = ["--mtp-shortlist"]
    elif args.mtp_vocab:
        vocab = ["--mtp-vocab", args.mtp_vocab]
    server.extend(vocab)
    log = args.out / "server.log"
    modes = {"plain": plain} if args.replay_plain or args.replay_depths else {}
    for experts in args.replay_experts:
        candidate = server.copy()
        candidate[candidate.index("--gpu-experts") + 1] = str(experts)
        modes[f"experts-{experts}"] = candidate
    if args.replay_depths:
        other = f"mtp-{3 - args.mtp}"
        modes[other] = [*plain, f"--{other}", *vocab]
    if args.replay_hybrid:
        modes["hybrid"] = [*plain, "--mtp-2", "--mtp-vocab", "hybrid"]
    if args.replay_router:
        if args.compact_routing:
            modes["host"] = [arg for arg in server if arg != "--compact-routing"]
        else:
            modes["compact"] = [*server, "--compact-routing"]
    if args.replay_groups:
        other = server.copy()
        if args.compact_routing:
            other[other.index("--compact-routing")] = "--gpu-prompt-groups"
            if args.gpu_prompt_softmax:
                other.append("--gpu-prompt-softmax")
            modes["groups"] = other
        else:
            other[other.index("--gpu-prompt-groups")] = "--compact-routing"
            if args.gpu_prompt_softmax:
                other.remove("--gpu-prompt-softmax")
            modes["compact"] = other
    records = [] if modes else None
    run_info = dict(binary_sha256=hashlib.sha256(args.cli.read_bytes()).hexdigest(),
                    harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    ctx=ctx, replays=list(modes), large_project=args.large_project,
                    arguments=server[2:server.index("--model")] + server[server.index("--model")+2:])
    (args.out / "config.json").write_text(json.dumps(run_info, indent=2), encoding="utf8")
    with launch(server, log) as endpoint:
        prefix = "Kernel settings "
        kernels = [json.loads(line[len(prefix):]) for line in log.read_text(encoding="utf8").splitlines()
                   if line.startswith(prefix)]
        if not args.baseline and (not kernels or not kernels[-1]["rdna4"]):
            raise ValueError("expected RDNA4 kernels")
        if kernels and "wmma_scores" in kernels[-1]:
            if kernels[-1]["wmma_scores"] != (not args.baseline and not args.exact_scores):
                raise ValueError("unexpected page score precision")
        with record_chats(endpoint, records) as url:
            turns, bounds = client_turns(url, root, ctx, args.turn_timeout, log, coding=args.coding,
                                         out=args.out, large=args.large_project)
    summarize(args.out, turns, bounds)
    if args.large_project:
        summary = json.loads((args.out / "summary.json").read_text(encoding="utf8"))
        if min(r["prompt"] for r in summary["main_requests"]) < 20000:
            raise ValueError("OpenCode omitted or truncated the module catalog")
        if any(t["errors"] or t["retries"] for t in turns):
            raise ValueError("unexpected tool error or retry in large project")
    if records is not None:
        check_replay(log, server, len(records), check_router=args.replay_router or args.replay_groups)
        for mode, command in modes.items():
            replay_log = args.out / f"replay-{mode}.log"
            comparison = []
            with launch(command, replay_log) as endpoint:
                for i, (body, expected) in enumerate(records):
                    with urlopen(chat_request(endpoint, body), timeout=300) as response:
                        actual = normalized_reply(response.read())
                    # Placement or normalization can change the continuation.
                    # Each recorded body supplies its own history. Finish the
                    # comparison before reporting differences. No tools execute.
                    comparison.append(placement_match(body, expected, actual))
            check_replay(replay_log, command, len(records), check_router=args.replay_router or args.replay_groups)
            if comparison:
                replay_log.with_suffix(".json").write_text(json.dumps(comparison, indent=2))
            misses = [i for i, row in enumerate(comparison) if not row["exact"]]
            print(f"{mode} replay matched {len(records) - len(misses)}/{len(records)}, mismatches {misses}",
                  flush=True)
            if misses and (not args.replay_experts or command == server):
                raise AssertionError(f"{mode} response diverged at requests {misses}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("target/release/spud.exe"))
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--exact-scores", action="store_true", help="use FP32 page scores")
    parser.add_argument("--wide-experts", action="store_true")
    router = parser.add_mutually_exclusive_group()
    router.add_argument("--compact-routing", action="store_true")
    router.add_argument("--gpu-prompt-groups", action="store_true")
    parser.add_argument("--gpu-prompt-softmax", action="store_true", help="use experimental normalization on the GPU grouping arm")
    parser.add_argument("--packed-kv", action="store_true")
    parser.add_argument("--fused-decode", action="store_true")
    parser.add_argument("--device-routing", action="store_true")
    parser.add_argument("--coding", action="store_true", help="device routing with changing coding topics, defaults to 256K")
    parser.add_argument("--large-project", action="store_true", help="include a 512-module catalog in coding turns")
    parser.add_argument("--ctx", type=int, choices=(16384, 32768, 65536, 131072, 262144))
    parser.add_argument("--kv-v", choices=("q8", "q4", "nvfp4"), default="q8")
    parser.add_argument("--gpu-experts", type=int, default=3270)
    parser.add_argument("--gpu-mib", type=int, default=12288, help="GPU cap for fixed-placement comparisons")
    parser.add_argument("--turn-timeout", type=int, default=420, help="client timeout per turn in seconds")
    parser.add_argument("--prefill-chunk", type=int)
    parser.add_argument("--mtp", type=int, choices=(1, 2))
    vocab = parser.add_mutually_exclusive_group()
    vocab.add_argument("--mtp-shortlist", action="store_true")
    vocab.add_argument("--mtp-adaptive-vocab", action="store_true")
    vocab.add_argument("--mtp-vocab", choices=("full", "shortlist", "hk", "hybrid", "adaptive", "adaptive-two"))
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--replay-experts", nargs="+", type=int, default=[],
                        help="replay identical tool requests, changing only the permanent expert count")
    replay.add_argument("--replay-plain", action="store_true",
                        help="replay the identical local MTP requests against a fresh plain server")
    replay.add_argument("--replay-depths", action="store_true",
                        help="replay the identical requests against plain and the other MTP depth")
    replay.add_argument("--replay-hybrid", action="store_true",
                        help="replay the same adaptive MTP-2 tool session with the fixed hybrid vocabulary")
    replay.add_argument("--replay-router", action="store_true",
                        help="replay with compact routing, or the host router if compact was live")
    replay.add_argument("--replay-groups", action="store_true",
                        help="compare compact routing and GPU prompt groups on identical requests")
    parser.add_argument("--elastic-experts", action="store_true")
    parser.add_argument("--trust-verified", action="store_true")
    options = parser.parse_args()
    if options.large_project and not options.coding:
        parser.error("--large-project requires --coding")
    if options.replay_router and (not options.coding or options.gpu_prompt_groups):
        parser.error("--replay-router requires --coding with host or compact routing")
    if options.replay_groups and not ((options.compact_routing or options.gpu_prompt_groups) and options.coding):
        parser.error("--replay-groups requires --coding and --compact-routing or --gpu-prompt-groups")
    if options.gpu_prompt_softmax and not (options.replay_groups or options.gpu_prompt_groups):
        parser.error("--gpu-prompt-softmax requires GPU grouping")
    if (options.compact_routing or options.gpu_prompt_groups) and options.baseline:
        parser.error("prompt routing options require streamed experts")
    if options.replay_hybrid and (options.mtp != 2 or not options.mtp_adaptive_vocab):
        parser.error("--replay-hybrid requires --mtp 2 --mtp-adaptive-vocab")
    if min(options.turn_timeout, options.gpu_mib) < 1:
        parser.error("--turn-timeout and --gpu-mib must be positive")
    if options.replay_experts and (not options.coding
                                   or len(set(options.replay_experts)) != len(options.replay_experts)):
        parser.error("--replay-experts requires --coding and distinct replay counts")
    if options.coding:
        options.device_routing = options.fused_decode = options.packed_kv = True
    if options.mtp and not options.coding:
        parser.error("--mtp requires --coding")
    if options.mtp and options.prefill_chunk is None:
        options.prefill_chunk = 2048
    if (options.mtp_shortlist or options.mtp_adaptive_vocab or options.mtp_vocab) and not options.mtp:
        parser.error("draft vocabulary options require --mtp")
    if (options.replay_plain or options.replay_depths) and not options.mtp:
        parser.error("matched replay requires --mtp")
    if options.elastic_experts and not options.device_routing:
        parser.error("--elastic-experts requires --device-routing")
    if options.baseline and (options.kv_v != "q8" or options.wide_experts or options.packed_kv or options.fused_decode or options.device_routing):
        parser.error("experimental kernels require RDNA4")
    options.out.mkdir(parents=True, exist_ok=True)
    if any(options.out.iterdir()):
        parser.error("use a fresh output directory for each session")
    with tempfile.TemporaryDirectory(prefix="spud-oc-", ignore_cleanup_errors=True) as tmp:
        run(options, Path(tmp))
