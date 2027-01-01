"""Replay an explicitly selected local worker. Keep raw token stamps and failed attempts."""
import argparse
from contextlib import suppress
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_long_tasks import body_for
from bench_strata_rust70k import digest, evict_single_prefix, tokens
import bench_long_holdout as holdout
from check_dynamic_experts import request, FIXTURE
from nemochonk.inventory import inventory

clock = time.perf_counter


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with open(path, "rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def timing(samples, count, wall):
    r = {"wall_s": wall, "arrivals": samples, "generated": count}
    if 1 in samples:
        r["ttft_s"] = samples[1]
        if count > 1 and samples.get(count, 0) > samples[1]:
            r["decode_tps"] = (count - 1) / (samples[count] - samples[1])
    if count > 1 and set(samples) == set(range(1, count + 1)):
        gaps = sorted(1000*(samples[i+1]-samples[i]) for i in range(1, count))
        for p in (50, 95, 99):
            r[f"p{p}_ms"] = gaps[math.ceil(p*len(gaps)/100)-1]
    return r


@lru_cache(maxsize=64)
def encode(cli, model, body, model_version, cli_version):
    # Cache inputs only. No decoder or worker state is shared between runs.
    return tokens(cli, model, json.loads(body))


def prompts(cli, model, tasks, round_id):
    def tokenize(body):
        return encode(cli, model, json.dumps(body), Path(model).stat().st_mtime_ns, Path(cli).stat().st_mtime_ns)

    for name in tasks:
        if name == "rust":
            body = request(FIXTURE)
        elif name == "holdout":
            body = holdout.request(holdout.archive(round_id)[0], 4096)
        elif name == "inventory":
            body = holdout.request(inventory(), 2048)
        elif name in ("2k", "8k"):
            n = int(name[0])*1024
            # The 2K prompt must not be a prefix of the 8K prompt.
            question = "Summarize the checks by unit.\n" if name == "2k" else "List the unit checks by number.\n"
            lines = [f"Unit {i} checked {i*17%997} packets on Tuesday.\n" for i in range(n//6)]
            left, right = 0, len(lines)
            while left < right:
                mid = (left+right)//2
                b = holdout.request(question+"".join(lines[:mid]), 128)
                if len(tokenize(b)) < n:
                    left = mid+1
                else:
                    right = mid
            body = holdout.request(question+"".join(lines[:left]), 128)
        else:
            body = body_for(name, True, 128)
        ids = tokenize(body)
        if len(ids)+body["max_tokens"] > 262144 or (name == "holdout" and len(ids) <= 65536):
            raise ValueError("invalid prompt length")
        yield name, body, ids


def monitor(stop, reader_path, out):
    sys.path[:0] = [str(reader_path), str(reader_path / "serve")]
    try:
        import telemetry
        reader = telemetry.monitor_reader(amd=True)
        try:
            with (out/"sensors.jsonl").open("x") as stream:
                while not stop.is_set():
                    row = dict(unix=time.time(), **reader.read())
                    for i, key in [(1, "sclk_mhz"), (2, "mclk_mhz")]:
                        sensor = reader.data.sensors[i]
                        if sensor.supported:
                            row[key] = sensor.value
                    print(json.dumps(row), file=stream, flush=True)
                    stop.wait(1)
        finally:
            reader.close()
    except Exception:
        (out/"sensors.error").write_text(traceback.format_exc(), encoding="utf8")


def strata_turn(proc, log, body, ids):
    limit = body["max_tokens"]
    sample = "temperature=0.7 top_p=0.9 top_k=20" if body["temperature"] else "temperature=0 top_k=1"
    msg = f"GEN {limit} {sample} seed=42 " + ",".join(map(str, ids)) + "\n"
    stamps, outputs = {}, []
    start = clock()
    proc.stdin.write(msg)
    proc.stdin.flush()
    for line in proc.stdout:
        elapsed = clock()-start
        fields = line.split()
        if line.startswith("T "):
            outputs.append(int(fields[1]))
            stamps[len(outputs)] = elapsed
            continue
        print(line.rstrip(), file=log, flush=True)
        if line.startswith("ERR"):
            raise ValueError(line)
        if line.startswith("DONE "):
            r = timing(stamps, len(outputs), elapsed)
            r.update(prompt=int(fields[2]), cached=int(fields[8]), finish=fields[5],
                     ids=outputs, tokens_sha256=digest(outputs), reported=int(fields[1]),
                     done=line.strip(), prefill_tps=len(ids)*1000/float(fields[3]),
                     engine_decode_tps=(len(outputs)-1)*1000/float(fields[4]) if float(fields[4]) else None)
            return r
    raise RuntimeError("no DONE")


def strata(cmd, out, inputs, **kwargs):
    with (out/"worker.log").open("wb") as err, (out/"protocol.log").open("w") as log:
        start = clock()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, text=True, encoding="utf8", errors="replace")
        timer = threading.Timer(2400, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:
                print(line.rstrip(), file=log, flush=True)
                if line.startswith("ERR"):
                    raise ValueError(line)
                if line.startswith("READY ") and line.split()[1] == "262144":
                    break
            else:
                raise RuntimeError(f"no READY, return code {proc.poll()}")
            save(out/"startup.json", {"ready_s": clock()-start})
            for name, body, ids in inputs:
                if name != "warm" and "glimmer" in Path(cmd[0]).name:
                    evict_single_prefix(proc, ids[0], log)
                t = time.time()
                record(out, name, body, ids, strata_turn(proc, log, body, ids), t)
        finally:
            timer.cancel()
            if proc.poll() is None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait(30)
                except (subprocess.TimeoutExpired, OSError):
                    proc.kill()
            proc.wait()
            with suppress(OSError):
                proc.stdin.close()
            proc.stdout.close()


def code_probe_env(cmd, case):
    if "code_probe" in case:
        probe = case["code_probe"]
        binary = "spud-panels.exe" if probe == "i8p" else "spud-codes.exe"
        if (Path(cmd[0]).name != binary or case.get("window_fp8") not in ("draft", "verify", "both")
                or probe not in ("i8p", "i8", "ds", "e4", "w", "x", "both", "legacy")):
            raise ValueError("code probes require the isolated binary and an explicit role")
        os.environ["SPUD_CODE_PROBE"] = probe


def spud(cmd, out, inputs, case, round_id):
    from bench_spud_long import check_mode, measure, startup
    from muse.serve import open_worker
    family = case["family"]
    saved = None
    if case.get("profile"):
        opt = [cmd[0], "optimize", *cmd[cmd.index("--model"):]]
        for action in (["tune", "show"] if case.get("tune") else ["show"]):
            args = opt + (["--show"] if action == "show" else
                          ["--ctx", str(case.get("ctx", 262144)), "--kv-v", "q8"])
            save(out/(action+"-args.json"), args)
            start = clock()
            with (out/(action+".log")).open("wb") as log, (out/(action+".json")).open("wb") as result:
                rc = subprocess.run(args, stdout=result, stderr=log, timeout=3000)
            save(out/(action+"-time.json"), {"elapsed_s": clock()-start, "returncode": rc.returncode})
            rc.check_returncode()
        saved = load(out/"show.json")
        if saved["profile_status"] != "applied" or saved["settings"]["ctx"] != case.get("ctx", 262144):
            raise ValueError("profile mismatch")
        if case.get("expected_mode") and case["expected_mode"] != saved["speculation"]:
            raise ValueError("optimizer fallback")
    if case.get("token_events"):
        os.environ["SPUD_BENCH_TOKEN_EVENTS"] = "1"
    if case.get("nano_breakdown"):
        os.environ["SPUD_PROFILE_NEMOCHONK"] = "1"
    if case.get("short_iq3"):
        os.environ["SPUD_BENCH_IQ3_TILE"] = "256"
    if "window_fp8" in case:
        mode = case["window_fp8"]
        if mode not in ("draft", "verify", "both"):
            raise ValueError("invalid experimental role")
        os.environ["SPUD_BENCH_FP8_WINDOW"] = mode
    code_probe_env(cmd, case)
    cmd = [*cmd, *case.get("serve_flags", [])]
    save(out/"serve-args.json", cmd)
    with open_worker(cmd, out/"live", keep_profiles=True) as worker:
        if saved:
            startup(worker, family, saved)
        save(out/"startup.json", {"ready_s": worker.ready})
        for name, body, ids in inputs:
            ts = time.time()
            stamps = {}
            r, answer = measure(worker, family, body, token_arrivals=stamps, record_cache_hits=True,
                                expected_ctx=case.get("ctx", 262144))
            m = r["worker"]
            r.update(timing(stamps, m["generated"], r["client_s"]))
            r.update(prompt=m["prompt"], cached=m["cached"], answer=answer,
                     prefill_tps=r["timings"]["prefill_tps"], engine_decode_tps=r["timings"]["decode_tps"],
                     tokens_sha256=m.get("tokens_sha256"), profile_key=saved["profile_key"] if saved else None,
                     exe_sha256=sha(cmd[0]), model=Path(case["model"]).name)
            if name == "holdout":
                r.update(round=round_id, score=holdout.grade(answer, holdout.archive(round_id)[1]))
            if name != "warm":
                try:
                    check_mode(m, family, saved["speculation"] if saved else case["expected_mode"], saved)
                except (ValueError, KeyError) as err:
                    r["mode_error"] = str(err)
            record(out, name, body, ids, r, ts)


def llama(cmd, out, inputs):
    import http.client
    import secrets
    import socket
    with socket.socket() as tmp:
        tmp.bind(("127.0.0.1", 0))
        port = tmp.getsockname()[1]
    secret = secrets.token_hex(24)
    headers = {"Authorization": "Bearer "+secret, "Content-Type": "application/json"}
    cmd = [*cmd, "--host", "127.0.0.1", "--port", str(port)]
    save(out/"command.json", cmd)
    with (out/"worker.log").open("wb") as log:
        t0 = clock()
        proc = subprocess.Popen(cmd+["--api-key", secret], stdout=log, stderr=log)
        try:
            while clock()-t0 < 420:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama startup {proc.returncode}")
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    conn.request("GET", "/health", headers=headers)
                    with conn.getresponse() as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    pass
                finally:
                    conn.close()
                time.sleep(.5)
            else:
                raise TimeoutError("llama startup")
            save(out/"startup.json", {"ready_s": clock()-t0})
            for name, body, ids in inputs:
                data = {k: body[k] for k in ("temperature", "top_p", "top_k", "seed") if k in body}
                data.update(prompt=ids, n_predict=body["max_tokens"], stream=True, return_tokens=True,
                            repeat_penalty=1, min_p=0, cache_prompt=False)
                payload = json.dumps(data)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1200)
                stamps, outputs, final = {}, [], None
                ts, start = time.time(), clock()
                frames = []
                try:
                    conn.request("POST", "/completion", payload, headers)
                    with conn.getresponse() as response:
                        if response.status != 200:
                            raise ValueError(response.read()[:500])
                        for line in response:
                            dt = clock()-start
                            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                                continue
                            item = json.loads(line[5:])
                            frames.append((dt, item))
                            if item.get("tokens"):
                                outputs.extend(item["tokens"])
                                stamps[len(outputs)] = dt
                            if item.get("stop"):
                                final = item
                    elapsed = clock()-start
                finally:
                    conn.close()
                    save(out/(name+"-stream.json"), frames)
                if not final:
                    raise RuntimeError("missing final event")
                t = final["timings"]
                r = timing(stamps, len(outputs), elapsed)
                r.update(reported=t["predicted_n"], prompt=t["prompt_n"], cached=t.get("cache_n"),
                         finish="stop" if final.get("stop_type") == "eos" else final.get("stop_type"),
                         ids=outputs, tokens_sha256=digest(outputs), timings=t,
                         prefill_tps=t["prompt_per_second"], engine_decode_tps=t["predicted_per_second"])
                record(out, name, body, ids, r, ts)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)


def record(out, name, body, ids, r, start):
    errors = []
    r.update(start_unix=start, input_sha256=digest(ids), output_limit=body["max_tokens"],
             request_sha256=hashlib.sha256(json.dumps(body).encode()).hexdigest())
    if r["prompt"] != len(ids) or r["generated"] != r.get("reported", r["generated"]):
        errors.append("token counts")
    if r["cached"] != 0:
        errors.append("prefix reuse")
    if r.get("mode_error"):
        errors.append("mode: " + r["mode_error"])
    if "score" in r and not r["score"]["exact"]:
        errors.append("incorrect")
    if name in ("story", "math", "code") and r["generated"] != 128:
        errors.append("incomplete quick probe")
    if name in ("rust", "holdout", "inventory") and r["finish"] != "stop":
        errors.append("incomplete")
    r["exclusions"] = errors
    save(out/(name+".json"), r)
    print(out.name, name, r["prompt"], r["generated"], r.get("prefill_tps"),
          r.get("decode_tps"), errors, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("group", nargs="+")
    ap.add_argument("--tasks", default="story,math,code")
    ap.add_argument("--round", type=int, default=3)
    args = ap.parse_args()
    plan = load(args.manifest)
    root = args.manifest.resolve().parent
    os.environ["LOCALAPPDATA"] = str(root/"private")
    for key in list(os.environ):
        if key.startswith("SPUD_"):
            del os.environ[key]
    for key in args.group:
        os.environ.pop("SPUD_BENCH_TOKEN_EVENTS", None)
        os.environ.pop("SPUD_PROFILE_NEMOCHONK", None)
        os.environ.pop("SPUD_BENCH_IQ3_TILE", None)
        os.environ.pop("SPUD_BENCH_FP8_WINDOW", None)
        os.environ.pop("SPUD_CODE_PROBE", None)
        case = plan["cases"][key]
        cmd, model = case["cmd"], case["model"]
        out = root/key
        out.mkdir()
        save(out/"command.json", cmd)
        event = threading.Event()
        mon = threading.Thread(target=monitor, args=(event, Path(plan["telemetry"]), out), daemon=True)
        mon.start()
        start = time.time()
        try:
            print(time.strftime("%X"), key, flush=True)
            meta = dict(case, exe_sha256=sha(cmd[0]), cli_sha256=sha(plan["cli"]), start_unix=start,
                        round=args.round, recorder_sha256=sha(__file__))
            save(out/"run.json", meta)
            tasks = ["warm"] + case.get("tasks", args.tasks.split(","))
            inputs = list(prompts(plan["cli"], model, tasks, args.round))
            save(out/"inputs.json", {n: dict(body=b, ids=i) for n, b, i in inputs})
            if case.get("engine") == "spud":
                spud(cmd, out, inputs, case, args.round)
            elif case.get("engine") == "llama":
                llama(cmd, out, inputs)
            else:
                strata(cmd, out, inputs)
        except Exception:
            (out/"error.txt").write_text(traceback.format_exc(), encoding="utf8")
            traceback.print_exc()
        finally:
            event.set()
            mon.join(5)
            save(out/"elapsed.json", dict(seconds=time.time()-start))
            with (root/"journal.jsonl").open("a", encoding="utf8") as stream:
                print(json.dumps(dict(run=key, finished=time.time(), error=(out/"error.txt").exists())), file=stream)


if __name__ == "__main__":
    main()
