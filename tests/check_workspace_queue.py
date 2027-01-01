"""Exercise startup and workspace isolation. Loopback only unless explicitly shared."""
import argparse
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time


def check(port, key, secret):
    def request(path, body=None, scope=None, status=200):
        headers = {"Authorization": "Bearer " + key}
        if scope is not None:
            headers["X-Spud-Workspace"] = scope
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            data = json.load(response)
            assert response.status == status, (response.status, status)
            return data
        finally:
            conn.close()

    assert request("/v1/models")["data"][0]["workspace_queue"]
    endpoint = "/v1/chat/completions"
    body = dict(model="spud", messages=[dict(role="user", content="Reply exactly OK.")],
                reasoning_effort="off", temperature=0, max_tokens=8, prompt_cache_key="same")
    request(endpoint, body, key + "." + "1" * 32, status=403)
    scopes = {name: secret + "." + secrets.token_hex(16) for name in ("A", "B")}
    sequence = ["A", "A", "B", "B", "A", "public", "public", "A"]
    previous = answer = None
    hits = []
    for name in sequence:
        result = request(endpoint, body, scopes.get(name))
        usage = result["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        n = usage["prompt_tokens"]
        assert n > 1 and cached == (n - 1 if previous == name else 0), (name, n, cached)
        message = result["choices"][0]["message"]
        if answer is None:
            answer = message
        assert message == answer and message.get("content"), name
        hits.append(cached)
        previous = name
    health = request("/health")
    assert health["active"] == health["queued"] == health["waiting_queues"] == 0
    print(json.dumps(dict(order=sequence, prompt_tokens=n, cached_tokens=hits,
                          identical_answers=True, invalid_workspace_status=403)))
    return hits


def check_packs(trace, hits, require_sharing):
    # Read the first eight completions, before any optional OpenCode turn.
    reports = [json.loads(line[len(b"Metrics "):]) for line in trace.splitlines()
               if line.startswith(b"Metrics ")][:len(hits)]
    assert len(reports) == len(hits)
    counts = []
    for row, cached in zip(reports, hits):
        assert row["cached"] == cached
        q = row["q8_prompt"]
        assert q["packs"] + q["saved_packs"] == q["consumers"]
        assert q["input_bytes"] == 4 * q["input_elements"]
        assert q["packed_bytes"] * 32 == q["input_elements"] * 36
        assert q["saved_packed_bytes"] * 128 == q["saved_input_bytes"] * 36
        assert q["pack_host_us"] >= 0
        if cached:
            assert row["prompt"] - cached == 1 and q["consumers"] == 0
        elif require_sharing:
            assert q["sharing_enabled"] and q["saved_packs"] > 0, q
        counts.append(q["packs"])
    print(json.dumps(dict(packs_by_turn=counts, first_turn=reports[0]["q8_prompt"])))


def check_opencode(cli, port, root, ctx):
    # Match the desktop v2 provider in docs/api.md. Never use real sessions or MCPs.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENCODE_", "SPUD_"))}
    for name in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
                 "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        directory = root / name
        directory.mkdir()
        env[name] = str(directory)
    env["OPENCODE_DISABLE_AUTOUPDATE"] = "1"
    work = root / "workspace"
    work.mkdir()
    config = root / "XDG_CONFIG_HOME/opencode"
    config.mkdir()
    model = dict(name="Spud", limit=dict(output=512, context=ctx),
                 compatibility=dict(reasoningField="reasoning_content"),
                 capabilities=dict(reasoning=dict(supported=True, effort=["off", "low", "high", "xhigh"])))
    provider = dict(package="@opencode/ai/providers/openai-compatible", name="Spud",
                    models=dict(spud=model), settings=dict(baseURL=f"http://127.0.0.1:{port}/v1"))
    settings = dict(providers=dict(spud=provider), autoupdate=False,
                    permissions=[dict(effect="deny", resource="*", action="*")])
    (config / "opencode.json").write_text(json.dumps(settings))
    result = subprocess.run([str(cli.resolve()), "--standalone", "run", "-m", "spud/spud#off",
                             "--format", "json", "Reply with only the word SPUDREADY. Do not use tools."],
                            timeout=90, env=env, cwd=work, capture_output=True)
    assert result.returncode == 0 and b"SPUDREADY" in result.stdout, (
        result.returncode, result.stdout[-500:], result.stderr[-500:])
    print(json.dumps(dict(opencode=True, port=port)))


def check_interface(host, port):
    """Connect back to a selected adapter from this PC, without a bearer token."""
    conn = http.client.HTTPConnection(host, port, timeout=5, source_address=(host, 0))
    try:
        conn.request("GET", "/v1/models")
        response = conn.getresponse()
        assert response.status == 200 and json.load(response)["data"][0]["id"] == "spud"
        conn.request("GET", "/health", headers={"X-Spud-Workspace": "invalid"})
        response = conn.getresponse()
        assert response.status == 403
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=Path("target/gui/spud.exe"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--trust-verified", action="store_true",
                        help="Only use for an unchanged, previously verified pack and companion.")
    parser.add_argument("--gpu-mib", type=int)
    parser.add_argument("--require-sharing", action="store_true",
                        help="Require a model and tile policy eligible for Q8_0 sharing.")
    parser.add_argument("--first-start", action="store_true",
                        help="Use serve defaults with a clean profile directory and measure time to ready.")
    parser.add_argument("--opencode", type=Path,
                        help="Also run OpenCode 2. Enables keyless local access during this test only.")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--lan", help="Optional local private IPv4. Use /32 for a self-test only.")
    parser.add_argument("--tailscale", help="Optional local Tailscale IP. Allows keyless tailnet access during test.")
    args = parser.parse_args()
    ctx = 16384 if args.opencode else 4096
    common = ["--model", str(args.model), "--no-profile", "--ctx", str(ctx),
              "--prefill-chunk", "2048", "--rdna4", "--stream-experts",
              "--fused-decode", "--device-routing"]
    env = os.environ.copy()
    empty_profile = None
    if args.first_start:
        if args.gpu_mib:
            parser.error("--first-start needs automatic VRAM placement")
        common = ["--model", str(args.model)]
        empty_profile = tempfile.TemporaryDirectory()
        env["LOCALAPPDATA"] = empty_profile.name
    elif args.gpu_mib:
        common.extend(["--gpu-mib", str(args.gpu_mib)])
    cli = str(args.cli.resolve())
    plan = json.loads(subprocess.check_output([cli, "plan", *common, "--json", "--explain"], env=env))
    assert plan["fits"] and plan["explanation"]["preflight"]["status"] == "passed"
    command = [cli, "serve", *common, "--host", "127.0.0.1", "--port", str(args.port)]
    if not args.first_start:
        command.append("--no-auto-tune")
    else:
        ctx = plan["ctx"]
        assert plan["profile_status"] == "default", plan["profile_status"]
    if args.opencode:
        command.append("--trust-loopback")
    if args.lan or args.tailscale:
        command.append("--bind-trusted")
    if args.lan:
        command.extend(["--trust-lan", args.lan + "/32"])
    if args.tailscale:
        command.extend(["--trust-tailscale", args.tailscale])
    if args.trust_verified:
        command.append("--trust-verified")
    key, secret = secrets.token_hex(32), secrets.token_hex(32)
    env.update(SPUD_API_KEY=key, SPUD_DESKTOP_KEY=secret)
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "queue.log"
        start = time.monotonic()
        with log.open("wb") as stderr, subprocess.Popen(command, stderr=stderr, env=env) as server:
            try:
                deadline = time.monotonic() + 300
                while server.poll() is None and time.monotonic() < deadline:
                    match = re.search(rb"Serving spud on http://127\.0\.0\.1:(\d+)\r?\n", log.read_bytes())
                    if match:
                        ready = time.monotonic() - start
                        port = int(match.group(1))
                        assert not args.port or args.port == port
                        for name in ("lan", "tailscale"):
                            host = getattr(args, name)
                            if host:
                                check_interface(host, port)
                                print(json.dumps({name: "self-connect passed"}))
                        hits = check(port, key, secret)
                        if args.opencode:
                            check_opencode(args.opencode, port, Path(tmp), ctx)
                        break
                    time.sleep(0.1)
                else:
                    raise RuntimeError(log.read_text(encoding="utf-8", errors="replace")[-600:])
            finally:
                if server.poll() is None:
                    server.terminate()
        trace = log.read_bytes()
        assert key.encode() not in trace and secret.encode() not in trace
        check_packs(trace, hits, args.require_sharing)
        if args.first_start:
            phases = [b"Startup capacity ", b"Loading ", b"Startup bandwidth ", b"Serving "]
            if not args.trust_verified:
                phases.insert(1, b"Verifying model and sidecar")
            order = [trace.index(phase) for phase in phases]
            assert order == sorted(order) and b"Tuning MTP-2" not in trace
            assert not list(Path(empty_profile.name).rglob("tuning.lock"))
            print(json.dumps(dict(ctx=ctx, usable_bytes=plan["budget"]["gpu_available"],
                                  ready_s=round(ready, 3), verified=not args.trust_verified)))
            empty_profile.cleanup()
        loads = [int(n) for n in re.findall(rb"Loading (\d+) GPU experts,", trace)]
        assert 1 <= len(loads) <= 4 and loads == sorted(loads, reverse=True), loads
        print(json.dumps(dict(startup_gpu_experts=loads,
                              dxgi_retries=trace.count(b"DXGI budget shortfall"))))


if __name__ == "__main__":
    main()
