"""Check an already running local MTP server on an uncached Rust task and its retry.

The supplied tools are schemas only. Nothing from the response is executed.
"""
import argparse
import json
import os
from pathlib import Path
import secrets
import time

from check_context_limit import streaming


def tool(name, description, field):
    params = dict(type="object", required=[field], properties={field: dict(type="string")})
    return dict(type="function", function=dict(name=name, description=description, parameters=params))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=14938)
    parser.add_argument("--model", default="spud")
    parser.add_argument("--effort", choices=("off", "low", "high"))
    args = parser.parse_args()
    serve = Path(__file__).resolve().parents[1] / "crates/spud/src/resident/serve"
    source = "\n".join(f"--- {name} ---\n{(serve / name).read_text(encoding='utf8')}"
                       for name in ("mod.rs", "generate.rs"))
    body = dict(
        model=args.model, temperature=0.7, top_p=0.95, seed=42, max_tokens=2048,
        stream=True, stream_options=dict(include_usage=True, include_timings=True),
        messages=[
            dict(role="system", content=f"Review {secrets.token_hex(6)}. You review Rust code. "
                 "Answer using only the provided source. Do not call tools or run code."),
            dict(role="user", content=source + "\nExplain the condition in short_promotion. "
                 "Give a Rust unit test covering both sides of each boundary. "
                 "Keep the explanation brief and include the code in your reply."),
        ],
        tools=[tool("read_file", "Read a project file.", "path"),
               tool("search", "Find references in the project.", "query"),
               tool("list_files", "List directory contents.", "directory"),
               tool("test_results", "Look up a previous test result.", "test_name")],
    )
    if args.effort:
        body["reasoning_effort"] = args.effort
    for attempt in ("fresh", "retry"):
        start = time.perf_counter()
        events = streaming(args.port, os.environ.get("SPUD_API_KEY", ""), body)
        elapsed = time.perf_counter() - start
        usage, timing = events[-1]["usage"], events[-1]["timings"]
        choices = [choice for event in events for choice in event["choices"]]
        answer = "".join(choice["delta"].get("content") or "" for choice in choices)
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        reason = choices[-1]["finish_reason"]
        print(json.dumps(dict(attempt=attempt, seconds=round(elapsed, 3), usage=usage,
                              timings=timing, finish=reason, answer_chars=len(answer))), flush=True)
        print(answer, flush=True)
        assert timing["speculation"].startswith("mtp-"), timing
        assert cached == (0 if attempt == "fresh" else usage["prompt_tokens"] - 1), usage
        assert reason == "stop" and "short_promotion" in answer, (reason, answer[:80])


if __name__ == "__main__":
    main()
