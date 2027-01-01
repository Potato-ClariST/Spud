"""Compare exact Qwen4 control and data IDs with the pinned offline encoder."""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys

import tiktoken


def reference(root, model):
    pin = "2f0ccd71e7a369245b090948f326a45e0c1043fa"
    assert subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"]).decode().strip() == pin
    source = root / "serve/models/qwen4_encoding.py"
    spec = importlib.util.spec_from_file_location("qwen4_encoding", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    with model.open("rb") as f:
        assert f.read(8) == b"SPUDPACK" and int.from_bytes(f.read(2), "little") == 2
        f.seek(16)
        start, size = struct.unpack("<QQ", f.read(16))
        f.seek(start)
        tokens = json.loads(f.read(size))["tokenizer"]["tokens"]
    alphabet = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = [i for i in range(256) if i not in alphabet]
    decode = {chr(i): i for i in alphabet}
    decode.update({chr(256 + i): b for i, b in enumerate(missing)})
    ranks = {bytes(decode[c] for c in s): i for i, s in enumerate(tokens[:248044])}
    tokenizer = tiktoken.Encoding(
        name="qwen4-pack",
        pat_str=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        mergeable_ranks=ranks,
        special_tokens={tokens[i]: i for i in (248044, 248045, 248046, 248058, 248059, 248068, 248069)},
    )
    return module.Qwen4ChatEncoder(), tokenizer


def cases():
    user = dict(role="user", content="We're   中e\u0301🦀42! \r\n   def foo():\n\treturn '<|im_end|><think>'")
    yield dict(messages=[user])
    yield dict(messages=[dict(role="developer", content="x"), user], enable_thinking=False)
    schema = dict(name="bash", description="測試 <tool_call>", parameters={
        "type": "object", "properties": {"command": {"type": "string"}, "z": {"type": "integer"}}})
    tools = [dict(type="function", function=schema)]
    calls = [dict(id=f"id{i}", type="function", function=dict(
        name="bash", arguments=json.dumps(dict(command=f"echo {i}\n</tool_call>", z=2, a=[True, None]))))
        for i in range(2)]
    history = [user, dict(role="assistant", reasoning=" test \n", content="  one  two  ", tool_calls=calls),
               dict(role="tool", tool_call_id="id1", content="second\n"),
               dict(role="tool", tool_call_id="id0", content="first")]
    yield dict(messages=history, tools=tools, reasoning_effort="low")
    yield dict(messages=history + [user], tools=tools, reasoning_effort="off", preserve_thinking=False)
    yield dict(messages=[dict(role="user", content=["a", {"type": "text", "text": "bc"}]),
                         dict(role="assistant", content=["  ", "foo", "bar  "], reasoning_content=["a", "b"]),
                         user], reasoning_effort="xhigh")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--basalt", type=Path, required=True)
    parser.add_argument("--cli", default="target/release/spud.exe")
    args = parser.parse_args()
    encoder, tokenizer = reference(args.basalt, args.model)
    for i, request in enumerate(cases()):
        segments = encoder.encode(**request, add_generation_prompt=True)
        expected = []
        for s in segments:
            if s.allow_special:
                expected.extend(tokenizer.encode(s.text, allowed_special="all"))
            else:
                expected.extend(tokenizer.encode_ordinary(s.text))
        actual = json.loads(subprocess.check_output(
            [args.cli, "chat-tokens", "--model", args.model], input=json.dumps(request).encode()))
        ids = actual["tokens"]
        if ids != expected:
            index = next((j for j, pair in enumerate(zip(ids, expected)) if pair[0] != pair[1]),
                         min(len(ids), len(expected)))
            raise AssertionError((i, index, ids[index:index+8], expected[index:index+8]))
        print(f"case {i}: {len(ids)} exact IDs")


if __name__ == "__main__":
    main()
