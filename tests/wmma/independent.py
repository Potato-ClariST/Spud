"""Create fresh, versioned acceptance inputs ONLY after the user approves and freezes a policy."""
import argparse
import json
from pathlib import Path
import random
import secrets

from development import encode
from replay import digest, holdout, load, save, sha

CATEGORIES = ("reason", "code", "json", "tool", "retrieval")
LANGUAGES = ("hk", "en")


def question(gen, lang, category, i, sample):
    hk = lang == "hk"
    a, b, c = gen.randint(2, 16), gen.randint(3, 14), gen.randint(1, 25)
    ref = gen.randrange(10000000, 100000000)
    lead = f"單號 {ref}。\n" if hk else f"Ticket {ref}.\n"
    tools = None
    if category == "reason":
        balance = gen.randint(100, 500)
        delta = gen.randint(1, 60)
        text = (f"開舖有 {balance} 本簿。收到 {a} 箱，每箱 {b} 本，賣咗 {c} 本，再捐出 {delta} 本。"
                "列出最後數量，只寫整數。" if hk else
                f"A shop opens with {balance} notebooks. It gets {a} boxes of {b}, sells {c}, "
                f"and donates {delta}. Return only the integer number left.")
        answer = str(balance + a*b - c - delta)
    elif category == "code":
        values = [gen.randrange(1, 40) for _ in range(7)]
        step = gen.choice((2, 3))
        offset = gen.randrange(step)
        code = f"v = {values}\nprint(sum(v[{offset}::{step}]) + {b})"
        text = ("以下 Python 3 程式輸出咩？只寫印出嘅整數。\n" if hk else
                "Give only the integer printed by the Python 3 snippet.\n") + code
        answer = str(sum(values[offset::step]) + b)
    elif category == "json":
        word = gen.choice(["灣仔", "九龍", "太古", "大埔", "屯門"] if hk else
                          ["west", "east", "central", "north", "south"])
        opened = gen.choice([True, False])
        flag = str(opened).lower()
        text = (f"只輸出一個 JSON 物件，唔好加其他欄位。area 係字串「{word}」，"
                f"key 係字串「0{ref}」，open 係布林值 {flag}。" if hk else
                f"Return only one JSON object. Its only fields are area (string {word}), "
                f"key (string 0{ref}), and open (boolean {flag}).")
        answer = dict(area=word, key=f"0{ref}", open=opened)
    elif category == "tool":
        sku = f"{gen.choice(('LM','PT','WD','NH','ZF'))}-{ref%100000:05}"
        text = (f"請調用 check_stock 查一次貨號 {sku}。唔好估庫存，等工具回覆。" if hk else
                f"Look up SKU {sku} with exactly one check_stock request. Wait for the result.")
        tools = [dict(type="function", function=dict(
            name="check_stock", description="Request the available count by SKU.",
            parameters=dict(type="object", required=["sku"], properties={"sku": dict(type="string")})))]
        answer = dict(sku=sku)
    elif category == "retrieval":
        j = gen.randrange(64)
        values = gen.sample(range(100000, 1000000), 64)
        text = ((f"搵出站點 S{j:03} 嘅編號，只寫六位數字。\n" if hk else
                 f"Give only the six-digit code for station S{j:03}.\n") +
                "\n".join(f"S{k:03} | {v}" for k, v in enumerate(values)))
        answer = str(values[j])
    else:
        raise ValueError(category)
    body = holdout.request(lead+text, 512)
    if tools:
        body["tools"] = tools
    if sample:
        body.update(temperature=0.7, top_k=20, top_p=0.9, min_p=0)
    return dict(task=f"{'sample' if sample else 'greedy'}-{category}-{lang}-{i:03}", language=lang,
                category=category, sample=sample, body=body, expected=answer, plain=not sample and i < 10)


def record_lines(gen, n, lang):
    values = gen.sample(range(100000, 1000000), n)
    label = "站" if lang == "hk" else "station"
    return [f"{label} {i:05d} | {v}\n" for i, v in enumerate(values)], values


def long_question(gen, lang, index):
    # A complete record costs about 16 Qwen4 tokens. Generate the whole
    # archive at this size, before drawing the queries, without truncation.
    lines, values = record_lines(gen, 5700+index*255, lang)
    ids = [gen.randrange(lo, hi) for lo, hi in zip(range(0, len(lines), len(lines)//12),
                                                   range(len(lines)//12, len(lines)+1, len(lines)//12))][:12]
    gen.shuffle(ids)
    order = ", ".join(f"{i:05d}" for i in ids)
    answer = [str(values[i]) for i in ids]
    instruction = (f"只按以下次序輸出十二個站嘅六位數字，每個一行，唔好寫站號或其他字。\n{order}\n"
                   if lang == "hk" else
                   f"Look up these stations in the exact order shown. Return only their twelve "
                   f"six-digit codes, one per line. Omit station IDs and all other text.\n{order}\n")
    body = holdout.request(f"#{gen.randrange(10**8)}\n" + instruction + "".join(lines) + instruction, 4096)
    return dict(task=f"archive-{index}-{lang}", sample=False, language=lang, category="archive",
                body=body, expected=answer, plain=True)


def speed_question(gen, lang, n, i):
    lines, _ = record_lines(gen, n, lang)
    text = ("將所有紀錄轉為 JSON 陣列，每行一個物件，欄位 station 同 code 都係字串。由第一行開始，唔好省略。\n"
            if lang == "hk" else
            "Convert every record into a JSON array. Put one object on each line with string fields "
            "station and code. Start at the first row. Do not omit records.\n")
    body = holdout.request(f"#{gen.randrange(10**8)}\n" + text + "".join(lines), 256)
    body.update(temperature=0.7, top_k=20, top_p=0.9, min_p=0)
    return dict(task=f"speed-{n}-{lang}-{i:02}", sample=True, language=lang, category="speed",
                body=body, expected=None, plain=False)


def corpus(gen, lang):
    # A different multi-turn record for each block. No evaluation question is
    # used for calibrating a kernel, sampling policy or expert cache.
    turns = []
    hk = lang == "hk"
    for i in range(28):
        a, b, c = gen.randrange(1000), gen.randrange(2, 14), gen.randrange(100, 901)
        station = gen.choice(["大埔", "東涌", "旺角", "荃灣", "灣仔", "北角"] if hk else
                             ["west", "north", "east", "central", "south", "port"])
        message = (f"第 {i} 次交收，{station} 有 {a} 份，來貨 {b} 箱，每箱 {c} 份。更新紀錄，列出數量。\n"
                   if hk else f"Entry {i}. The {station} office has {a} units and receives {b} crates "
                   f"of {c}. Show the new quantity as a record.\n")
        result = json.dumps(dict(place=station, before=a, added=b*c, total=a+b*c), ensure_ascii=False)
        turns.append(message + f"count = {a} + {b} * {c}\n{result}\n")
    return holdout.request("".join(turns), 16)


def valid_window(piece):
    # The last token is only a label. Check the inputs to all 85 calls.
    return len(piece) == 512 and not {248044, 248046}.intersection(piece[256:511])


def numeric_block(gen, lang, tokenize, i):
    seq = tokenize(corpus(gen, lang))
    offset = gen.randrange(24, len(seq)-512)
    piece = seq[offset:offset+512]
    if not valid_window(piece):
        valid = [j for j in range(24, len(seq)-512) if valid_window(seq[j:j+512])]
        if not valid:
            raise ValueError("no interior window of 512 tokens")
        offset = gen.choice(valid)
        piece = seq[offset:offset+512]
    return piece, dict(i=i, language=lang, offset=offset, digest=digest(piece))


def build(root, tokenize):
    if (root/"data").exists():
        raise FileExistsError("use a new approval directory")
    data = root/"data"
    data.mkdir()
    seed = secrets.token_hex(32)
    save(data/"seed.json", dict(seed=seed))
    gen = random.Random(seed)
    tokens, blocks = [], []
    for i in range(130):
        lang = LANGUAGES[i % 2]
        piece, block = numeric_block(gen, lang, tokenize, i)
        tokens.extend(piece)
        blocks.append(block)
    if len(tokens) != 130*512 or len({b["digest"] for b in blocks}) != 130:
        raise ValueError("incomplete or repeated numeric corpus")
    save(data/"sample.tokens", tokens)
    save(data/"blocks.json", blocks)
    tasks = [question(gen, lang, category, i, sample) for i in range(100)
             for category in CATEGORIES for sample in (False, True) for lang in LANGUAGES]
    gen.shuffle(tasks)
    speeds = [speed_question(gen, lang, n, i) for i in range(8)
              for lang in LANGUAGES for n in (222, 904)]
    archive = [long_question(gen, lang, i) for i, lang in enumerate(("en", "hk", "hk"))]
    warm = question(gen, "en", "reason", 999, False)
    warm["task"] = "warm"
    hashes = set()
    for name, rows in (("warm", [warm]), ("archive", archive), ("speed", speeds), ("quality", tasks)):
        with (data/(name+".jsonl")).open("x", encoding="utf-8") as stream:
            counts = []
            for j, item in enumerate(rows):
                ids = tokenize(item["body"])
                key = digest(ids)
                if key in hashes or len(ids)+item["body"]["max_tokens"] > 262144:
                    raise ValueError("repeated or overlength input")
                hashes.add(key)
                if name == "archive" and not 65536 < len(ids) <= 131072:
                    raise ValueError(f"independent archive length {len(ids)}")
                counts.append(len(ids))
                item.update(input_sha256=key, ids=ids, prompt=len(ids))
                print(json.dumps(item, ensure_ascii=False), file=stream)
                if (j+1) % 200 == 0:
                    print(name, j+1, flush=True)
        print(name, len(rows), min(counts), max(counts), flush=True)
    save(root/"data-sha.json", {p.name: sha(p) for p in sorted(data.iterdir())})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    if load(args.root/"freeze.json")["mode"] != "balanced":
        raise ValueError("check approved policy")
    model = load(args.root/"qa-development.json")["cases"]["base"]["model"]
    build(args.root, lambda body: encode(str(args.root/"spud.exe"), model, body))
