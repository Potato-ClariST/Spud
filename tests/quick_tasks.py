"""Short speed probes only. Separate content from calibration and long evaluation."""
import random

TASKS = ("story", "math", "code")
LIMIT = 128


def prompt(task):
    rng = random.Random(510)
    names = ["Alvin", "Cara", "Faye", "Doris", "Florence", "Joe", "Lily", "Pam"]
    if task == "story":
        details = []
        for i in range(32):
            obj = rng.choice(["a cloth map", "a chipped tile", "a ticket punch", "a yellow umbrella", "a lunch box"])
            event = rng.choice(["a late bus", "a new footbridge", "a windstorm", "the first day of school", "a power cut"])
            details.append(f"Scene {i+1}. In {1980+i}, {rng.choice(names)} brought {obj} back to the shop. "
                           f"The family was still talking about {event}. Nobody mentioned the old street name. "
                           f"The receipt was signed by {rng.choice(names)}.")
        return ("以下係一間舊舖嘅資料。請用香港繁體中文創作一篇 600 字嘅短篇小說，"
                "將三代人嘅回憶串連起來，用一件物品貫穿全文。\n" + "\n".join(details))
    if task == "math":
        lines = []
        for i in range(39):
            a, b, c = [rng.randint(10, 80) for _ in range(3)]
            lines.append(f"Machine {i+1}: each run needs {a} minutes and costs {b} credits. "
                         f"Each successful run produces {c} parts. It can run up to {rng.randint(2, 7)} times.")
        return ("Choose two distinct machines and the number of sequential runs on each to produce at least "
                "360 parts in at most 240 minutes at minimum cost. All runs succeed. Give a detailed proof in "
                "Traditional Chinese and a Python cross-check.\n" + "\n".join(lines))
    if task == "code":
        files = []
        for i in range(23):
            files.append(f"# reports/r{i}.py\nfrom shared import read_rows\n\ndef count_{i}(path):\n"
                         f"    rows = read_rows(path)\n    return sum(row.units for row in rows "
                         f"if row.owner == '{rng.choice(names)}' and row.cost <= {rng.randrange(50)})\n")
        return ("Refactor this Python package so each input file is read only once, preserving every report. "
                "Deliver shared.py, the report registry and pytest tests in separate fenced blocks. "
                "Files have CSV headers owner,units,cost. Integer columns are nonnegative.\n" + "\n".join(files))
    raise ValueError(task)
