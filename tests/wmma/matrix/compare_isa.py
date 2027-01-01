"""Compare instruction words, ignoring disassembler addresses and comments."""
import hashlib
import re
import sys
from pathlib import Path
from stats import save


def symbols(path):
    result = {}
    with path.open() as f:
        for line in f:
            symbol = re.match(r"^[a-fA-F0-9]+ <([^>]+)>:",line)
            if symbol:
                name = symbol[1]
                if name in result:
                    raise ValueError(name)
                result[name] = bytearray()
            match = re.search(r"// [a-fA-F0-9]+: ([0-9A-Fa-f ]+)", line)
            if match:
                result[name].extend(bytes.fromhex(match[1]))
    if not result or not all(result.values()):
        raise ValueError("missing instruction words")
    return {name: hashlib.sha256(words).hexdigest() for name, words in result.items()}


if __name__ == "__main__":
    left, right, output = map(Path,sys.argv[1:])
    a,b = symbols(left),symbols(right)
    rows = [dict(symbol=k,left=a.get(k,"N/A"),right=b.get(k,"N/A"),
                 match=a.get(k)==b.get(k)) for k in sorted(a.keys() | b.keys())]
    save(output,rows)
    print(len(rows),"symbols. Differences",[s["symbol"] for s in rows if not s["match"]])
