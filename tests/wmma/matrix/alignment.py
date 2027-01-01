"""Check the matching portion of two independent fixed-input diagnostic runs."""
import csv
from pathlib import Path
import sys
from stats import save


def read(path):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    lookup = {(r["variant"],r["pos"]):r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("duplicate replay position")
    return lookup


def compare(first, second):
    left,right = read(first), read(second)
    for key,x in left.items():
        y = right[key]
        yield dict(variant=key[0], position=key[1], input_id=x["input"], before=x["token"],
                   after=y["token"], input_exact=x["input"]==y["input"],
                   token_exact=x["token"]==y["token"],
                   logit_exact=(x["sha"]==y["sha"] if x["sha"] else "N/A"))


if __name__ == "__main__":
    first,second,out = map(Path,sys.argv[1:])
    rows = list(compare(first,second))
    save(out,rows)
    for name in ("input_exact","token_exact","logit_exact"):
        matches = [r[name] for r in rows if r[name] != "N/A"]
        print(name,sum(matches),len(matches))
        if not matches or not all(matches):
            raise ValueError(name)
