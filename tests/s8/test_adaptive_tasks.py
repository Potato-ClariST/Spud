"""Check held-out answers against the constraints without using a model."""
import unittest
from itertools import permutations

import json
from pathlib import Path

DATA = json.loads((Path(__file__).resolve().parents[2] / "tools/spud-bench/src/native/fixtures.json").read_text(encoding="utf8"))
TASKS = DATA["reasoning"]


def passed(name, visible):
    if name not in TASKS:
        raise ValueError(name)
    lines = visible.strip().splitlines()
    return len(lines) == 1 and [s.strip().casefold() for s in lines[0].split("|")] == DATA["answers"][name]


class AdaptiveTasks(unittest.TestCase):
    def test_schedule(self):
        orders = []
        for slots in permutations(["Audit", "Briefing", "Coaching", "Demo", "Interview"]):
            a, b, c, d, i = map(slots.index, ("Audit", "Briefing", "Coaching", "Demo", "Interview"))
            if d == b + 1 and c == a + 2 and i > d:
                orders.append(slots)
        self.assertEqual(len(orders), 1)
        self.assertTrue(passed("schedule", " | ".join(orders[0]) + "\n"))
        self.assertFalse(passed("schedule", "Briefing|Demo|Audit|Coaching|Interview"))

    def test_budget(self):
        people = 62 + 18 + 6
        cost = 3200 + people * 45 + ((people + 7) // 8) * 48 + 500
        adult = next(p for p in range(4, 400, 4) if 62*p + 18*(p*3//4) >= cost)
        student = adult * 3 // 4
        self.assertTrue(passed("budget", f"{adult}|{student}|{62*adult + 18*student - cost}"))
        self.assertFalse(passed("budget", "108|81|556"))

    def test_travel(self):
        # Times are minutes after 08:00.
        arrivals = [("Lark", 47, 27), ("Reed", 60, 18), ("Moss", 71, 13)]
        transfers = [("Blue", 60, 95, 7), ("Gold", 65, 100, 20),
                     ("Jade", 78, 106, 16), ("Plum", 87, 110, 8)]
        fare, a, b, door = min((x+y, a, b, end+12) for a, t, x in arrivals
                               for b, start, end, y in transfers if start-t >= 15 and end+12 <= 120)
        self.assertTrue(passed("travel", f"{a}|{b}|{fare}|{8+door//60:02}:{door%60:02}"))
        for bad in ("Moss|Plum|21|10:02", "Lark|Blue|34|09:47", "Reed|Jade|34|09:46"):
            self.assertFalse(passed("travel", bad))

    def test_capacity(self):
        fee, large, small, spare = min((53*a+35*b, a, b, 18*a+11*b-100)
                                       for a in range(5) for b in range(10)
                                       if a+b <= 8 and 18*a+11*b >= 100)
        self.assertTrue(passed("capacity", f"{large}|{small}|{fee}|{spare}"))
        self.assertFalse(passed("capacity", "4|3|317|5"))

    def test_format(self):
        self.assertEqual(list(TASKS), ["schedule", "budget", "travel", "capacity"])
        for bad in ("", "108|81|56元", "108|81|56|", "108|\n81|56", "Answer: 108|81|56"):
            self.assertFalse(passed("budget", bad))
        with self.assertRaises(ValueError):
            passed("missing", "108|81|56")


if __name__ == "__main__":
    unittest.main()
