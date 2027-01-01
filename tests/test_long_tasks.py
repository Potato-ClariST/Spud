"""CPU regression tests. Run with python -B -m unittest discover -s tests -p test_long_tasks.py."""
import io
import json
from types import SimpleNamespace
import unittest

from bench_strata_rust70k import replay
from grade_long_tasks import grade_code, grade_math, story_checks
from long_tasks import request


def block(path, sql):
    return f"\x60\x60\x60sql\n-- billing/{path}.sql\n{sql}\n\x60\x60\x60"


SQL = "\n".join((
    block("01_latest", """CREATE VIEW latest_event AS
    SELECT order_id, state FROM (
        SELECT *, row_number() OVER (PARTITION BY order_id ORDER BY stamp DESC, id DESC) AS rn
        FROM events
    ) WHERE rn=1;"""),
    block("02_net", """CREATE VIEW net_order AS
    SELECT o.id AS order_id, o.account_id, max(0, o.cents - coalesce(sum(r.cents),0)) AS net_cents
    FROM orders o JOIN latest_event e ON e.order_id=o.id
    LEFT JOIN refunds r ON o.id=r.order_id AND r.approved=1
    WHERE e.state='paid' GROUP BY o.id;"""),
    block("03_summary", """CREATE VIEW account_summary AS
    SELECT a.id AS account_id, count(n.order_id) AS paid_count, coalesce(sum(n.net_cents),0) AS net_cents
    FROM accounts a LEFT JOIN net_order n ON n.account_id=a.id WHERE a.active=1 GROUP BY a.id;"""),
))


class LongTasks(unittest.TestCase):
    def test_protocol(self):
        def worker(cached):
            reply = f"T 12\nT 34\nDONE 2 3 45 23 length 0 0 {cached}\n"
            return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(reply))
        with self.assertRaises(ValueError):
            replay(worker(0), [1, 2, 3], 2, io.StringIO())
        with self.assertRaises(ValueError):
            replay(worker(1), [1, 2, 3], 2, io.StringIO(), keep_ids=True)
        row = replay(worker(0), [1, 2, 3], 2, io.StringIO(), keep_ids=True)
        self.assertEqual(row["ids"], [12, 34])
        self.assertEqual(row["finish"], "length")

    def test_archive(self):
        for name, marker, count in (("story", "【渡尾正史】", 7), ("math", "SIGNED AMBER", 5),
                                    ("code", "-- billing/", 7)):
            a = request(name)
            self.assertEqual(a, request(name))
            self.assertEqual(a["messages"][0]["content"].count(marker), count)
        self.assertEqual(story_checks("A1\n我鬆開了手。\n"), {"han": 5, "ending": True})

    def test_math(self):
        solution = json.dumps(dict(normal=[19, 9, 2368], contingency=[16, 13, 2615], increase=247))
        self.assertEqual(grade_math(solution)["numbers"], 7)
        self.assertTrue(grade_math(solution)["json"])
        self.assertFalse(grade_math("\nResult\n" + solution)["json"])
        self.assertEqual(grade_math(solution.replace("2368", "2367"))["numbers"], 6)
        self.assertEqual(grade_math("")["numbers"], 0)
        self.assertFalse(grade_math(solution.replace("247", "true"))["json"])

    def test_sql(self):
        result = grade_code(SQL)
        self.assertEqual(result["score"], 10, result)
        self.assertEqual(result["random_pass"], result["random_total"])
        self.assertFalse(grade_code(SQL.replace("01_latest", "foo"))["format"])
        for old, new, case in [
            ("stamp DESC, id DESC", "stamp DESC, id ASC", "tie"),
            ("sum(r.cents)", "sum(DISTINCT r.cents)", "refunds"),
            ("count(n.order_id)", "count(*)", "empty"),
            ("max(0,", "max(-20,", "floor"),
        ]:
            result = grade_code(SQL.replace(old, new))
            self.assertFalse(result["checks"][case], result)
        self.assertFalse(grade_code(SQL.replace("rn=1;", "rn=1; SELECT 2;"))["format"])
        self.assertFalse(grade_code(SQL.replace("rn=1;", "rn=abs(random());"))["checks"]["tie"])
        self.assertEqual(grade_code("")["score"], 0)


if __name__ == "__main__":
    unittest.main()
