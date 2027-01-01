"""Quality checks on final answers only. See long_tasks.md for the manual rubric."""
from collections import Counter
from contextlib import closing
import json
import random
import re
import sqlite3

from long_tasks import code


def story_checks(text):
    text = text.strip()
    return dict(han=len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f]", text)),
                ending=text.endswith("我鬆開了手。"))


def optimum(cap):
    feasible = sorted((83*x + 94*y + 65*(y > 0) - 120*(x >= 19), x, y)
                      for x in range(cap+1) for y in range(35-x)
                      if 7*x + 2*y >= 137 and 3*x + 8*y >= 126)
    best, second = feasible[:2]
    if best[0] == second[0]:
        raise ValueError("non-unique solution")
    return [best[1], best[2], best[0]]


def grade_math(text):
    normal, contingency = optimum(34), optimum(16)
    gold = dict(normal=normal, contingency=contingency, increase=contingency[2]-normal[2])
    data = {}
    first = text.strip().partition("\n")[0]
    for sample in (first, *re.findall(r"\{[^{}]+\}", text)):
        try:
            value = json.loads(sample)
        except ValueError:
            continue
        if isinstance(value, dict) and value.keys() & gold.keys():
            data = value
            break
    valid = data.keys() == gold.keys() and sample == first
    points = 0
    for key in ("normal", "contingency"):
        values = data.get(key)
        if not (isinstance(values, list) and len(values) == 3 and all(type(i) is int for i in values)):
            valid = False
            continue
        points += 2*(values[:2] == gold[key][:2]) + (values[2] == gold[key][2])
    valid &= type(data.get("increase")) is int
    points += type(data.get("increase")) is int and data["increase"] == gold["increase"]
    return dict(json=valid, numbers=points, gold=gold, parsed=data)


VIEWS = ("latest_event", "net_order", "account_summary")
FILES = ("01_latest", "02_net", "03_summary")
COLS = (("order_id", "state"), ("order_id", "account_id", "net_cents"),
        ("account_id", "paid_count", "net_cents"))
TABLES = ("accounts", "orders", "events", "refunds")
SCHEMA = "\n".join(line for line in code().splitlines() if line.startswith("CREATE TABLE "))
SAFE_FUNCS = {"min", "max", "coalesce", "sum", "count", "row_number", "rank", "dense_rank", "ifnull",
              "first_value", "last_value", "nullif", "iif", "abs", "total", "lower", "upper", "round"}
FENCE = re.compile(r"^\x60{3}(\w*)[ \t]*\r?\n(.*?)^\x60{3}[ \t]*\r?$", re.M | re.S)
CREATE = re.compile(r"CREATE\s+VIEW\s+(\w+)\s*(?:\([\w,\s]+\))?\s+AS\s+(?:SELECT|WITH)\b", re.I)


def files(text):
    parts = list(FENCE.finditer(text))
    valid = len(parts) == 3 and not FENCE.sub("", text).strip()
    statements = {}
    for i, block in enumerate(parts):
        body = block[2].strip()
        if i < 3:
            valid &= block[1].lower() == "sql" and body.splitlines()[0:1] == [f"-- billing/{FILES[i]}.sql"]
        sql = re.sub(r"(?m)^\s*--[^\n]*", "", body).strip()
        match = CREATE.match(sql)
        if match and match[1].lower() in VIEWS:
            name = match[1].lower()
            statements[name] = sql
            valid &= i < 3 and name == VIEWS[i] and sql.endswith(";")
        else:
            valid = False
    return bool(valid and len(statements) == 3), statements


def fixture(accounts, orders, events, refunds=()):
    return accounts, orders, events, refunds


A = [(1, 1), (2, 0), (3, 1)]
O = [(1, 1, 150), (2, 1, 60), (3, 2, 90), (4, 3, 0)]
E = [(1, 1, 5, "paid"), (2, 2, 7, "paid"), (3, 3, 3, "paid"), (4, 4, 2, "paid")]
CHECKS = (
    ("missing", fixture(A, O, E[:1])),
    ("time", fixture(A, O, E + [(5, 1, 2, "cancelled"), (6, 2, 9, "void")])),
    ("tie", fixture(A, O, E + [(8, 1, 5, "cancelled"), (6, 2, 7, "pending"), (9, 2, 7, "paid")])),
    ("eligibility", fixture(A, O, E[:3] + [(5, 2, 9, "void")])),
    ("refunds", fixture(A, O, E, [(1, 1, 25, 1), (2, 1, 25, 1), (3, 1, 42, 0), (4, 2, 5, 0)])),
    ("floor", fixture(A, O, E, [(1, 1, 155, 1), (2, 2, 60, 1)])),
    ("empty", fixture(A, O, E[2:3])),
    ("count", fixture(A, O, E, [(1, 1, 150, 1), (2, 2, 20, 1), (3, 2, 55, 1)])),
    ("combine", fixture(A, O, E + [(5, 1, 1, "void")], [(1, 2, 110, 1), (2, 1, 30, 1)])),
)


def generated(seed):
    rng = random.Random(seed)
    accounts = [(i, rng.randrange(2)) for i in range(1, 8)]
    orders = [(i, rng.randrange(1, 7), rng.randrange(120)) for i in range(1, 22)]
    events = [(i, rng.randrange(1, 22), rng.randrange(5), rng.choice(["paid", "paid", "pending", "void"]))
              for i in range(1, 42)]
    refunds = [(i, rng.randrange(1, 22), rng.randrange(100), rng.randrange(2)) for i in range(1, 36)]
    return fixture(accounts, orders, events, refunds)


def expected(rows):
    accounts, orders, events, refunds = rows
    latest = {order: state for i, order, stamp, state in sorted(events, key=lambda e: (e[2], e[0]))}
    net = [(i, a, max(0, c - sum(r for _, order, r, ok in refunds if ok and order == i)))
           for i, a, c in orders if latest.get(i) == "paid"]
    totals = [(a, sum(account == a for _, account, _ in net),
               sum(c for _, account, c in net if account == a)) for a, active in accounts if active]
    return list(latest.items()), net, totals


def check_db(statements, rows):
    # Only single, name-checked CREATE VIEW statements. Execute the harness's
    # SELECTs under an authorizer with restricted functions and a VM budget.
    with closing(sqlite3.connect(":memory:", cached_statements=0)) as db:
        db.executescript("PRAGMA temp_store=MEMORY;\n" + SCHEMA)
        for table, values in zip(TABLES, rows):
            if values:
                params = ",".join("?" for _ in values[0])
                db.executemany(f"INSERT INTO {table} VALUES ({params})", values)
        db.commit()
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 100_000)
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 64)
        db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 64)
        db.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 8)
        deps = set()

        def permit(action, a, b, database, source):
            if action == sqlite3.SQLITE_READ:
                deps.add((source, a))
                ok = a in (*TABLES, *VIEWS, "sqlite_master")
            elif action == sqlite3.SQLITE_FUNCTION:
                ok = b.lower() in SAFE_FUNCS
            elif action in (sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_INSERT):
                ok = a == "sqlite_master"
            elif action == sqlite3.SQLITE_CREATE_VIEW:
                ok = a in VIEWS
            else:
                ok = action == sqlite3.SQLITE_SELECT
            return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY

        db.set_authorizer(permit)
        defined, passed = [], []
        for i, (name, gold) in enumerate(zip(VIEWS, expected(rows))):
            budget = iter(range(500))
            db.set_progress_handler(lambda: next(budget, None) is None, 500)
            deps.clear()
            valid = False
            created = False
            try:
                if name in statements:
                    db.execute(statements[name])
                    created = True
                    result = db.execute(f"SELECT * FROM {name}")
                    actual = result.fetchmany(len(gold)+1)
                    valid = (tuple(col[0] for col in result.description) == COLS[i]
                             and Counter(actual) == Counter(gold)
                             and all(type(value) in (str, int) for row in actual for value in row)
                             and (i == 0 or (name, VIEWS[i-1]) in deps))
            except sqlite3.Error:
                pass
            defined.append(created)
            passed.append(valid)
        return all(defined), passed


def grade_code(text):
    valid, statements = files(text)
    checks = {}
    for i, (case, rows) in enumerate(CHECKS):
        created, passed = check_db(statements, rows)
        valid &= created
        checks[case] = passed[i//3]
    stress = [check_db(statements, generated(seed))[1] for seed in range(20)]
    return dict(format=valid, checks=checks, score=int(valid)+sum(checks.values()),
                random_pass=sum(all(p) for p in stress), random_total=len(stress))
