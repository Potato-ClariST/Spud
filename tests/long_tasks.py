"""Held-out 64K+ composition tasks. Never feed these to the optimizer."""
import random

TASKS = ("story", "math", "code")
LIMIT = 16384
SITES = "Harbour Quarry Quarryside Ridge Estuary Meadow Headland Channel Peninsula Valley Foothill Island Market Bluff Lagoon".split()
NAMES = "Yan Mo Sam Joey Kai Frances Pat Lynn Mei Ming Bao Angus Bonnie Siu Ha Nina Yat Lee Kei".split()


def distribute(records, inserts):
    # Inserts span the archive, including its interior. Nothing is repeated at the end.
    for pos, item in reversed(inserts):
        records.insert(len(records) * pos // 100, item)
    return "\n\n".join(records)


STORY = """你為香港文學雜誌寫短篇小說。以下係跨島口述歷史檔案，只有標明【渡尾正史】嘅五份記錄屬於今次主角。請將五份記錄嘅事實自然織入同一場戲，唔好列出檔案或複述訪問。
用香港繁體中文，以阿澄第一人稱寫渡輪最後一班船，450 至 700 個漢字，無標題。寫出一個有代價嘅決定，用聲音推進轉折，讓開頭一件物件喺結尾有另一重意義。唔可以靠夢境、鬼魂或旁白講道理。最後一句必須係「我鬆開了手。」。只交小說。"""

MATH = """You are auditing one island logistics contract. Use ONLY the five signed AMBER clauses spread across the archive. The numbered quotations belong to other contracts, even if similar. Both nonnegative lot counts must be integers. Find the unique cheapest feasible plan in the normal case and again after the contingency. In both cases give counts, actual cost including adjustments, and the cost increase. Prove optimality (including uniqueness) briefly with checkable bounds or a complete small table, not an assertion that a program ran.
Start your answer with one compact JSON line in exactly this form using integers:
{"normal":[x,y,cost],"contingency":[x,y,cost],"increase":number}
Then explain in Traditional Chinese. No code needed."""

CODE = """Patch a SQLite 3 project. The repository snapshot is concatenated in path-labelled sections. Only billing/ files are in scope. Read its base schema and contracts spread through this snapshot. Implement the three missing dependent views. Deliver exactly three fenced sql blocks in dependency order. The first line INSIDE each block must be a SQL comment -- billing/<filename>.sql with its path. Each file must contain exactly one CREATE VIEW name AS SELECT ...; (WITH allowed after AS). Use the specified column names, no other statements, no prose. Tests run each file against SQLite with the schema shown and compare unordered rows including multiplicity."""


def story():
    rng = random.Random(7119)
    notes = []
    for i in range(1200):
        place = rng.choice(SITES) + " " + rng.choice(["Point", "Bay", "Pier", "Wharf", "Beach", "Ferry"])
        job = rng.choice(["dockhand", "ticket clerk", "boat builder", "mechanic", "vendor", "baker", "nurse", "teacher"])
        item = rng.choice(["a folding stool", "a yellow raincoat", "an old newspaper", "a roll of string",
                           "a chipped bowl", "a red kite", "a notebook", "a canvas bag", "a brass whistle"])
        sound = rng.choice(["ice falling into buckets", "the market bell", "a radio forecast", "ropes hitting the mast",
                            "trolley wheels", "the first thunder", "children rehearsing", "the rush of the tide"])
        event = rng.choice(["a broken ticket machine", "the day of the flood", "a bus strike", "a change of timetable",
                            "a wedding", "a fishing competition", "the last school trip", "the new seawall"])
        detail = rng.choice(["The photograph is in a family album.", "The tape stops before the reply.",
                             "The speaker disputes the date.", "A second witness remembers it differently."])
        notes.append(f"Oral archive {i+1:04d} / {place}, {rng.randint(1955, 2018)}. "
                     f"{rng.choice(NAMES)}, a {job}, remembers {event}. "
                     f"“I was holding {item} when I heard {sound}. "
                     f"We waited until {rng.choice(['dawn', 'low tide', 'noon', 'dusk'])} before going home.” {detail}")
    return STORY + "\n\n" + distribute(notes, [
        (5, "【渡尾正史】職員卡：阿澄係船上輪機員，左耳已經完全失聰。"),
        (23, "【渡尾正史】阿澄一直將一枚穿窿嘅舊船飛縫喺衫袖裏面，係細佬送嘅。"),
        (46, "【渡尾正史】兄弟反目嘅原因：阿澄擅自賣咗兩人合資嘅艇。細佬仍然在生。"),
        (69, "【渡尾正史】以前細佬敲喉管，兩短一長，意思係「等埋我」。"),
        (94, "【渡尾正史】渡輪會喺天光前拖去拆，阿澄獲准帶走嘅只得船上嗰個壞指南針。"),
    ]) + "\n\n以上係檔案全文。\n" + STORY


def math():
    rng = random.Random(8291)
    notes = []
    for i in range(1100):
        name = rng.choice(["BLUE", "RUBY", "GOLD", "GREEN", "SILVER", "OCHRE", "TEAL"])
        status = rng.choice(["cancelled", "renewed", "under review", "draft", "expired"])
        owner = rng.choice(NAMES)
        a, b, c, d, price, fee, lots = (rng.randrange(n, 3*n) for n in (2, 3, 2, 4, 56, 10, 12))
        notes.append(f"Quotation {name}-{1000+i}, {rng.choice(SITES)} terminal ({status}). "
                     f"{owner} proposes loads of {a} crates with {b} drums or {c} crates with {d} drums. "
                     f"Rate per lot is {price} credits with a handling charge of {fee} credits. "
                     f"Reserve up to {lots} lots pending a call from {rng.choice(NAMES)}.")
    return MATH + "\n\n" + distribute(notes, [
        (4, "SIGNED AMBER 1 / x counts standard lots. Each delivers 7 crates and 3 drums for 83 credits."),
        (27, "SIGNED AMBER 2 / y counts express lots. Each delivers 2 crates and 8 drums for 94 credits."),
        (52, "SIGNED AMBER 3 / Deliver at least 137 crates AND at least 126 drums. At most 34 total lots."),
        (73, "SIGNED AMBER 4 / Pay a single additional 65 credits if y is positive. Subtract a single rebate of 120 credits if x is at least 19. No other adjustments."),
        (96, "SIGNED AMBER 5 / The contingency adds only one restriction: at most 16 standard lots. All other rules, including demands and prices, are unchanged."),
    ]) + "\n\nEnd of archive.\n" + MATH


def code():
    rng = random.Random(2321)
    files = []
    for i in range(690):
        name = f"{rng.choice(['parcel', 'route', 'fleet', 'admission', 'event', 'label', 'shift'])}_{i:03d}"
        key = rng.choice(["zone", "depot", "team", "region", "station", "unit"])
        flag = rng.choice(["posted", "queued", "valid", "active", "archived", "draft"])
        col = rng.choice(["height", "width", "items", "duration", "capacity", "distance"])
        limit = rng.randrange(1, 400)
        files.append(f"-- reports/{name}.sql\n-- Maintainer {rng.choice(NAMES)} / {rng.choice(SITES)}\n"
                     f"CREATE VIEW report_{name} AS\nSELECT {key}_id, COUNT(*) AS n, "
                     f"{rng.choice(['MIN', 'SUM', 'MAX', 'AVG'])}({col}) AS value\nFROM log_{name}\n"
                     f"WHERE state = '{flag}' AND {col} >= {limit}\nGROUP BY {key}_id "
                     f"HAVING COUNT(*) >= {rng.randrange(1, 20)};\n"
                     f"-- tests/{name}.sql\nSELECT COUNT(*) FROM report_{name} WHERE n < 1; -- expect 0")
    return CODE + "\n\n" + distribute(files, [
        (3, """-- billing/schema.sql
CREATE TABLE accounts(id INTEGER PRIMARY KEY, active INTEGER NOT NULL);
CREATE TABLE orders(id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL, cents INTEGER NOT NULL);
CREATE TABLE events(id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL, stamp INTEGER NOT NULL, state TEXT NOT NULL);
CREATE TABLE refunds(id INTEGER PRIMARY KEY, order_id INTEGER NOT NULL, cents INTEGER NOT NULL, approved INTEGER NOT NULL);
-- Flags are 0 or 1. All cents are nonnegative integers. All references exist."""),
        (21, """-- billing/01_latest.sql
-- TODO view latest_event(order_id, state): one row per order WITH events.
-- Greatest stamp wins, tie broken by greatest event id, independent of state."""),
        (48, """-- billing/02_net.sql
-- TODO view net_order(order_id, account_id, net_cents): join orders to latest_event.
-- Include only orders whose latest state is exactly 'paid'. Include inactive accounts here too.
-- Net is order cents less the sum of ALL approved refunds for that order, floored at zero per order.
-- Keep orders with no refund or zero net. Different refunds may have equal amounts."""),
        (71, """-- billing/03_summary.sql
-- TODO view account_summary(account_id, paid_count, net_cents): use net_order.
-- Exactly one row per ACTIVE account, including accounts with no paid orders.
-- Count paid orders, including fully refunded ones. Sum the net cents. Both empty totals must be integer 0."""),
        (92, """-- billing/README.md
Consumers rely on exact view and column names. Integer money only. Use the view from the previous file, not a duplicate computation. Fixtures can contain many events and refunds per order."""),
    ]) + "\n\nEnd of snapshot.\n" + CODE


def request(name):
    prompt = {"story": story, "math": math, "code": code, "warm": lambda: "Return only the number four."}[name]()
    return dict(model="spud", temperature=0.7, top_p=0.9, top_k=20, seed=42, reasoning_effort="low",
                max_tokens=256 if name == "warm" else LIMIT, stream=True,
                stream_options=dict(include_usage=True, include_timings=True, live_timings=True),
                messages=[dict(role="user", content=prompt)])
