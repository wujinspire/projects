"""Validate the static BTN/BB ranges, conditional deal weights and flop study."""

import json
import math
from collections import Counter
from itertools import chain, combinations
from pathlib import Path
from statistics import correlation, mean

ROOT = Path(__file__).parent
RANKS = "AKQJT98765432"
DECK = [r + s for r in RANKS for s in "shdc"]


def hand(a: str, b: str) -> str:
    suffix = "" if a[0] == b[0] else "s" if a[1] == b[1] else "o"
    return a[0] + b[0] + suffix


def card_counts() -> tuple[Counter, Counter]:
    """Count legal BTN opens and BB calls containing each subset of up to three cards."""
    html = (ROOT / "ranges.html").read_text()
    rows = json.loads(html.split("const hands = ", 1)[1].split("\nconst roles", 1)[0])
    assert len(rows) == 169
    chart = {h: (btn[0], bb[0]) for h, btn, bb in rows}
    for _, btn, bb in rows:
        for row in (btn, bb):
            assert len(row) == 4 and sum(row[1:]) == 100
    assert {h for h, v in chart.items() if v[1] == 0} == set(
        "AA KK QQ JJ TT AKs AQs AJs AKo AQo KQs A5s A4s KTs T9s 65s 54s".split()
    )
    combos = {pair: chart[hand(*pair)] for pair in combinations(DECK, 2)}
    btn = [pair for pair, (a, _) in combos.items() if a == 0]
    assert len(btn) == 566 and Counter(v[1] for v in combos.values()) == {0: 94, 1: 464, 2: 768}
    actions = [0, 0, 0]
    counts, added = Counter(), Counter()
    for a, b in btn:
        for (c, d), (_, action) in combos.items():
            if a in (c, d) or b in (c, d):
                continue
            actions[action] += 1
            if action == 1:
                cards = sorted((a, b, c, d))
                extra = hand(c, d) in {"A7o", "K9o", "KJo"}
                for k in (1, 2, 3):
                    counts.update(combinations(cards, k))
                    if extra:
                        added.update(combinations(cards, k))
    assert actions == [47_026, 239_156, 407_168]
    return counts, added


def profile(row: dict) -> None:
    assert 0 < row["p"] <= 1
    assert math.isclose(row["btn"]["eq"] + row["bb"]["eq"], 1, abs_tol=2e-6)
    assert math.isclose(row["btn"]["top10"] + row["bb"]["top10"], 0.2, abs_tol=2e-6)
    for side in ("btn", "bb"):
        player = row[side]
        assert 0 <= player["nut"] <= 1 and 0 <= player["e80"] <= 1
        assert 0 <= player["drop"] <= 1 and 0 <= player["abs"] <= 1
        assert len(player["hist"]) == 10 and sum(player["hist"]) == 1000
        assert len(player["move"]) == 5
        assert all(len(b) == 5 and sum(b) in (0, 1000) for b in player["move"])
    for n, bet, fold, call, raise_ in row["history"]:
        assert n >= bet == fold + call + raise_


def validate_tree(data: dict, counts: tuple[Counter, Counter]) -> None:
    boards, groups, leaves = data["boards"], data["groups"], data["leaves"]
    assert (len(boards), len(groups), len(leaves)) == (1755, 13, 49)
    assert sum(d["n"] for d in boards.values()) == math.comb(52, 3)
    assert sorted(chain.from_iterable(g["children"] for g in groups)) == list(range(len(leaves)))
    for b, d in boards.items():
        cards = sorted([b[:2], b[2:4], b[4:]])
        assert len(set(cards)) == 3 and all(card in DECK for card in cards)
        feasible, extra = [
            total + sum(
                (-1) ** k * sum(c[t] for t in combinations(cards, k)) for k in (1, 2, 3)
            )
            for c, total in zip(counts, [239_156, 18_216])
        ]
        t = data["transfer"][b]
        assert abs(t["share"] - extra / feasible) < 1e-8
        assert 0 < t["equity"] < 1 and 0 < t["oldEq"] < 1
        now = (1 - t["share"]) * (1 - t["oldEq"]) + t["share"] * t["equity"]
        assert abs(now - d["bb"]["eq"]) < 1e-6
        expected = [
            sum(a + s not in cards and r + j not in cards and s != j for s in "shdc" for j in "shdc")
            for a, r in ("A7", "K9", "KJ")
        ]
        assert expected == t["counts"]
        p = d["n"] * feasible / (239_156 * math.comb(48, 3))
        assert math.isclose(p, d["p"], abs_tol=5.1e-11)
        assert 0 <= d["group"] < len(leaves)
        profile(d)
    for rows, floor in [(groups, 0.05), (leaves, 0.015)]:
        assert math.isclose(sum(d["p"] for d in rows), 1, abs_tol=1e-8)
        assert sum(d["p"] < floor for d in rows) == 1
        for j, d in enumerate(rows):
            profile(d)
            ids = d.get("children", [j])
            assert boards[d["mid"]]["group"] in ids
            if "parent" in d:
                assert j in groups[d["parent"]]["children"]
            members = [b for b in boards.values() if b["group"] in ids]
            assert sum(m["n"] for m in members) == d["n"]
            assert math.isclose(sum(m["p"] for m in members), d["p"], abs_tol=2e-8)
            for site, hist in enumerate(d["history"]):
                assert [sum(m["history"][site][k] for m in members) for k in range(5)] == hist
    assert data["total"]["history"] == [
        [4295, 2952, 1424, 1168, 360],
        [2344, 1597, 831, 593, 173],
        [6042, 4084, 2052, 1477, 555],
    ]


def validate_solutions(data: dict) -> None:
    for b, row in data["solutions"].items():
        assert b in data["boards"] and 0 <= row["ratio"] <= 0.002
        assert sum(row["mix"]) == 1000 and len(row["response"]) == 4
        assert abs(row["fold"] * row["folded"] - row["loss"]) < 2e-6
        for r in row["response"]:
            assert abs(r["denial"] - r["fold"] * r["equity"]) < 2e-6
            assert abs(r["fold"] + r["call"] + r["raise3"] - 1) < 2e-6



def validate_drills(data: dict) -> None:
    bank = data["training"]
    groups, leaves = data["groups"], data["leaves"]
    assert len(bank) == 87 and len(data["solutions"]) == 357
    assert set(q["rank"] for q in bank) == set(range(1, len(bank) + 1))
    assert len({(q["board"], q["hand"], q["size"]) for q in bank}) == len(bank)
    ranked = sorted(bank, key=lambda q: q["rank"])
    assert [q["score"] for q in ranked] == sorted((q["score"] for q in bank), reverse=True)
    last, largest, seen = "", math.inf, set()
    for q in bank:
        b, h = q["board"], q["hand"]
        assert b in data["solutions"] and leaves[q["group"]]["mid"] == b
        assert len(set([b[:2], b[2:4], b[4:], h[:2], h[2:]])) == 5
        assert 0 <= q["size"] <= 4
        assert 2 <= q["repeat"] <= 4 and q["source"] >= 8
        assert 0 < q["count"] <= q["all"]
        assert len(q["ev"]) == len(q["mix"]) == (3 if q["size"] else 5)
        assert math.isclose(sum(q["mix"]), 1, abs_tol=3e-6)
        assert math.isclose(sum(q["prior"]), 1, abs_tol=3e-6)
        assert q["best"] in q["accept"] and q["mistake"] not in q["accept"]
        assert q["ev"][q["best"]] == max(q["ev"])
        assert q["ev"][q["best"]] - q["ev"][q["mistake"]] >= 0.079999
        assert sum(q["mix"][i] for i in q["accept"]) >= 0.94999
        assert q["mix"][q["mistake"]] <= 0.050001
        assert q["branch"] >= 0.019999
        detail = q["detail"]
        if q["size"]:
            assert 0 <= detail["initial"] <= 1
        else:
            assert detail["price"] == (q["mistake"] or q["best"])
            assert len(detail["replies"]) == len(detail["conditional"]) == 3
            assert math.isclose(sum(detail["replies"]), 1, abs_tol=2e-6)
            assert all(0 <= v <= 1 for v in detail["replies"] + detail["conditional"])
            equity = sum(p * v for p, v in zip(detail["replies"], detail["conditional"]))
            assert math.isclose(equity, q["equity"], abs_tol=5e-6)
        for i, value in enumerate(q["ev"]):
            loss = max(q["ev"]) - value
            if i in q["accept"]:
                assert loss <= q["tol"] + 2e-6
            else:
                assert loss >= q["tol"] - 2e-6
        assert q["opportunity"] > 0 and q["loss"] > 0
        assert math.isclose(q["opportunity"] * q["loss"], q["score"], abs_tol=2e-5)
        assert q["scoreLow"] <= q["score"] <= q["scoreHigh"]
        if last != b:
            assert b not in seen and q["score"] <= largest
            last, largest = b, q["score"]
            seen.add(b)
        else:
            assert q["score"] <= largest
    for group in groups + leaves:
        stats = group["sample"]
        assert stats["n"] >= 5 and sum(stats["mix"]) == 1000
        assert 0 <= stats["lo"] <= stats["bet"] + 1e-6
        assert stats["bet"] <= stats["hi"] + 1e-6 <= 1.000001
        assert math.isclose(stats["fold"] * stats["folded"], stats["denial"], abs_tol=2e-6)
        assert math.isclose(sum(r["freq"] for r in stats["response"]), stats["bet"], abs_tol=3e-6)
        for r in stats["response"]:
            assert math.isclose(r["fold"] * r["equity"], r["denial"], abs_tol=2e-6)
    assert sum(group["sample"]["n"] for group in leaves) == 257
    for key, board in data["boards"].items():
        if "neighbors" in board:
            assert len(set(board["neighbors"])) == len(board["neighbors"]) == 5
            assert key not in board["neighbors"] and set(board["neighbors"]) <= data["solutions"].keys()
        if key not in data["solutions"]:
            assert "neighbors" in board
            assert board["nearest"] in data["solutions"]
            assert board["group"] == data["boards"][board["nearest"]]["group"]


def validate_controls(data: dict) -> None:
    paired = data["paired"]
    mids = {t["mid"] for t in data["leaves"] + data["groups"]}
    assert set(paired) == mids | {"Js6h4s", "QsQh6d"}
    for b, item in paired.items():
        assert b in data["solutions"]
        assert abs(item["oldEq"] - data["transfer"][b]["oldEq"]) < 1e-6
        assert 0 <= item["oldBet"] <= 1 and math.isfinite(item["ev"])
    assert len(paired) == 63
    questions = sorted(data["training"], key=lambda t: t["rank"])
    assert len(questions) == len(data["stability"])
    for q, t in zip(questions, data["stability"]):
        assert all(q[k] == t[k] for k in ["rank", "board", "hand", "size"])
        if t["state"] == "preflop":
            h = t["hand"]
            assert q["size"] and h[0] + h[2] in {"KJ", "K9", "A7"} and h[1] != h[3]
            continue
        if t["state"] == "rare":
            assert q["size"]
            continue
        assert t["state"] == "checked" and t["branch"] >= 0.019999
        assert abs(sum(t["mix"]) - 1) < 1.e-6 and t["best"] in t["good"]
        assert t["bestWithin"] == (q["best"] in t["good"])
        assert t["habitWithin"] == (q["mistake"] in t["good"])
        assert set(t["common"]) == set(q["accept"]) & set(t["good"])
        for key, pos in [("oldCostHabit", q["mistake"]), ("oldCostBest", q["best"])]:
            assert abs(max(t["ev"]) - t["ev"][pos] - t[key]) < 2.e-6
        assert abs(max(q["ev"]) - q["ev"][q["mistake"]] - t["newCostHabit"]) < 2.e-6
    audit = data["confirm"]
    assert len(set(audit["test"])) == len(audit["test"]) == 98
    assert set(audit["test"]) <= data["solutions"].keys()
    leaves = Counter(data["boards"][b]["group"] for b in audit["test"])
    assert leaves == Counter({i: 2 for i in range(49)})
    known = data["solutions"].keys() - set(audit["test"])
    assert math.isclose(1 - sum(data["boards"][b]["p"] for b in known),
                        audit["mass"], abs_tol=2e-8)
    assert all(g["mid"] in known for g in data["leaves"] + data["groups"])
    fitted = known - {"Js6h4s", "QsQh6d"}
    for b, detail in data["boards"].items():
        if b not in fitted:
            assert set(detail["neighbors"]) <= fitted
        else:
            assert "neighbors" not in detail
    assert len(data["training"]) == len(audit["repeats"])
    ordered = sorted(data["training"], key=lambda q: q["rank"])
    for q, check in zip(ordered, audit["repeats"]):
        assert check["rank"] == q["rank"] and q["board"] in known
        records = check["matched"]
        assert len({r["flop"] for r in records}) == len(records) == 2
        assert check["times"] == sum(r["count"] > 0 for r in records)
        for record in records:
            b = record["flop"]
            assert b in audit["test"] and data["boards"][b]["group"] == q["group"]
            h = record["hand"]
            assert bool(record["count"]) == bool(h)
            assert record["bb"] >= 0
            if h:
                assert len(set([b[:2], b[2:4], b[4:], h[:2], h[2:]])) == 5
    for values in [data["cv"], audit["metrics"]]:
        for method in ["overall", "seed", "parent", "leaf", "nearest5"]:
            assert len(values[method]) == 4 and all(0 <= x <= 1 for x in values[method])


def validate_changes(data: dict) -> None:
    exposed = data["transfer"]
    assert exposed.keys() == data["boards"].keys()
    kings = {b for b in exposed if "K" in b}
    missed = {b for b in exposed if not set(b[::2]) & set("AKJ97")}
    assert len(kings) == 379 and len(missed) == 400
    assert all(exposed[b]["oldEq"] > data["boards"][b]["btn"]["eq"] for b in kings)
    assert sum(exposed[b]["oldEq"] < data["boards"][b]["btn"]["eq"] for b in missed) == 386
    for bucket, frequency, delta in [(kings, 21.2, 1.20), (missed, 23.7, -.59)]:
        total = sum(data["boards"][b]["p"] for b in bucket)
        shift = sum(
            data["boards"][b]["p"] * (exposed[b]["oldEq"] - data["boards"][b]["btn"]["eq"])
            for b in bucket
        )
        assert round(100 * total, 1) == frequency and round(100 * shift / total, 2) == delta
    cross = data["cross"]["boards"]
    tests = set(data["confirm"]["test"])
    assert cross.keys() == tests and not tests & data["paired"].keys()
    for v in list(cross.values()) + list(data["paired"].values()):
        assert len(v["oldMix"]) == 5 and min(v["oldMix"]) >= 0
        assert abs(sum(v["oldMix"]) - 1) < 1e-7
        assert abs(sum(v["oldMix"][1:]) - v["oldBet"]) < 1e-7
    for b, alt in cross.items():
        assert abs(alt["oldEq"] - exposed[b]["oldEq"]) < 1.e-6
        group = data["boards"][b]["group"]
        residual = sum(
            row["p"] for name, row in data["boards"].items()
            if row["group"] == group and (name in tests or name not in data["solutions"])
        )
        assert abs(2 * alt["weight"] - residual) < 1e-8
    buckets = {
        "K": tests & kings,
        "noHit": tests & missed,
        "other": tests - kings - missed,
        "all": tests,
    }
    assert [len(v) for v in buckets.values()] == [18, 28, 52, 98]
    for name, items in buckets.items():
        record = data["cross"]["metrics"][name]
        weights = {b: cross[b]["weight"] for b in items}
        total = sum(weights.values())
        assert len(items) == record["n"] and abs(total - record["mass"]) < 1e-8
        old = {b: cross[b]["oldBet"] for b in items}
        new = {b: data["solutions"][b]["bet"] for b in items}
        change = {b: new[b] - old[b] for b in items}
        for k, values in [("oldBet", old), ("newBet", new), ("change", change)]:
            avg = sum(weights[b] * value for b, value in values.items()) / total
            assert abs(avg - record[k]) < 1e-6
        assert abs(record["sizes"][0] + record["change"]) < 1.e-6
        for i, value in enumerate(record["sizes"][1:]):
            observed = sum(
                weights[b] * (data["solutions"][b]["response"][i]["freq"] - cross[b]["oldMix"][i+1])
                for b in items
            )
            assert abs(observed / total - value) < 1.e-6
        assert record["lower"] == sum(d < 0 for d in change.values())
        assert record["higher"] == sum(d > 0 for d in change.values())
        assert record["lower5"] == sum(d <= -.05 for d in change.values())
        assert record["higher5"] == sum(d >= .05 for d in change.values())
    checks = data["refined"]
    selected = {t["board"] for t in checks.values()}
    assert len(selected) == 15 and len(checks) == 29
    assert selected == {b for b, row in data["paired"].items() if "recheck" in row}
    for b in selected:
        info = data["paired"][b]["recheck"]
        assert 0 <= info["old"] <= 1 and 0 <= info["new"] <= 1
        assert 0 < info["gap"] <= 0.00015
    for q in data["training"]:
        if q["board"] not in selected:
            assert q["rank"] > 10
            continue
        control = checks[str(q["rank"])]
        assert control["hand"] == q["hand"] and control["board"] == q["board"]
        assert control["new"]["original_loss"] < .001
        assert control["new"]["habit_loss"] >= .08
        for v in (control["new"], control["old"]):
            ev = v["ev"]
            assert len(ev) == len(q["ev"]) and max(ev) == ev[v["best"]]
            assert abs(v["original_loss"] - (max(ev) - ev[q["best"]])) < 1e-6
            assert abs(v["habit_loss"] - (max(ev) - ev[q["mistake"]])) < 1e-6
            assert v["accepted"] == [i for i, x in enumerate(ev) if x >= max(ev) - .05]


def validate_order(data: dict) -> None:
    def midranks(values: list[float]) -> list[float]:
        return [sum(t > v for t in values) + (values.count(v) + 1) / 2 for v in values]

    audit = data["confirm"]
    items = sorted(data["training"], key=lambda q: q["rank"])
    cases = audit["repeats"]
    scores = [sum(x["bb"] for x in t["matched"]) / audit["mass"] for t in cases]
    rank = midranks(scores)
    for key in ("score", "opportunity", "loss"):
        stats = data["values"][key]
        measure = midranks([q[key] for q in items])
        top = sorted(range(len(items)), key=measure.__getitem__)[:10]
        assert stats["overlap"] == sum(rank[i] <= 10 for i in top)
        assert stats["twice"] == sum(cases[i]["times"] == 2 for i in top)
        assert abs(stats["mean"] - mean(scores[i] for i in top)) < 1e-8
        assert abs(stats["corr"] - correlation(rank, measure)) < 1e-8


if __name__ == "__main__":
    payload = json.loads((ROOT / "flop-data.js").read_text().removeprefix("const STUDY = "))
    validate_tree(payload, card_counts())
    validate_solutions(payload)
    validate_drills(payload)
    validate_controls(payload)
    validate_changes(payload)
    validate_order(payload)
    print(
        "1,755 boards, 13 families, 49 groups,",
        len(payload["solutions"]), "solves,",
        len(payload["training"]), "drills,",
        len(payload["paired"]) + len(payload["cross"]["boards"]), "paired checks,",
        len(payload["refined"]), "precision checks",
    )
