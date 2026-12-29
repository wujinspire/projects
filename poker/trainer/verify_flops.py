"""Validate the static BTN/BB ranges, conditional deal weights and flop study."""

import json
import math
from collections import Counter
from itertools import chain, combinations
from pathlib import Path

ROOT = Path(__file__).parent
RANKS = "AKQJT98765432"
DECK = [r + s for r in RANKS for s in "shdc"]


def hand(a: str, b: str) -> str:
    suffix = "" if a[0] == b[0] else "s" if a[1] == b[1] else "o"
    return a[0] + b[0] + suffix


def card_counts() -> Counter:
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
    counts = Counter()
    for a, b in btn:
        for (c, d), (_, action) in combos.items():
            if a in (c, d) or b in (c, d):
                continue
            actions[action] += 1
            if action == 1:
                cards = sorted((a, b, c, d))
                for k in (1, 2, 3):
                    counts.update(combinations(cards, k))
    assert actions == [47_026, 239_156, 407_168]
    return counts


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


def validate_tree(data: dict, counts: Counter) -> None:
    boards, groups, leaves = data["boards"], data["groups"], data["leaves"]
    assert (len(boards), len(groups), len(leaves)) == (1755, 13, 49)
    assert sum(d["n"] for d in boards.values()) == math.comb(52, 3)
    assert sorted(chain.from_iterable(g["children"] for g in groups)) == list(range(len(leaves)))
    for b, d in boards.items():
        cards = sorted([b[:2], b[2:4], b[4:]])
        assert len(set(cards)) == 3 and all(card in DECK for card in cards)
        feasible = 239_156 + sum(
            (-1) ** k * sum(counts[t] for t in combinations(cards, k)) for k in (1, 2, 3)
        )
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


if __name__ == "__main__":
    payload = json.loads((ROOT / "flop-data.js").read_text().removeprefix("const STUDY = "))
    validate_tree(payload, card_counts())
    validate_solutions(payload)
    print("1,755 boards, 13 families, 49 groups,", len(payload["solutions"]), "verified solves")
