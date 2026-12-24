"""Offline experiments for the October 2024 PHH archive (Zenodo 13997158)."""

import sys
import tomllib
from collections import Counter
from itertools import combinations
from zipfile import ZipFile

import numpy as np
import pandas as pd
from treys import Card, Evaluator


def texture(flop: str) -> str:
    low, mid, high = sorted("23456789TJQKA".index(rank) + 2 for rank in flop[::2])
    if low == mid or mid == high:
        return "paired"
    straight_possible = high - low <= 4 or (high == 14 and mid <= 5)
    if straight_possible and len(set(flop[1::2])) == 2:
        return "connected_two_tone"
    return "other"


def suit_class(flop: str) -> tuple[str, ...]:
    groups: dict[str, list[str]] = {}
    for rank, suit in zip(flop[::2], flop[1::2]):
        groups.setdefault(suit, []).append(rank)
    return tuple(sorted("".join(sorted(ranks)) for ranks in groups.values()))


def opportunity(hand: dict) -> dict | None:
    """Keep one open, a BB call and a check to the opener in a standard NL50 pot."""
    n = len(hand["players"])
    if n < 3 or "hand" not in hand or any(hand["antes"]) or hand["variant"] != "NT":
        return None
    if hand["blinds_or_straddles"] != [0.25, 0.5] + [0] * (n - 2):
        return None

    actions = hand["actions"][n:]
    pre = actions[:n]
    raises = [a for a in pre if " cbr " in a]
    if len(raises) != 1:
        return None
    player, _, amount = raises[0].split()
    seat = int(player[1:])
    order = list(range(3, n + 1)) + [1]
    expected = [raises[0] if i == seat else f"p{i} f" for i in order] + ["p2 cc"]
    if seat < 3 or pre != expected or not actions[n].startswith("d db "):
        return None
    stacks = hand["starting_stacks"]
    effective = min(stacks[seat - 1], stacks[1]) / 0.5
    if not 50 <= effective <= 200 or not 2 <= float(amount) / 0.5 <= 4:
        return None
    if actions[n + 1] != "p2 cc":
        return None

    flop = actions[n].split()[-1]
    move = actions[n + 2].split()
    assert move[0] == player
    if move[1] not in {"cc", "cbr"}:
        return None
    bet = move[1] == "cbr"
    pot = 2 * float(amount) + 0.25
    if bet:
        assert actions[n + 3].startswith("p2 ")
    return {
        "hand": hand["hand"],
        "opener": hand["players"][seat - 1],
        "bb": hand["players"][1],
        "position": ("BTN", "CO", "earlier")[min(n - seat, 2)],
        "texture": texture(flop),
        "flop_class": suit_class(flop),
        "cbet": int(bet),
        "size": float(move[2]) / pot if bet else None,
        "fold": int(actions[n + 3] == "p2 f") if bet else None,
    }


def read_site(archive: ZipFile, site: str) -> pd.DataFrame:
    rows: list[dict] = []
    total = 0
    for name in archive.namelist():
        if not name.startswith(f"data/handhq/{site}-") or "_50NLH_" not in name:
            continue
        if not name.endswith(".phhs"):
            continue
        records = archive.read(name).decode().strip().split("\n\n")
        total += len(records)
        for record in records:
            # Skip irrelevant records before parsing the archive's TOML tables.
            if "'p1 f', 'p2 cc', 'd db " not in record:
                continue
            pre = record.split("d db", 1)[0]
            if pre.count(" cbr ") != 1 or pre.count(" cc'") != 1:
                continue
            (hand,) = tomllib.loads(record).values()
            if row := opportunity(hand):
                rows.append(row)
    data = pd.DataFrame(rows)
    assert data.hand.is_unique
    print(f"\n{site} NL50: {total:,} records, {len(data):,} opportunities")
    return data


def fold_gap(bets: pd.DataFrame) -> str:
    """Resample BB identities, keeping each player's observations on both textures together."""
    cells = bets.groupby(["bb", "texture"]).fold.agg(["sum", "size"]).unstack(fill_value=0)
    counts = cells.to_numpy()
    assert list(cells.columns.levels[1]) == ["connected_two_tone", "paired"]
    rng = np.random.default_rng(42)
    draws = rng.integers(len(counts), size=(2000, len(counts)))
    wet, paired, n_wet, n_paired = (column[draws].sum(axis=1) for column in counts.T)
    low, high = np.quantile(paired / n_paired - wet / n_wet, [0.025, 0.975])
    return f"95% BB cluster bootstrap: [{low:.1%}, {high:.1%}]"


def report(data: pd.DataFrame) -> None:
    btn = data[data.position == "BTN"]
    print(f"BTN: {len(btn)} decisions, {btn.cbet.sum()} bets, {btn.flop_class.nunique()} flops")
    print(data.groupby("texture").agg({"cbet": ["size", "sum", "mean"], "fold": ["sum", "mean"]}))
    bets = data[(data.texture != "other") & (data.cbet == 1)]
    for label, sample in [("all", bets), ("60-75%", bets[bets["size"].between(0.6, 0.75)])]:
        print(label, fold_gap(sample))
        print(sample.groupby("texture").fold.agg(["size", "sum", "mean"]))
    print(bets.groupby(["position", "texture"]).fold.mean().unstack())


def cards(text: str) -> list[int]:
    return [Card.new(text[i:i + 2]) for i in range(0, len(text), 2)]


def river_audit(archive: ZipFile) -> None:
    """Compare the first river bettor's hand to the defender's actual hand, including folds."""
    evaluator = Evaluator()
    counts: Counter = Counter()
    for name in archive.namelist():
        if not name.startswith("data/pluribus/") or not name.endswith(".phh"):
            continue
        actions = tomllib.loads(archive.read(name).decode())["actions"]
        holes = {a.split()[2]: cards(a.split()[3]) for a in actions if a.startswith("d dh ")}
        assert len(holes) == 6
        counts["hands"] += 1
        deals = [i for i, a in enumerate(actions) if a.startswith("d db ")]
        if len(deals) != 3 or sum(a.endswith(" f") for a in actions[:deals[2]]) != 4:
            continue
        river = actions[deals[2] + 1:]
        first = next((i for i, a in enumerate(river) if " cbr " in a), None)
        if first is None:
            continue
        board = cards("".join(actions[i].split()[2] for i in deals))
        bettor = river[first].split()[0]
        defender, response = river[first + 1].split()[:2]
        left, right = (evaluator.evaluate(board, holes[p]) for p in (bettor, defender))
        status = "showdown" if any(" sm" in a for a in river) else "hidden"
        for group in ("all", status, response):
            counts[group] += 1
            counts[group, "behind"] += int(left > right)
            counts[group, "tie"] += int(left == right)
            counts[group, "high_card"] += int(evaluator.get_rank_class(left) == 9)
    print(f"\nPluribus: {counts['hands']:,} hands")
    for group in ("all", "showdown", "hidden", "f", "cc", "cbr"):
        print(group, counts[group], {k: counts[group, k] for k in ("behind", "tie", "high_card")})


def blocker_game() -> None:
    """Compute EV(call) per pot versus a locked pot-sized river betting range."""
    board = cards("AsKs7d2c3h")
    sets: list[tuple[int, int]] = []
    for rank in "723":
        deck = [Card.new(rank + suit) for suit in "cdhs"]
        sets.extend(combinations([c for c in deck if c not in board], 2))
    draws = list(combinations(cards("QsJsTs9s"), 2))
    evaluator = Evaluator()
    for hero in ("AhQd", "AhQs"):
        hole = cards(hero)
        available = [p for p in draws if not set(p).intersection(hole)]
        rank = evaluator.evaluate(board, hole)
        assert len(sets) == 9 and all(evaluator.evaluate(board, list(p)) < rank for p in sets)
        assert all(evaluator.evaluate(board, list(p)) > rank for p in available)
        for frequency in (0, 0.5, 1):
            mass = sum(frequency if Card.new("Qs") in p else 1 for p in available)
            equity = mass / (len(sets) + mass)
            print(f"{hero} Qs bluff={frequency:.0%} equity={equity:.1%} EV/P={3*equity-1:+.3f}")


if __name__ == "__main__":
    with ZipFile(sys.argv[1]) as source:
        for room in ("FTP", "ABS"):
            report(read_site(source, room))
        river_audit(source)
    blocker_game()
