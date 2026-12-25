"""Check the embedded training scores, optionally replaying both public NL50 samples."""

import json
import math
import re
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile

SITES = ("FTP", "ABS")
POST = {"R:II:IR", "F::IC", "T:O:IC", "R:IX:OC", "R:XX:IR", "R:XX:OC"}
TURN = {"T:X:IR", "T:I:IR"}
PLAYER_HANDS = (3_016_723, 2_116_823)


def hands(archive: ZipFile, site: str) -> Iterator[dict]:
    """Deduplicate within each room and require standard 3–9 handed NL50 blinds."""
    seen: set[int] = set()
    for name in archive.namelist():
        if not name.startswith(f"data/handhq/{site}-") or "_50NLH_" not in name:
            continue
        if not name.endswith(".phhs"):
            continue
        for record in archive.read(name).decode().strip().split("\n\n"):
            (hand,) = tomllib.loads(record).values()
            if "hand" not in hand or hand["hand"] in seen:
                continue
            seen.add(hand["hand"])
            n = len(hand["players"])
            if not 3 <= n <= 9 or hand["variant"] != "NT" or any(hand["antes"]):
                continue
            if hand["blinds_or_straddles"] == [0.25, 0.50] + [0] * (n - 2):
                yield hand


def position(player: int, n: int) -> str:
    if player <= 2:
        return "SB" if player == 1 else "BB"
    return ("BTN", "CO", "HJ", "EP")[min(n - player, 3)]


def streets(hand: dict) -> Iterator[tuple]:
    """Replay HU single-raised pots until the first postflop raise or fold."""
    n = len(hand["players"])
    actions = hand["actions"][n:]
    if len(actions) <= n or not actions[n].startswith("d db "):
        return
    live = [a.split() for a in actions[:n] if not a.endswith(" f")]
    if len(live) != 2 or live[0][1] != "cbr" or live[1][1] != "cc":
        return
    opener, caller = (int(a[0][1:]) for a in live)
    opened = 2 * float(live[0][2])
    stacks = hand["starting_stacks"]
    effective = 2 * min(stacks[opener - 1], stacks[caller - 1])
    if not 2 <= opened <= 4 or not 50 <= effective <= 200:
        return
    oop, ip = sorted((opener, caller))
    positions = position(opener, n), position(caller, n)
    pot = 2 * opened + (0.5 if oop != 1 else 0) + (1 if 2 not in (oop, ip) else 0)
    left = effective - opened
    board = line = ""
    i = n
    for street in "FTR":
        if left <= 0 or i >= len(actions) or not actions[i].startswith("d db "):
            return
        board += actions[i][5:]
        i += 1
        code = "X"
        for seat, other in ((oop, ip), (ip, oop)):
            if i >= len(actions):
                return
            a = actions[i].split()
            i += 1
            if a[0] != f"p{seat}" or a[1] not in ("cc", "cbr"):
                return
            role = ("O" if seat == oop else "I") + ("R" if seat == opener else "C")
            tag = f"{street}:{line}:{role}"
            if a[1] == "cc":
                yield (*positions, tag, board, None, "", None)
                continue
            amount = 2 * float(a[2])
            if i >= len(actions):
                return
            response = actions[i].split()
            i += 1
            if response[0] != f"p{other}" or response[1] not in ("cc", "cbr", "f"):
                return
            min_raise = None
            if (
                tag == "F::IR"
                and response[1] == "cbr"
                and float(response[2]) == 2 * float(a[2])
                and i < len(actions)
            ):
                min_raise = actions[i].split()[1]
            yield (*positions, tag, board, amount / pot, response[1], min_raise)
            if response[1] != "cc":
                return
            code = role[0]
            pot += 2 * amount
            left -= amount
            break
        line += code


def other_turn(board: str) -> bool:
    ranks = ["23456789TJQKA".index(r) for r in board[::2]]
    return (
        ranks[-1] < max(ranks[:3])
        and ranks[-1] not in ranks[:3]
        and board[1:6:2].count(board[-1]) < 2
    )


def prior_actions(
    hand: dict,
    daily: dict,
    steals: list,
) -> None:
    """Save day-level histories and the opportunities to open first in to exactly 3 BB."""
    names = hand["players"]
    n = len(names)
    day = hand["day"]
    stacks = hand["starting_stacks"]
    first = [a.split() for a in hand["actions"][n:2 * n]]
    order = [*range(2, n), 0, 1]
    # A big-blind walk ends after n-1 decisions, sometimes followed by a show.
    walk = len(first) >= n - 1 and all(a[1] == "f" for a in first[:n - 1])
    if walk:
        first = first[:n - 1]
        daily[names[1], day]
    if len(first) != n - int(walk):
        return
    if any(move[0] != f"p{seat + 1}" for seat, move in zip(order, first)):
        return
    raised = active = False
    for i, (player, move) in enumerate(zip(order, first)):
        if not active and player in (n - 1, 0):
            blinds = (0, 1) if player == n - 1 else (1,)
            if all(25 <= min(stacks[player], stacks[b]) <= 100 for b in blinds):
                opened = move[1] == "cbr" and float(move[2]) == 1.5
                folded = all(a[1] == "f" for a in first[i + 1:])
                steals.append((tuple(names[b] for b in blinds), day, opened, folded))
        stats = daily[names[player], day]
        stats[0] += 1
        stats[1] += move[1] == "cbr" or (move[1] == "cc" and (player != 1 or raised))
        active |= move[1] != "f"
        raised |= move[1] == "cbr"


def summarize(
    archive: ZipFile,
    site: str,
    filters: dict,
) -> dict:
    """Count opportunities N, supported actions n and immediate folds f."""
    counts: dict = defaultdict(lambda: {"N": 0, "n": 0, "f": 0})
    daily: dict = defaultdict(lambda: [0, 0])
    steals: list = []
    records = seats = 0

    def count(key: str, used: bool, folded: bool) -> None:
        counts[key]["N"] += 1
        counts[key]["n"] += int(used)
        counts[key]["f"] += int(used and folded)

    for hand in hands(archive, site):
        records += 1
        seats += len(hand["players"])
        prior_actions(hand, daily, steals)
        for opener, caller, tag, board, size, reply, min_raise in streets(hand):
            for key, texture, lo, hi in filters.get((opener + "v" + caller, tag), []):
                if lo is not None and (size is None or not lo <= size <= hi):
                    continue
                if matches(board, texture):
                    counts[key]["N"] += 1
            medium = size is not None and 0.4 <= size <= 0.8
            if tag in POST or (tag in TURN and other_turn(board)):
                count(tag, medium, reply == "f")
            if tag == "F::IR" and medium:
                count("XR_2x", min_raise is not None, min_raise == "f")

    past: dict[tuple[str, int], float] = {}
    totals: dict = defaultdict(lambda: [0, 0])
    for (name, day), (n, k) in sorted(daily.items()):
        prev = totals[name]
        if prev[0] >= 50:
            past[name, day] = prev[1] / prev[0]
        prev[0] += n
        prev[1] += k
    for blinds, day, opened, folded in steals:
        if not all((name, day) in past for name in blinds):
            continue
        rate = max(past[name, day] for name in blinds)
        if rate > 0.3:
            count("SB_loose" if len(blinds) == 1 else "BTN_loose", opened, folded)
        elif len(blinds) == 1 and rate <= 0.2:
            count("SB_tight", opened, folded)
    return {"hands": records, "player_hands": seats, "spots": dict(counts)}


def matches(board: str, texture: str) -> bool:
    """Map an observed board to the same texture as the example."""
    ranks = ["23456789TJQKA".index(c) + 2 for c in board[::2]]
    flop = ranks[:3]
    high = max(flop)
    suits = board[1::2]
    colors = len(set(suits[:3]))
    distinct = len(set(flop))
    if texture == "all":
        return True
    if texture == "brick":
        return colors == 2 and max(Counter(suits).values()) == 2
    if texture in ("clean", "pair_river"):
        return max(Counter(suits).values()) < 3 and (len(set(ranks)) == 5) == (texture == "clean")
    if texture == "paired":
        return distinct == 2
    if texture in ("low_pair", "high_pair"):
        return distinct == 2 and colors == 3 and (sorted(flop)[1] >= 11) == (texture == "high_pair")
    if distinct != 3:
        return False
    if texture == "mono":
        return colors == 1
    if texture == "dry_mid":
        return colors == 3 and 9 <= high <= 12
    if texture in ("dry_a", "dry_k"):
        expected = 14 if texture == "dry_a" else 13
        return colors == 3 and sorted(flop)[1] <= 10 and high == expected
    if colors != 2:
        return False
    if texture == "low":
        return high <= 9
    if texture == "connected":
        return high <= 10 and high - min(flop) <= 4
    if texture == "two_high":
        return high >= 13
    if texture == "rise":
        return high <= 9 and ranks[3] > high
    if texture == "top_pair":
        return ranks[3] == high
    if texture == "flush":
        return suits[:3].count(suits[3]) == 2 and ranks[3] not in flop
    if texture == "low_turn":
        return other_turn(board)
    raise ValueError(texture)


def read_bank() -> list[dict]:
    text = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text.split("const lessons = ", 1)[1])[0]


def check_card(q: dict) -> float:
    """Check card legality, decision margins and recompute the priority."""
    text = q["hand"] + q["board"]
    cards = re.findall(r"[2-9TJQKA][cdhs]", text)
    assert "".join(cards) == text and len(set(cards)) == len(cards)
    assert len(q["hand"]) == 4 and len(q["lines"]) == {2: 1, 5: 2, 6: 3, 7: 4}[len(cards)]
    assert len(q["actions"]) == len(q["ev"]) >= 2
    best, second, *_ = sorted(q["ev"], reverse=True)
    assert best - second > 0.04 and best > q["ev"][q["trap"]]
    assert 0 < q["weight"] <= 1 and q["loss"] > 0
    rule = q.get("rule")
    if isinstance(rule, list):
        assert matches(q["board"], rule[2])
    if "panels" in q:
        rows = q["panels"]
        assert len({r[0] for r in rows}) == len(rows)
        weight = sum(w for _, w, _ in rows)
        regret = sum(v for _, _, v in rows)
        assert math.isclose(weight / len(rows), q["weight"], abs_tol=1e-7)
        assert math.isclose(regret / weight, q["loss"], abs_tol=1e-5)
    else:
        bets, folds = map(sum, zip(*q["observed"]))
        rate = folds / bets
        if q["id"] == "XR_2x":
            take, risk = 8.8 * 0.95, 6.6
        else:
            take, risk = 1.5, 2.5 if q["hero"] == "SB" else 3.0
            assert math.isclose(q["weight"], 72 / 1326, abs_tol=1e-8)
        net = rate * take - (1 - rate) * risk
        assert math.isclose(net, q["ev"][1], abs_tol=1e-5)
        assert math.isclose(abs(net), q["loss"], abs_tol=1e-6)
    return sum(q["samples"]) * 100_000 / sum(PLAYER_HANDS) * q["weight"] * q["loss"]


def recount(bank: list[dict], path: str) -> None:
    filters: dict = defaultdict(list)
    for q in bank:
        if isinstance(q.get("rule"), list):
            players, tag, *rest = q["rule"]
            filters[players, tag].append((q["id"], *rest))
    with ZipFile(path) as archive:
        for i, site in enumerate(SITES):
            result = summarize(archive, site, filters)
            assert result["player_hands"] == PLAYER_HANDS[i]
            assert result["hands"] == (454_133, 320_093)[i]
            for q in bank:
                key = q["rule"] if isinstance(q.get("rule"), str) else q["id"]
                row = result["spots"][key]
                assert row["N"] == q["samples"][i], (site, key, row["N"], q["samples"][i])
                if "observed" in q:
                    assert [row["n"], row["f"]] == q["observed"][i], (site, key)
            print(f"{site} verified {result['hands']:,} deals", flush=True)


if __name__ == "__main__":
    questions = read_bank()
    assert len({q["id"] for q in questions}) == len(questions)
    scored = [(check_card(q), q["id"]) for q in questions]
    for rank, (score, key) in enumerate(sorted(scored, reverse=True), 1):
        print(f"{rank:2}  {score:8.4f}  {key}")
    if len(sys.argv) > 1:
        recount(questions, sys.argv[1])
