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
PLAYER_HANDS = (3_016_723, 2_116_823)
CBET_BANDS = (
    ("BTNvBB", "F::IR", "middle", 0, 0.675),
    ("BTNvBB", "F::IR", "middle", 0.675, math.inf),
)
CBET_COUNTS = ((159, 250, 193), (84, 115, 119))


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
                yield (*positions, tag, board, None, "")
                continue
            amount = 2 * float(a[2])
            if i >= len(actions):
                return
            response = actions[i].split()
            i += 1
            if response[0] != f"p{other}" or response[1] not in ("cc", "cbr", "f"):
                return
            yield (*positions, tag, board, amount / pot, response[1])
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


def matches(board: str, texture: str) -> bool:
    """Match real boards to the representative texture used in the question."""
    ranks = ["23456789TJQKA".index(c) + 2 for c in board[::2]]
    flop = ranks[:3]
    high = max(flop)
    suits = board[1::2]
    colors = len(set(suits[:3]))
    distinct = len(set(flop))
    if texture == "clean":
        return max(Counter(suits).values()) < 3 and len(set(ranks)) == 5
    if texture == "paired_river":
        return max(Counter(suits).values()) < 3 and len(set(ranks)) == 4
    if texture == "flush_river":
        return suits[:-1].count(suits[-1]) == 2 and len(set(ranks)) == 5
    if texture.startswith("low_turn_"):
        category = "pair" if distinct == 2 else "rainbow" if colors == 3 else "two"
        return (
            texture == "low_turn_" + category
            and (distinct == 2 or (distinct == 3 and colors >= 2))
            and other_turn(board)
        )
    if texture == "overcard":
        return ranks[3] > high and suits[:3].count(suits[-1]) < 2
    if texture == "top_pair":
        return ranks[3] == high
    if texture == "flush_turn":
        return suits[:3].count(suits[-1]) == 2 and ranks[3] not in flop
    if texture in ("low_pair", "high_pair"):
        return distinct == 2 and colors == 3 and (sorted(flop)[1] >= 11) == (texture == "high_pair")
    if distinct != 3:
        return False
    if texture in ("dry_a", "dry_k"):
        expected = 14 if texture == "dry_a" else 13
        return colors == 3 and sorted(flop)[1] <= 10 and high == expected
    if texture == "connected":
        return colors == 2 and high <= 10 and high - min(flop) <= 4
    if texture == "middle":
        return colors == 2 and 10 <= high <= 12 and high - min(flop) > 4
    if texture == "high":
        return colors == 2 and high >= 13
    raise ValueError(texture)


def summarize(
    rows: Iterator[tuple],
    rules: set[tuple],
) -> dict:
    """Count opportunities, bets and the responses to bets in each size band."""
    filters = defaultdict(list)
    counts = {rule: [0, 0, 0, 0, 0] for rule in rules}
    for rule in rules:
        filters[rule[:2]].append(rule)
    for players, tag, board, size, reply in rows:
        for rule in filters.get((players, tag), ()):
            _, _, texture, lo, hi = rule
            if not matches(board, texture):
                continue
            sample = counts[rule]
            sample[0] += 1
            if size is not None:
                sample[1] += 1
                if lo <= size < hi:
                    sample[("f", "cc", "cbr").index(reply) + 2] += 1
    return counts


def observations(
    archive: ZipFile,
    site: str,
) -> Iterator[tuple]:
    records = seats = 0
    for hand in hands(archive, site):
        records += 1
        seats += len(hand["players"])
        for opener, caller, tag, board, size, reply in streets(hand):
            yield opener + "v" + caller, tag, board, size, reply
    i = SITES.index(site)
    assert (records, seats) == ((454133, 320093)[i], PLAYER_HANDS[i])
    print(f"{site}  {records:,} deals, {seats:,} player hands")


def read_bank(name: str = "lessons") -> list[dict]:
    text = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    return json.JSONDecoder().raw_decode(text.split(f"const {name} = ", 1)[1])[0]


def check_cards(
    hand: str,
    board: str,
) -> None:
    text = hand + board
    cards = re.findall(r"[2-9TJQKA][cdhs]", text)
    assert len(hand) == 4 and "".join(cards) == text and len(set(cards)) == len(cards)


def check_pattern(q: dict) -> None:
    """Check peer counts and the consistency of all displayed solver comparisons."""
    p = q["pattern"]
    assert q["family"] == p["name"] and 0 < q["combos"] <= p["hands"] + 1
    assert p["groups"] >= 1 and 1 <= p["support"] <= p["hands"]
    for row in [p["policy"], q["mix"]]:
        assert len(row) == len(q["actions"])
        assert all(0 <= x <= 1 for x in row) and abs(sum(row) - 1) < 0.0001
    for part in [p, p.get("across", {})]:
        if validation := part.get("validation"):
            assert validation["n"] >= 8
            assert 0 <= validation["group"] <= 1 and 0 <= validation["all"] <= 1
        if test := part.get("contrast"):
            a, b = test["rates"]
            assert min(test["counts"]) >= 4 and len(test["labels"]) == 2
            assert 0 <= a <= 1 and 0 <= b <= 1 and abs(a - b) >= 0.14999
            if "usable" in part:
                assert sum(test["counts"]) == part["usable"] >= 20
                assert abs(a - b) >= 0.19999
    if not (across := p.get("across")):
        return
    assert 0 <= across["count"] <= across["usable"] < across["total"]
    assert across["usable"] >= 2
    assert 0 <= across["changed"] <= across["usable"]
    assert 0 <= across["silhouette"] <= 1
    if across["count"] >= 2:
        assert 0 <= across["rate"] <= 1
    else:
        assert across["rate"] is None
    assert 1 <= across["clusters"] <= 6
    assert bool(across["changed"]) == bool(across["flip"])
    if texture := across.get("texture"):
        assert len(q["board"]) == 6
        assert min(texture["counts"]) >= 4 and sum(texture["counts"]) < across["total"]
        a, b = texture["rates"]
        assert 0 <= a <= 1 and 0 <= b <= 1 and abs(a - b) >= 0.19999
    if across["similar"] and across["flip"]:
        assert across["similar"]["board"] != across["flip"]["board"]
    if cards := across.get("cards"):
        assert len(cards) == across["usable"] + 1
        assert math.isclose(cards[q["board"][-2:]], q["freq"], abs_tol=1e-5)
        for card, value in cards.items():
            check_cards(q["hand"], q["board"][:-2] + card)
            assert 0 <= value <= 1
        assert q["board"][-2:] not in across["related"]
        rates = [cards[c] for c in across["related"]]
    else:
        flops = across.get("flops", [])
        for flop, family, value in flops:
            check_cards(q["hand"], flop)
            assert len(flop) == 6 and flop != q["board"] and family and 0 <= value <= 1
        rates = [v for _, _, v in flops]
    if cards or "flops" in across:
        assert len(rates) == across["count"]
        if len(rates) >= 2:
            assert math.isclose(sum(rates) / len(rates), across["rate"], abs_tol=0.000011)
    for example in (across["similar"], across["flip"]):
        if not example:
            continue
        board = example["board"]
        check_cards(q["hand"], board)
        assert board != q["board"] and len(board) == len(q["board"])
        if len(board) > 6:
            assert board[:-2] == q["board"][:-2]
        ev = example["ev"]
        assert len(ev) == len(q["ev"]) and ev[example["choice"]] == max(ev)
    if flip := across["flip"]:
        best = q["ev"].index(max(q["ev"]))
        assert flip["choice"] != best and flip["freq"] >= 0.95
        assert max(flip["ev"]) - flip["ev"][best] >= 0.04999


def check_postflop(q: dict) -> float:
    check_pattern(q)
    check_cards(q["hand"], q["board"])
    check_cards(q["alt"]["hand"], q["board"])
    assert q["hand"] != q["alt"]["hand"]
    assert len(q["lines"]) == len(q["board"]) // 2 - 1
    assert matches(q["board"], q["rule"][2])
    assert q["rule"][1][0] == "FTR"[len(q["lines"]) - 2]
    assert "prompt" not in q and len(q["lesson"]) <= 60
    assert 3 <= len(q["actions"]) == len(q["ev"]) == len(q["alt"]["ev"]) <= 4
    assert all(math.isfinite(x) for x in [*q["ev"], *q["alt"]["ev"]])
    best, second, *_ = sorted(q["ev"], reverse=True)
    assert q["ev"][q["trap"]] == second and best - second >= 0.04999
    assert q["freq"] >= 0.95 and 0 <= q["gap"] < (best - second) / 5
    if "sensitivity" in q:
        assert q["panel"] == "cash_Js6h4s" and q["node"].startswith("vs_bet")
        assert len(q["sensitivity"]) == 2
        for row in q["sensitivity"]:
            assert row[0] == 0 and len(row) == len(q["actions"])
            assert all(math.isfinite(v) for v in row)
    assert 0 < q["weight"] <= 1 and q["loss"] >= 0.04999 and q["combos"] > 0
    assert math.isclose(q["weight"] * q["loss"], q["weightedLoss"], abs_tol=1e-7)
    facing = q["actions"][0] == "弃牌"
    assert len(q["observed"]) == len(q["samples"]) == len(SITES)
    for n, (total, bets, fold, call, raise_) in zip(q["samples"], q["observed"]):
        assert 0 <= fold + call + raise_ <= bets <= total
        assert n == (fold + call + raise_ if facing else total)
    pot = 2 * float(q["lines"][0].split("到 ")[1].split("|")[0])
    pot += (0 if "SB" in (q["hero"], q["villain"]) else 0.5)
    pot += (0 if "BB" in (q["hero"], q["villain"]) else 1)
    for line in q["lines"][1:]:
        if match := re.search(r"下 ([\d.]+)", line):
            bet = float(match[1])
            pot += bet * (2 if "跟注" in line else 1)
    assert math.isclose(pot, q["pot"])
    if facing:
        assert q["actions"][1] == "跟注"
        assert q["rule"][3] <= bet / (pot - bet) < q["rule"][4]
        if len(q["board"]) == 10:
            paid = min(4, (pot + bet) * q["rake"])
            call_ev = q["equity"] * (pot + bet - paid) - bet
            assert abs(call_ev - q["ev"][1]) < 0.001, (q["id"], call_ev, q["ev"][1])
    return sum(q["samples"]) * 100_000 / sum(PLAYER_HANDS) * q["weight"] * q["loss"]


def verify() -> None:
    lessons = read_bank()
    blinds = read_bank("blindHands")
    ids = {q["id"] for q in lessons}
    assert {"87", "a7"} <= ids and len(ids) == len(lessons)
    assert len({(q["board"], q["hand"], tuple(q["lines"])) for q in lessons}) == len(ids)
    scores = [check_postflop(q) for q in lessons]
    assert scores == sorted(scores, reverse=True) and min(scores) > 0
    spots = Counter((q["panel"], q["node"]) for q in lessons)
    assert min(spots.values()) >= 2
    for q in lessons:
        if q["id"] in ("87", "a7"):
            assert q["pattern"]["across"]["contrast"]
        if q["id"] == "a9":
            low, high = q["sensitivity"]
            assert low[2] > low[1] > 0 and max(high[1:]) < 0
    groups = set()
    for q in blinds:
        hand, code, rate = q["hand"], q["id"], q["open"]
        check_cards(hand, "")
        assert code == hand[::2] + ("s" if hand[1] == hand[3] else "o")
        assert code not in groups and 0 <= rate <= 100
        groups.add(code)
    assert {"72o", "76o", "76s", "53s", "54s"} <= groups
    boards = {q["board"] for q in lessons}
    flops = {b[:6] for b in boards}
    print(
        f"{len(lessons)} decisions on {len(flops)} flops, {len(boards)} boards, "
        f"{len(spots)} nodes and {len(blinds)} small blind drills"
    )
    if len(sys.argv) == 2:
        rules = {tuple(q["rule"]) for q in lessons} | set(CBET_BANDS)
        with ZipFile(sys.argv[1]) as archive:
            for i, site in enumerate(SITES):
                counts = summarize(observations(archive, site), rules)
                for q in lessons:
                    assert counts[tuple(q["rule"])] == q["observed"][i], q["id"]
                small, large = (counts[rule] for rule in CBET_BANDS)
                observed = (small[0] - small[1], sum(small[2:]), sum(large[2:]))
                assert observed == CBET_COUNTS[i], observed
                print(f"{site}  matched c-bet check / small / large {observed}")


if __name__ == "__main__":
    verify()
