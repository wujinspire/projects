"""Learn hand groups on one board and compare policies across matched solver trees."""

import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
from treys import Card, Evaluator

from verify import read_bank

RANKS = "23456789TJQKA"
EVALUATOR = Evaluator()
MIN_MASS = 1e-6
WINDOWS = [set(range(r, r + 5)) for r in range(1, 11)]
FLOP_WINDOWS = WINDOWS[1:] + [{14, 2, 3, 4, 5}]
SUITS = {"s": "黑桃", "h": "红桃", "d": "方块", "c": "梅花"}


def codes(text: str) -> list[int]:
    return [Card.new(text[i:i + 2]) for i in range(0, len(text), 2)]


def ranks(text: str) -> list[int]:
    return [RANKS.index(c) + 2 for c in text[::2]]


def made_hand(
    board: str,
    hand: str,
) -> str:
    public, hero = ranks(board), ranks(hand)
    category = EVALUATOR.get_rank_class(EVALUATOR.evaluate(codes(board), codes(hand)))
    pocket = hero[0] == hero[1]
    if category <= 5:
        return ["同花顺", "同花顺", "四条", "葫芦", "同花", "顺子"][category]
    if category == 6:
        if 3 in Counter(public).values():
            return "公牌三条"
        return "暗三条" if pocket else "三条"
    if len(set(public)) < len(public):
        if category == 7:
            if list(Counter(public).values()).count(2) == 2:
                return "两对"
            return "公对加口袋对" if pocket else "公对加配对"
        return "公对配高牌"
    if category == 7:
        return "两对"
    if category == 8:
        if pocket:
            if hero[0] > max(public):
                return "超对"
            return "小口袋对" if hero[0] < min(public) else "中口袋对"
        pair = next(c for c in hero if c in public)
        return ("顶对", "第二对", "低对")[min(2, sorted(public, reverse=True).index(pair))]
    return "未成对"


def features(
    board: str,
    hand: str,
    equity: float,
) -> tuple[str, list[float]]:
    """Describe a hand without using action frequencies, EV or the graded choice."""
    public, hero = ranks(board), ranks(hand)
    made = made_hand(board, hand)
    all_ranks = set(public + hero)
    if 14 in all_ranks:
        all_ranks.add(1)
    missing = [s - all_ranks for s in WINDOWS]
    draws = {next(iter(s)) for s in missing if len(s) == 1}
    straight = 0 if len(board) == 10 or set() in missing else min(2, len(draws))
    suits = Counter(board[1::2])
    held = Counter(hand[1::2])
    flush = max(suits[s] + count for s, count in held.items())
    nut = any(
        suits[s] + held[s] == 4
        and next(r + s for r in reversed(RANKS) if r + s not in board) in hand
        for s in held
    )
    ranks_used = [v for v in hero if v not in public]
    blockers = max((held[s] for s, n in suits.items() if n >= 2), default=0)
    return made, [
        3 * equity,
        max(ranks_used, default=0) / 14,
        min(hero) / 14,
        0.5 * sum(v > max(public) for v in hero),
        0.7 * (14 in hero),
        0.8 * straight,
        1.5 * (len(board) < 10 and flush == 4),
        0.7 * (len(board) < 10 and nut),
        0.65 * (len(board) == 6 and flush == 3),
        0.6 * blockers,
    ]


@lru_cache(maxsize=10)
def panel(file: Path) -> dict:
    rows: dict = defaultdict(dict)
    with file.open() as src:
        for r in csv.DictReader(src):
            mass = float(r["mass"])
            if not math.isfinite(mass) or mass <= 0:
                continue
            row = rows[r["node"]].setdefault(
                r["hand"],
                {"mass": mass, "eq": float(r["equity"]), "policy": [], "ev": [], "menu": []},
            )
            row["menu"].append(r["action"])
            row["policy"].append(float(r["prob"]))
            row["ev"].append(float(r["ev"]))
    return rows


def vectors(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    mass = np.array([d["mass"] for d in rows])
    policy = np.array([d["policy"] for d in rows])
    return mass / mass.sum(), policy


def mean_mix(
    weights: np.ndarray,
    policy: np.ndarray,
) -> list[float]:
    return np.average(policy, axis=0, weights=weights).round(5).tolist()


@lru_cache(maxsize=20)
def cluster_hands(
    file: Path,
    node: str,
    board: str,
) -> tuple:
    data = panel(file)[node]
    hands = sorted(h for h, d in data.items() if d["mass"] >= MIN_MASS)
    rows = [data[h] for h in hands]
    weights, policy = vectors(rows)
    made, values = zip(*(features(board, h, data[h]["eq"]) for h in hands))
    types = np.array(made)
    x = np.array(values)
    labels = np.zeros(len(hands), dtype=int)
    for level in sorted(set(made)):
        mask = types == level
        count = mask.sum()
        k = min(12, max(1, round(math.sqrt(count / 8))))
        if k > 1:
            model = KMeans(n_clusters=k, n_init=10, random_state=17)
            labels[mask] = model.fit_predict(x[mask], sample_weight=weights[mask])
    return hands, labels, types, weights, policy, x


def support(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / np.square(w).sum()) if w.size else 0


def leave_one_out(
    labels: np.ndarray,
    weights: np.ndarray,
    policy: np.ndarray,
) -> dict | None:
    """Predict each mix from its peers and from the full pool, excluding its own row."""
    if len(set(labels)) < 2:
        return None
    mass = weights[:, None]
    weighted = mass * policy
    baseline = (weighted.sum(axis=0) - weighted) / (mass.sum() - mass)
    predicted = np.zeros_like(policy)
    test = np.zeros(len(policy), dtype=bool)
    for label in set(labels):
        rows = labels == label
        if rows.sum() < 3:
            continue
        rest = mass[rows].sum() - mass[rows]
        predicted[rows] = (weighted[rows].sum(axis=0) - weighted[rows]) / rest
        test[rows] = True
    if test.sum() < 8:
        return None

    def error(estimate: np.ndarray) -> float:
        distances = 0.5 * np.abs(estimate[test] - policy[test]).sum(axis=1)
        return round(float(np.average(distances, weights=weights[test])), 5)

    return {"n": int(test.sum()), "group": error(predicted), "all": error(baseline)}


def contrast(
    x: np.ndarray,
    i: int,
    pool: np.ndarray,
    weights: np.ndarray,
    policy: np.ndarray,
    best: int,
) -> dict | None:
    """Measure action shifts across visible features within one made-hand class."""
    tests = [
        ("带 A", "不带 A", x[:, 4] > 0),
        ("有顺子听牌", "没有顺子听牌", x[:, 5] > 0),
        ("有同花听牌", "没有同花听牌", x[:, 6] > 0),
        ("听坚果花", "不听坚果花", x[:, 7] > 0),
        ("有后门花", "没有后门花", x[:, 8] > 0),
        ("持相关花色", "不持相关花色", x[:, 9] > 0),
        ("有高过牌面的牌", "没有高过牌面的牌", x[:, 3] > 0),
        ("带 J 或更高的未配对牌", "其余组合", x[:, 1] >= 11 / 14),
    ]
    out = None
    threshold = 0.15
    for yes, no, test in tests:
        same = pool & (test == test[i])
        other = pool & (test != test[i])
        if min(support(weights[same]), support(weights[other])) < 4:
            continue
        a = np.average(policy[same, best], weights=weights[same])
        b = np.average(policy[other, best], weights=weights[other])
        if abs(a - b) > threshold:
            threshold = abs(a - b)
            out = {
                "labels": [yes, no] if test[i] else [no, yes],
                "rates": [round(float(a), 5), round(float(b), 5)],
                "counts": [int(same.sum()), int(other.sum())],
            }
    return out


def peers(
    q: dict,
    directory: Path,
) -> dict:
    """Exclude this combination when computing the frequencies of its peers."""
    file = directory / (q["panel"] + ".csv")
    hands, labels, types, weights, policy, x = cluster_hands(file, q["node"], q["board"])
    i = hands.index(q["hand"])
    pool = types == types[i]
    groups = len(set(labels[pool]))
    validation = leave_one_out(labels[pool], weights[pool], policy[pool])
    pool[i] = False
    selected = pool & (labels == labels[i])
    if support(weights[selected]) < 3:
        selected = pool
        groups = 1
    assert selected.any(), q["id"]
    best = q["ev"].index(max(q["ev"]))
    example = contrast(x, i, pool, weights, policy, best)
    rows = panel(file)[q["node"]]
    mass = loss = 0.0
    count = 0
    for j in [i, *np.flatnonzero(selected)]:
        d = rows[hands[j]]
        ev = sorted(d["ev"], reverse=True)
        diff = ev[0] - ev[1]
        if (
            d["ev"][best] != ev[0]
            or policy[j, best] < 0.95
            or diff < max(0.05, q["gap"] * 5)
        ):
            continue
        count += 1
        mass += d["mass"]
        loss += d["mass"] * diff
    assert count and mass > 0, q["id"]
    if example and "持相关花色" in "".join(example["labels"]):
        suits = Counter(q["board"][1::2])
        suit = "或".join(SUITS[s] for s in suits if suits[s] >= 2)
        example["labels"] = [label.replace("相关花色", suit) for label in example["labels"]]
    return {
        "hands": int(selected.sum()),
        "support": round(support(weights[selected]), 1),
        "name": str(types[i]),
        "policy": mean_mix(weights[selected], policy[selected]),
        "groups": groups,
        "validation": validation if groups > 1 else None,
        "contrast": example,
        "ranking": {
            "combos": count,
            "weight": round(mass, 9),
            "weightedLoss": round(loss, 9),
            "loss": round(loss / mass, 8),
        },
    }


def policy_profile(rows: dict) -> np.ndarray:
    """Aggregate all actions in five equal-reach equity bins, splitting boundary weights."""
    ordered = sorted(rows.values(), key=lambda d: d["eq"])
    weights, policy = vectors(ordered)
    _, first = np.unique([row["eq"] for row in ordered], return_index=True)
    total = np.add.reduceat(weights, first)
    policy = np.add.reduceat(weights[:, None] * policy, first, axis=0) / total[:, None]
    weights = total
    high = np.cumsum(weights)
    low = high - weights
    bins = np.arange(5)[:, None] / 5
    overlaps = (np.minimum(bins + 0.2, high) - np.maximum(bins, low)).clip(min=0)
    distribution = (overlaps @ policy) * 5
    assert np.allclose(distribution.sum(axis=1), 1, atol=1e-4)
    return np.sqrt(distribution.ravel())


def ward_groups(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Choose a Ward cut by silhouette score, keeping at least three boards per group."""
    tree = linkage(x, method="ward")
    distances = squareform(pdist(x))
    best, score = np.zeros(len(x), dtype=int), 0.0
    for k in range(2, min(6, len(x) // 3) + 1):
        labels = cut_tree(tree, n_clusters=k).ravel()
        if min(Counter(labels).values()) < 3:
            continue
        quality = silhouette_score(distances, labels, metric="precomputed")
        if quality > score:
            best, score = labels, quality
    return best, score


def variants(
    q: dict,
    directory: Path,
) -> list[Path]:
    """Vary only one street within the same ranges, sizes, rake and preceding line."""
    key = q["panel"]
    source = directory / (key + ".csv")
    candidates = {source}
    if key == "price_wide":
        candidates.update(directory.glob("swap_price_??.csv"))
    elif len(q["board"]) == 6:
        if q["rule"][0] == "BTNvBB":
            cfg = flop_settings(json.loads(source.with_suffix(".env.json").read_text()))
            for prefix in ("swap_", "cash_", "alt_btn33_", "alt_btn50_"):
                for file in directory.glob(prefix + "??????.csv"):
                    if flop_settings(json.loads(file.with_suffix(".env.json").read_text())) == cfg:
                        candidates.add(file)
        else:
            candidates.update(directory.glob("alt_" + key[5:] + "_??????.csv"))
    else:
        for prefix in ("swap_", "cash_"):
            candidates.update(directory.glob(prefix + key[5:-2] + "??.csv"))
    expected = {6: 8, 8: 49, 10: 48}[len(q["board"])]
    return sorted(candidates) if len(candidates) >= expected else []


def available(
    data: dict,
    node: str,
) -> bool:
    if node not in data:
        return False
    if node == "oop":
        return True
    weights, policy = vectors(list(data["oop"].values()))
    if node == "ip" or node.startswith("vs_bet"):
        if np.average(policy[:, 0], weights=weights) < 0.01:
            return False
        if node == "ip":
            return True
        weights, policy = vectors(list(data["ip"].values()))
    idx = int(node[-1]) if node[-1].isdigit() else 1
    return np.average(policy[:, idx], weights=weights) >= 0.01


def flop_settings(cfg: dict) -> tuple:
    return tuple(cfg.get(k) for k in (
        "FLOP_B", "FLOP_OOP", "FLOP_IP_R", "FLOP_R", "POT", "STACK", "SPOT",
        "RAKE", "CAP", "OOP", "IP", "TURN_B", "TURN_R", "RIVER_B", "RIVER_R",
    ))


def same_tree(
    base: dict,
    cfg: dict,
) -> bool:
    """Check that only the newly dealt cards and blocked combinations differ."""
    if not base.get("TURN"):
        return flop_settings(cfg) == flop_settings(base)
    street = "RIVER" if base.get("RIVER") else "TURN"
    ignore = {street, "OOP", "IP", "MAX_ITER", "TARGET", "RAYON_NUM_THREADS"}
    if any(base.get(k) != cfg.get(k) for k in (base.keys() | cfg.keys()) - ignore):
        return False
    dead = {base[street], cfg[street]}

    def legal(text: str) -> set[str]:
        return {t for t in text.split(",") if t[:2] not in dead and t[2:4] not in dead}

    return all(legal(base[seat]) == legal(cfg[seat]) for seat in ("OOP", "IP"))


def strongest_split(
    descriptions: list[tuple[str, str]],
    flags: list[list[bool]],
    rates: np.ndarray,
) -> dict | None:
    result = None
    threshold = 0.2
    for names, mask in zip(descriptions, np.array(flags).T):
        counts = [int(mask.sum()), int((~mask).sum())]
        if min(counts) < 4:
            continue
        a, b = rates[mask], rates[~mask]
        gap = abs(a.mean() - b.mean())
        if gap > threshold:
            threshold = gap
            result = {
                "labels": names,
                "counts": counts,
                "rates": [round(float(a.mean()), 5), round(float(b.mean()), 5)],
            }
    return result


def runout_contrast(
    q: dict,
    boards: list[str],
    rates: np.ndarray,
) -> dict | None:
    """Find an observable split among alternative turn or river cards."""
    if len(q["board"]) == 6 or len(boards) < 20:
        return None
    before = q["board"][:-2]
    hand = q["hand"]
    public, held = ranks(before), ranks(hand)
    flags = []
    for board in boards:
        rank = ranks(board)[-1]
        _, x = features(board, hand, 0)
        flags.append([
            before[1::2].count(board[-1]) == 2, x[6] > 0, x[5] > 0,
            rank in held, rank in public, rank > max(public),
        ])
    descriptions = [
        ("发出第三张同花色牌", "其余发牌"),
        ("有同花听牌", "没有同花听牌"),
        ("有顺子听牌", "没有顺子听牌"),
        ("与底牌同点", "与底牌不同点"),
        ("与原公共牌同点", "与原公共牌不同点"),
        ("高过原公共牌", "未高过原公共牌"),
    ]
    result = strongest_split(descriptions, flags, rates)
    if result and result["labels"] == descriptions[0]:
        suits = Counter(before[1::2])
        double = [s for s in suits if suits[s] == 2]
        if len(double) == 1:
            name = SUITS[double[0]]
            result["labels"] = ["第三张" + name, "其余发牌"]
    return result


def flop_contrast(
    q: dict,
    cohorts: dict,
    action: int,
) -> dict | None:
    """Hold position, line and made hand fixed while comparing other flops."""
    family = made_hand(q["board"], q["hand"])
    flags, rates = [], []
    for board, by_type in cohorts.items():
        rows = by_type.get(family, [])
        if board == q["board"] or len(rows) < 4:
            continue
        weight, mixes = vectors(rows)
        if support(weight) < 4:
            continue
        r = set(ranks(board))
        flags.append([
            len(set(board[1::2])) == 3,
            max(r) >= 13,
            len(r) == 3 and any(r <= window for window in FLOP_WINDOWS),
            len(r) == 2,
        ])
        rates.append(np.average(mixes[:, action], weights=weight))
    descriptions = [
        ("彩虹面", "两张或三张同花色"),
        ("K 或 A 高", "Q 高或更低"),
        ("翻牌可成顺", "翻牌不能成顺"),
        ("有公共对子", "没有公共对子"),
    ]
    if len(rates) < 8:
        return None
    return strongest_split(descriptions, flags, np.array(rates))


def board_groups(
    files: list[Path],
    questions: list[dict],
) -> dict:
    """Compare identical decision menus and retain exact-combo counterexamples."""
    node = questions[0]["node"]
    settings = json.loads(files[0].with_suffix(".env.json").read_text())
    boards, values, combos = [], [], []
    cohorts = {}
    excluded = {q["hand"] for q in questions}
    for file in files:
        cfg = json.loads(file.with_suffix(".env.json").read_text())
        assert same_tree(settings, cfg), file
        log = file.with_suffix(".log").read_text()
        fraction = float(re.findall(r"pot_frac=(\S+)", log)[-1])
        if fraction > 0.002:
            continue
        data = panel(file)
        if not available(data, node):
            continue
        board = "".join(cfg.get(street, "") for street in ("FLOP", "TURN", "RIVER"))
        if board in boards:
            continue
        rows = data[node]
        boards.append(board)
        others = {h: d for h, d in rows.items() if h not in excluded}
        values.append(policy_profile(others))
        if len(board) == 6:
            cohorts[board] = defaultdict(list)
            for hand, d in others.items():
                cohorts[board][made_hand(board, hand)].append(d)
        combos.append({q["id"]: rows.get(q["hand"]) for q in questions})
    if len(boards) < 8:
        return {}
    x = np.array(values)
    labels, silhouette = ward_groups(x)
    cnt = len(set(labels))
    results = {}
    for q in questions:
        if q["board"] not in boards:
            continue
        current = boards.index(q["board"])
        best = q["ev"].index(max(q["ev"]))
        possible, close, changed = [], [], []
        baseline = combos[current][q["id"]]
        for j in range(len(boards)):
            row = combos[j][q["id"]]
            if j == current or not row or row["mass"] < MIN_MASS or row["menu"] != baseline["menu"]:
                continue
            possible.append(j)
            if labels[j] == labels[current]:
                close.append(j)
            top = int(np.argmax(row["ev"]))
            diff = max(row["ev"]) - row["ev"][best]
            if top != best and diff >= 0.05 and row["policy"][top] >= 0.95:
                changed.append((diff, j, top))
        if len(possible) < 2:
            continue
        close.sort(key=lambda j: np.linalg.norm(x[j] - x[current]))
        flip = max(changed)[1] if changed else None
        selection = next((j for j in close if j != flip), None)

        def example(j: int) -> dict:
            row = combos[j][q["id"]]
            choice = int(np.argmax(row["ev"]))
            return {
                "board": boards[j],
                "choice": choice,
                "freq": round(row["policy"][choice], 5),
                "ev": [round(v, 5) for v in row["ev"]],
                "made": made_hand(boards[j], q["hand"]),
            }

        indices = [current, *possible]
        mixes = np.array([combos[j][q["id"]]["policy"] for j in indices])
        validation = leave_one_out(labels[indices], np.ones(len(indices)), mixes)
        rates = [combos[j][q["id"]]["policy"][best] for j in close]
        split = runout_contrast(q, [boards[j] for j in possible], mixes[1:, best])
        results[q["id"]] = {
            "total": len(boards),
            "usable": len(possible),
            "count": len(close),
            "clusters": cnt,
            "silhouette": round(silhouette, 4),
            "validation": validation,
            "contrast": split,
            "texture": flop_contrast(q, cohorts, best) if cohorts else None,
            "rate": round(float(np.mean(rates)), 5) if len(close) >= 2 else None,
            "similar": example(selection) if selection is not None else None,
            "changed": len(changed),
            "flip": example(flip) if flip is not None else None,
        }
        if len(possible) >= 20 and len(q["board"]) > 6:
            results[q["id"]]["cards"] = {
                boards[j][-2:]: round(float(v), 5) for j, v in zip(indices, mixes[:, best])
            }
            results[q["id"]]["related"] = [boards[j][-2:] for j in close]
        if len(q["board"]) == 6:
            results[q["id"]]["flops"] = [
                [boards[j], made_hand(boards[j], q["hand"]), round(float(rate), 5)]
                for j, rate in zip(close, rates)
            ]
    return results


def analyze(
    questions: list[dict],
    directory: Path,
) -> dict:
    by_spot = defaultdict(list)
    result = {}
    with threadpool_limits(limits=1):
        for q in questions:
            files = variants(q, directory)
            if files:
                by_spot[tuple(files), q["node"]].append(q)
            result[q["id"]] = peers(q, directory)
        for (files, _), group in by_spot.items():
            for key, detail in board_groups(list(files), group).items():
                result[key]["across"] = detail
    return result


if __name__ == "__main__":
    patterns = analyze(read_bank(), Path(sys.argv[1]))
    print(json.dumps(patterns, ensure_ascii=False, allow_nan=False, indent=2))
