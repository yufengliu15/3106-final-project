"""Hand equity: the chance our hand wins at showdown.

Pre-flop equity against random hands comes from a precomputed table
(data/preflop_equity.json). Everything else uses Monte Carlo simulation,
optionally with the opponents' hands restricted to a range.

Run `python -m pokerbots.core.equity` to rebuild the pre-flop table.
"""

from __future__ import annotations

import json
import random
import zlib
from bisect import bisect_left, bisect_right
from functools import lru_cache
from pathlib import Path

from phevaluator import Card as _PhCard
from phevaluator import evaluate_cards as _ph_eval  # C evaluator, ~6x faster than treys; lower = better

from pokerbots.core.cards import (
    FULL_DECK,
    all_hand_classes,
    class_combos,
    hand_class,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
PREFLOP_FILE = DATA_DIR / "preflop_equity.json"
MAX_OPP = 9
# Post-flop range re-weighting after an action (Billings et al. 1998, "Opponent Modeling in Poker"):
RAMP_SIGMA = 0.2     # weights ramp linearly over threshold +- sigma, in effective-hand-strength units
LOW_WEIGHT = 0.01    # hands below the ramp stay possible (bluffs, odd plays)
WEIGHT_COPIES = 100  # sampling resolution: weight 1.0 = 100 copies of a combo, 0.01 = 1 copy


@lru_cache(maxsize=None)
def to_ph(card: str) -> int:
    """Convert our card format ("SA") to a phevaluator card id."""
    return _PhCard(card[1] + card[0].lower()).id_


def _pick_opponent_hands(combos, n_opp: int, rng: random.Random) -> list | None:
    """Draw one hand from `combos` for each opponent, with no card used twice.

    Each opponent gets up to 20 tries. Returns None if any opponent runs out of tries.
    """
    used: set[int] = set()
    opps = []
    for _ in range(n_opp):
        found = None
        for _try in range(20):
            c = combos[rng.randrange(len(combos))]
            if c[0] not in used and c[1] not in used:
                found = c
                break
        if found is None:
            return None
        used.update(found)
        opps.append(found)
    return opps


def _showdown_share(mine: int, opps, board) -> float:
    """Our share of the pot (1, 1/ties or 0) given every hand's rank."""
    b1, b2, b3, b4, b5 = board
    best = mine
    ties = 1
    for o in opps:
        r = _ph_eval(o[0], o[1], b1, b2, b3, b4, b5)
        if r < best:
            return 0.0
        if r == best:
            ties += 1
    return 1.0 / ties


def simulate(hole: tuple[str, str], board: tuple[str, ...], n_opp: int, sims: int,
             rng: random.Random, opp_combos: tuple[tuple[int, int], ...] | None = None) -> float:
    """Monte Carlo equity of `hole` against n_opp opponents.

    If opp_combos is given, opponents only hold hands from it (as phevaluator ids).
    """
    if n_opp <= 0:
        return 1.0
    known = set()
    for card in hole:
        known.add(to_ph(card))
    for card in board:
        known.add(to_ph(card))
    deck = [i for i in range(52) if i not in known]
    h1 = to_ph(hole[0])
    h2 = to_ph(hole[1])
    board_t = [to_ph(c) for c in board]
    need_board = 5 - len(board)

    combos = None
    if opp_combos:
        combos = [c for c in opp_combos if c[0] not in known and c[1] not in known]
        if not combos:
            combos = None

    total = 0.0
    done = 0
    attempts = 0
    while done < sims and attempts < sims * 20:
        attempts += 1
        if combos is None:
            draw = rng.sample(deck, 2 * n_opp + need_board)
            opps = []
            for i in range(n_opp):
                opps.append(draw[2 * i:2 * i + 2])
            rest = draw[2 * n_opp:]
        else:
            opps = _pick_opponent_hands(combos, n_opp, rng)
            if opps is None:
                continue
            used = set()
            for o in opps:
                used.update(o)
            free = [c for c in deck if c not in used]
            rest = rng.sample(free, need_board)
        full_board = board_t + rest
        mine = _ph_eval(h1, h2, *full_board)
        total += _showdown_share(mine, opps, full_board)
        done += 1
    return total / max(done, 1)


@lru_cache(maxsize=256)
def _range_combos(classes: frozenset[str]) -> tuple[tuple[int, int], ...]:
    """Every two-card combo whose hand class is in `classes`."""
    out = []
    for i, a in enumerate(FULL_DECK):
        for b in FULL_DECK[i + 1:]:
            if hand_class((a, b)) in classes:
                out.append((to_ph(a), to_ph(b)))
    return tuple(out)


@lru_cache(maxsize=1)
def _all_combos() -> tuple[tuple[int, int], ...]:
    out = []
    for a in range(52):
        for b in range(a + 1, 52):
            out.append((a, b))
    return tuple(out)


def _draw_outs(c: tuple[int, int], board_t: list[int]) -> int:
    """Rough number of outs to a flush or straight for hole cards c (capped at 15)."""
    cards = (c[0], c[1], *board_t)
    hole_suits = (c[0] % 4, c[1] % 4)
    outs = 0
    for suit in range(4):
        count = 0
        for x in cards:
            if x % 4 == suit:
                count += 1
        if count == 4 and suit in hole_suits:
            outs += 9

    ranks = set()
    for x in cards:
        ranks.add(x // 4)
    mine = {c[0] // 4, c[1] // 4}
    if 12 in ranks:  # the ace also plays low
        ranks.add(-1)
    if 12 in mine:
        mine.add(-1)

    missing = set()
    for lo in range(-1, 9):
        window = set(range(lo, lo + 5))
        if len(window & ranks) == 4 and window & mine:
            for r in window - ranks:
                missing.add(r % 13)  # -1 (low ace) and 12 are the same rank
    return min(outs + 4 * len(missing), 15)


def _weighted(combos: tuple[tuple[int, int], ...], hole: tuple[str, ...], board: tuple[str, ...],
              pct: float) -> tuple[tuple[int, int], ...]:
    """Re-weight combos by effective hand strength, keeping the strongest `pct` share.

    A combo with weight w appears round(w * WEIGHT_COPIES) times in the result.
    """
    known = set()
    for card in hole:
        known.add(to_ph(card))
    for card in board:
        known.add(to_ph(card))
    board_t = [to_ph(c) for c in board]

    everyone = []
    for a, b in _all_combos():
        if a not in known and b not in known:
            everyone.append(_ph_eval(a, b, *board_t))
    everyone.sort()
    n = len(everyone)

    if len(board_t) == 3:
        per_out = 0.04
    elif len(board_t) == 4:
        per_out = 0.02
    else:
        per_out = 0.0
    mu = 1.0 - pct

    out: list[tuple[int, int]] = []
    for c in combos:
        if c[0] in known or c[1] in known:
            continue
        r = _ph_eval(c[0], c[1], *board_t)
        above = bisect_right(everyone, r)  # hands at least as strong (lower rank = better)
        hs = (n - above + (above - bisect_left(everyone, r)) / 2) / n
        ppot = _draw_outs(c, board_t) * per_out if per_out else 0.0
        ehs = hs + (1 - hs) * ppot
        w = min(max((ehs - mu + RAMP_SIGMA) / (2 * RAMP_SIGMA), LOW_WEIGHT), 1.0)
        out.extend([c] * round(w * WEIGHT_COPIES))
    return tuple(out)


# Pre-flop table

def build_preflop_table(sims: int = 3000, seed: int = 0, processes: int = 1) -> dict[str, list[float]]:
    """Equity of every starting hand class against 1 to MAX_OPP random hands."""
    classes = all_hand_classes()
    jobs = [(cls, sims, seed) for cls in classes]
    if processes > 1:
        from multiprocessing import Pool
        with Pool(processes) as pool:
            rows = pool.map(_class_row, jobs)
    else:
        rows = [_class_row(j) for j in jobs]
    table = {}
    for i, cls in enumerate(classes):
        table[cls] = rows[i]
    return table


def _example_hand(cls: str) -> tuple[str, str]:
    """One concrete hand for a class, e.g. "AKs" -> ("SA", "SK")."""
    r1 = cls[0]
    r2 = cls[1]
    if len(cls) == 2:
        return ("S" + r1, "H" + r2)
    second_suit = "S" if cls[2] == "s" else "H"
    return ("S" + r1, second_suit + r2)


def _class_row(job) -> list[float]:
    cls, sims, seed = job
    rng = random.Random(f"{seed}-{cls}")
    hole = _example_hand(cls)
    row = []
    for n in range(1, MAX_OPP + 1):
        row.append(round(simulate(hole, (), n, sims, rng), 4))
    return row


@lru_cache(maxsize=1)
def _preflop_table() -> dict[str, list[float]]:
    if not PREFLOP_FILE.exists():
        raise FileNotFoundError(
            f"{PREFLOP_FILE} missing; build it with `python -m pokerbots.core.equity`")
    return json.loads(PREFLOP_FILE.read_text())


def preflop_equity(hole: tuple[str, str], n_opp: int) -> float:
    n = min(max(n_opp, 1), MAX_OPP)
    return _preflop_table()[hand_class(hole)][n - 1]


def _two_opponent_equity(cls: str) -> float:
    return _preflop_table()[cls][1]


@lru_cache(maxsize=1)
def hand_order() -> tuple[str, ...]:
    """Hand classes from strongest to weakest (by equity against two opponents)."""
    # reverse=True keeps hands with equal equity in their original order.
    return tuple(sorted(_preflop_table(), key=_two_opponent_equity, reverse=True))


@lru_cache(maxsize=None)
def top_range(pct: float) -> frozenset[str]:
    """The strongest hand classes that together make up about `pct` of all 1326 combos."""
    target = pct * 1326
    out = []
    total = 0
    for cls in hand_order():
        if total >= target:
            break
        out.append(cls)
        total += class_combos(cls)
    return frozenset(out)


@lru_cache(maxsize=None)
def hand_percentile(cls: str) -> float:
    """Share of all combos that are as strong as `cls` or stronger (0 = best)."""
    total = 0
    for c in hand_order():
        total += class_combos(c)
        if c == cls:
            return total / 1326
    raise KeyError(cls)


# Post-flop equity, with a cache

@lru_cache(maxsize=200_000)
def _equity_cached(hole, board, n_opp, sims, ranges) -> float:
    range_pct, strength_pct = ranges
    key = (hole, board, n_opp, range_pct)
    if strength_pct is not None:
        key = key + (strength_pct,)
    rng = random.Random(zlib.crc32(repr(key).encode()))

    combos = None
    if range_pct is not None and range_pct < 1.0:
        combos = _range_combos(top_range(range_pct))
    if strength_pct is not None:
        combos = _weighted(combos or _all_combos(), hole, board, strength_pct)
    return simulate(hole, board, n_opp, sims, rng, combos)


def _clamp_pct(pct: float | None) -> float | None:
    """Round a range share to 2 decimals in [0.05, 1]; a full range becomes None."""
    if pct is None:
        return None
    pct = round(min(max(pct, 0.05), 1.0), 2)
    if pct >= 1.0:
        return None
    return pct


_SIMS_OVERRIDE: list[int] = []


class fast_equity:
    """Context manager that caps the number of simulations, e.g. `with fast_equity(50):`."""

    def __init__(self, sims: int) -> None:
        self.sims = sims

    def __enter__(self):
        _SIMS_OVERRIDE.append(self.sims)

    def __exit__(self, *exc):
        _SIMS_OVERRIDE.pop()


def equity(hole: tuple[str, str], board: tuple[str, ...], n_opp: int,
           sims: int = 200, range_pct: float | None = None) -> float:
    """Equity against n_opp opponents, optionally holding only the top `range_pct` of hands."""
    return _equity(hole, board, n_opp, sims, (range_pct, None))


def equity_after_action(hole: tuple[str, str], board: tuple[str, ...], n_opp: int,
                        range_pct: float | None, strength_pct: float | None) -> float:
    """Like equity(), but post-flop the range is also narrowed to its strongest `strength_pct`."""
    if not board:
        strength_pct = None
    return _equity(hole, board, n_opp, 200, (range_pct, strength_pct))


def _equity(hole, board, n_opp, sims, ranges) -> float:
    n_opp = min(n_opp, MAX_OPP)
    if n_opp <= 0:
        return 1.0
    if _SIMS_OVERRIDE:
        sims = min(sims, _SIMS_OVERRIDE[-1])
    hole = tuple(sorted(hole))
    range_pct = _clamp_pct(ranges[0])
    strength_pct = _clamp_pct(ranges[1])
    if not board and range_pct is None:
        return preflop_equity(hole, n_opp)
    # The order of the flop cards does not matter, so sort them for better caching.
    board_key = tuple(sorted(board[:3])) + tuple(board[3:])
    return _equity_cached(hole, board_key, n_opp, sims, (range_pct, strength_pct))


if __name__ == "__main__":
    import argparse
    import os

    p = argparse.ArgumentParser(description="Build the pre-flop equity table")
    p.add_argument("--sims", type=int, default=3000)
    p.add_argument("--processes", type=int, default=os.cpu_count())
    a = p.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    table = build_preflop_table(a.sims, processes=a.processes)
    PREFLOP_FILE.write_text(json.dumps(table))
    print(f"wrote {PREFLOP_FILE} ({len(table)} classes)")
