"""Opponent modelling: simple per-player statistics over a sliding window of rounds."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from pokerbots.core import ALL_IN, CALL, FOLD, RAISE_HALF_POT, RAISE_POT, RoundLog

AGGRESSIVE = (RAISE_HALF_POT, RAISE_POT, ALL_IN)


@dataclass(frozen=True)
class OpponentStats:
    """Statistics about one opponent. Rates are between 0 and 1.

    vpip:          share of rounds they put chips in voluntarily pre-flop
    pfr:           share of rounds they raised pre-flop
    aggression:    raises divided by calls
    fold_to_raise: when facing a raise, how often they fold
    allin_rate:    share of rounds they went all-in
    showdown_rate: showdowns divided by vpip rounds
    rounds:        number of rounds the stats are based on
    call_to_raise / raise_to_raise: when facing a raise, how often they call / re-raise
    """

    vpip: float
    pfr: float
    aggression: float
    fold_to_raise: float
    allin_rate: float
    showdown_rate: float
    rounds: int
    # After `rounds` with defaults so positional construction (bots/ml) keeps working.
    call_to_raise: float = 0.35
    raise_to_raise: float = 0.15


# Population priors: used for unseen players and by bots with the opponent
# model switched off. Roughly an average table of the scripted pool.
# fold_to_raise + call_to_raise + raise_to_raise = 1.
PRIOR = OpponentStats(vpip=0.35, pfr=0.2, aggression=1.5, fold_to_raise=0.5,
                      allin_rate=0.1, showdown_rate=0.4, rounds=0,
                      call_to_raise=0.35, raise_to_raise=0.15)


@dataclass(frozen=True)
class _RoundRecord:
    vpip: bool
    pfr: bool
    raises: int
    calls: int
    faced_raise: int
    folded_to_raise: int
    called_raise: int
    reraised: int
    allin: bool
    showdown: bool


@dataclass
class _RoundCounts:
    """Counters for one player while we read through one round."""

    vpip: bool = False
    pfr: bool = False
    raises: int = 0
    calls: int = 0
    faced: int = 0
    folded_to_raise: int = 0
    called_raise: int = 0
    reraised: int = 0
    allin: bool = False


@dataclass
class _Totals:
    """Sums over all the records kept for one player."""

    vpip: int = 0
    pfr: int = 0
    raises: int = 0
    calls: int = 0
    faced: int = 0
    folded_to_raise: int = 0
    called_raise: int = 0
    reraised: int = 0
    allin: int = 0
    showdown: int = 0


def _count_response(r: _RoundCounts, action: str) -> None:
    """Record how a player answered a raise."""
    if action == FOLD:
        r.folded_to_raise += 1
    elif action == CALL:
        r.called_raise += 1
    elif action in AGGRESSIVE:
        r.reraised += 1


def _count_action(r: _RoundCounts, street: str, action: str) -> None:
    if action in AGGRESSIVE:
        r.raises += 1
        if action == ALL_IN:
            r.allin = True
        if street == "preflop":
            r.vpip = True
            r.pfr = True
    elif action == CALL:
        r.calls += 1
        if street == "preflop":
            r.vpip = True


def _add_record(t: _Totals, rec: _RoundRecord) -> None:
    t.vpip += rec.vpip
    t.pfr += rec.pfr
    t.raises += rec.raises
    t.calls += rec.calls
    t.faced += rec.faced_raise
    t.folded_to_raise += rec.folded_to_raise
    t.called_raise += rec.called_raise
    t.reraised += rec.reraised
    t.allin += rec.allin
    t.showdown += rec.showdown


class OpponentTracker:
    """Keeps the last `window` rounds of every player and turns them into OpponentStats."""

    def __init__(self, window: int = 50) -> None:
        self.window = window
        self._records: dict[int, deque[_RoundRecord]] = {}

    def reset(self) -> None:
        self._records.clear()

    def update(self, log: RoundLog) -> None:
        """Add one finished round to every player's history."""
        per: dict[int, _RoundCounts] = {}
        for pid in log.positions:
            per[pid] = _RoundCounts()

        street = None
        raised_by: set[int] = set()
        for pid, st, action, _amount in log.actions:
            if st != street:
                street = st
                raised_by = set()
            if pid not in per:
                per[pid] = _RoundCounts()
            r = per[pid]
            # Facing a raise means someone other than this player raised on this street.
            if raised_by - {pid}:
                r.faced += 1
                _count_response(r, action)
            if action in AGGRESSIVE:
                raised_by.add(pid)
            _count_action(r, st, action)

        for pid, r in per.items():
            rec = _RoundRecord(r.vpip, r.pfr, r.raises, r.calls, r.faced, r.folded_to_raise,
                               r.called_raise, r.reraised, r.allin, pid in log.showdown_cards)
            if pid not in self._records:
                self._records[pid] = deque(maxlen=self.window)
            self._records[pid].append(rec)

    def stats(self, player_id: int) -> OpponentStats:
        """Stats for one player, or PRIOR if we have never seen them."""
        recs = self._records.get(player_id)
        if not recs:
            return PRIOR
        n = len(recs)
        t = _Totals()
        for rec in recs:
            _add_record(t, rec)

        aggression = t.raises / t.calls if t.calls else float(min(t.raises, 10))
        if t.faced:
            fold_to_raise = t.folded_to_raise / t.faced
            call_to_raise = t.called_raise / t.faced
            raise_to_raise = t.reraised / t.faced
        else:
            fold_to_raise = PRIOR.fold_to_raise
            call_to_raise = PRIOR.call_to_raise
            raise_to_raise = PRIOR.raise_to_raise
        showdown_rate = t.showdown / t.vpip if t.vpip else 0.0

        return OpponentStats(
            vpip=t.vpip / n,
            pfr=t.pfr / n,
            aggression=aggression,
            fold_to_raise=fold_to_raise,
            allin_rate=t.allin / n,
            showdown_rate=showdown_rate,
            rounds=n,
            call_to_raise=call_to_raise,
            raise_to_raise=raise_to_raise,
        )
