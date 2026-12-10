"""Layers 0 and 1 of Bot A: numbers about the hand, then discrete facts.

Layer 0 computes equities, probabilities and the EV of every legal action.
Layer 1 turns those numbers into simple labels (edge, depth, villain type,
fold equity, ...) that the rules in rules.py can test.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, replace
from math import inf

from pokerbots.core import ALL_IN, CALL, CHECK, FOLD, RAISE_HALF_POT, RAISE_POT, Observation
from pokerbots.core.cards import hand_class
from pokerbots.core.equity import equity_after_action, hand_percentile
from pokerbots.core.situation import Situation
from pokerbots.opponents import PRIOR, OpponentStats

STREET_NAMES = ("preflop", "flop", "turn", "river")
POSITION_FROM_BUTTON = ("BTN", "CO", "HJ", "LJ", "MP", "UTG+2", "UTG+1", "UTG")
TIERS = (("premium", 0.05), ("strong", 0.10), ("playable", 0.20), ("speculative", 0.50))
TIER_RANK = {"premium": 0, "strong": 1, "playable": 2, "speculative": 3, "trash": 4}

SHRINK_K = 16.0            # sample shrinkage: w = n / (n + k)
SHOVE_K = 4.0              # all-in rate shrinks faster: a few shoves are already strong evidence
MIN_ROUNDS = 20            # villain_type is "unknown" below this many tracked rounds
SHORT_BB = 15.0
DEEP_BB = 60.0
EDGE_BIG = 0.15
EDGE_BIG_VS_STATION = 0.08  # stations pay off thinner value
FE_HIGH = 0.6
FE_LOW = 0.2
OPEN_VALUE_SHARE = 1 / 3    # preflop unopened: top third of the opening range is "big"
LOOSE_OPEN = 0.48          # 48% of combos beat a random hand heads-up: open them when a loose
                           # player (plays half its hands or more) is still in the hand
LOOSE_MIN_ROUNDS = 7       # loose players show themselves fast; their chips go to whoever plays them first
LOOSE_VPIP = 0.5
BUST_K = 1.0                # TournamentConfig.k default; the observation does not expose k
# Post-flop, the villain's action narrows their range by made-hand strength on this
# board: the share of their starting-hand range they still hold after the action.
ACTION_STRENGTH = {"bet": 0.5, "raise": 0.3, "reraise": 0.2, "all-in": 0.15}
SHOWN_PRIOR = 0.56          # population share of turn/river shoves shown two pair or better
SHOWN_K = 4.0               # shrinkage of a seat's own shown shoves toward SHOWN_PRIOR


@dataclass(frozen=True)
class Numbers:
    """Layer 0: the numbers behind one decision. Amounts are in big blinds."""

    pot: float            # winnable pot (winnable_pot): chips past what we can match left out
    to_call: float
    pot_odds: float
    price: float          # pot odds when facing a bet, fair share (1 / players) when not
    equity: float         # W: vs the villain's range
    calling_equity: float  # Wc: vs the part of the range that calls a raise up to pot size
    calling_equity_big: float  # vs the part that calls an overbet / all-in (tighter post-flop)
    reraise_equity: float  # vs the villain's re-raising range
    contestants: float    # expected opponents who reach showdown: acted ones count 1, yet-to-act ones their vpip
    behind: float         # expected callers among opponents yet to act this hand
    realization: float    # eta
    fold_all: float       # P(every opponent folds to a raise)
    call_p: float         # P(the raise is called), given not everyone folds
    raise_p: float        # P(the raise is re-raised)
    percentile: float     # starting-hand percentile (0 = AA)
    open_range: float     # preflop opening range at this seat
    roll: float           # seeded uniform [0, 1) for this decision
    ev: dict[str, float]  # EV in bb of every legal action


@dataclass(frozen=True)
class Facts:
    """Layer 1: discrete labels the rules test, plus the numbers they came from."""

    street: str
    position: str
    facing: str           # nothing / bet / raise / reraise / all-in
    pot_type: str         # heads-up / multiway
    depth: str            # short / medium / deep
    initiative: bool
    hand_tier: str | None  # preflop only
    edge: str             # big / thin / negative
    edge_value: float
    edge_cut: float
    villain: int | None
    villain_type: str
    villain_range: float
    villain_strength: float | None  # post-flop share of the range kept after the action
    fold_equity: str      # high / medium / low
    n: Numbers


def decision_roll(obs: Observation) -> float:
    """A repeatable pseudo-random number in [0, 1) for this exact decision."""
    key = repr((obs.game_id, obs.rotation_id, obs.round_id, obs.player_id, len(obs.action_history)))
    return zlib.crc32(key.encode()) / 2**32


def _mix_with_prior(s: OpponentStats, name: str) -> float:
    """Blend one observed stat with the population prior, weighted by sample size."""
    k = SHOVE_K if name == "allin_rate" else SHRINK_K
    w = s.rounds / (s.rounds + k)
    return w * getattr(s, name) + (1 - w) * getattr(PRIOR, name)


def shrink(s: OpponentStats) -> OpponentStats:
    """Pull every stat toward PRIOR; players with few rounds move the most."""
    return OpponentStats(
        vpip=_mix_with_prior(s, "vpip"),
        pfr=_mix_with_prior(s, "pfr"),
        aggression=_mix_with_prior(s, "aggression"),
        fold_to_raise=_mix_with_prior(s, "fold_to_raise"),
        allin_rate=_mix_with_prior(s, "allin_rate"),
        showdown_rate=_mix_with_prior(s, "showdown_rate"),
        rounds=s.rounds,
        call_to_raise=_mix_with_prior(s, "call_to_raise"),
        raise_to_raise=_mix_with_prior(s, "raise_to_raise"),
    )


def villain_type(raw: OpponentStats) -> str:
    """Name the player's style. The checks are in priority order; the first match wins."""
    if raw.rounds < MIN_ROUNDS:
        style = "unknown"
    elif raw.allin_rate > 0.3:
        style = "maniac"
    elif raw.vpip < 0.15:
        style = "nit"
    elif raw.vpip < 0.25 and raw.aggression > 1.5:
        style = "TAG"
    elif raw.vpip >= 0.25 and raw.aggression > 1.5:
        style = "LAG"
    elif raw.vpip >= 0.25 and raw.call_to_raise > 0.6:
        style = "station"
    else:
        style = "regular"
    return style


def is_loose(raw: OpponentStats) -> bool:
    return raw.rounds >= LOOSE_MIN_ROUNDS and raw.vpip >= LOOSE_VPIP


def position_name(sit: Situation) -> str:
    if sit.seat == 0:
        return "SB"
    if sit.seat == 1 and sit.n_players > 2:
        return "BB"
    index = min(sit.seats_to_button, len(POSITION_FROM_BUTTON) - 1)
    return POSITION_FROM_BUTTON[index]


def opening_range(sit: Situation) -> float:
    """Share of starting hands to open from this seat (wider near the button)."""
    if sit.seat == 0:
        return 0.30
    if sit.seat == 1:
        return 0.40
    return 0.40 - 0.30 * min(sit.seats_to_button, 7) / 7


def facing(obs: Observation, sit: Situation) -> str:
    """What we face: nothing, bet, raise, reraise or all-in."""
    if sit.to_call <= 0:
        return "nothing"
    # "all-in" only when the shove set the price we face. A shove smaller than the
    # current bet (e.g. 0.01bb) is just a cheap side stake; the decision stays an
    # ordinary bet / raise against the players still behind.
    if sit.facing_allin and _shove_set_price(obs, sit):
        return "all-in"
    # analyse() counts the first post-flop bet as a raise; pre-flop the blind is the bet.
    raises = sit.raises_this_street
    if sit.street != 0:
        raises -= 1
    if raises <= 0:
        return "bet"
    if raises == 1:
        return "raise"
    return "reraise"


def _shove_set_price(obs: Observation, sit: Situation) -> bool:
    """True if the last aggressor's most recent action was an all-in."""
    aggressor = sit.last_aggressor
    if aggressor is None:
        return False
    for player, action, _amount in reversed(obs.action_history):
        if player == aggressor:
            return action == ALL_IN
    return False


def in_position(obs: Observation, sit: Situation) -> bool:
    """True if every opponent still in the hand acts before us."""
    for player in sit.opponents_in_hand:
        if obs.positions.index(player) >= sit.seat:
            return False
    return True


def realization(obs: Observation, sit: Situation) -> float:
    """eta: how much of our raw equity we expect to actually win."""
    if sit.street == 3 or in_position(obs, sit):
        return 1.0
    if len(sit.opponents_in_hand) > 1:
        return 0.75
    return 0.85


def pick_villain(sit: Situation, shrunk: dict[int, OpponentStats]) -> int | None:
    """The opponent we model: the bettor if we face a bet, else the most likely caller."""
    if not shrunk:
        return None
    if sit.to_call > 0 and sit.last_aggressor in shrunk:
        return sit.last_aggressor
    best = None
    for player in sorted(shrunk):
        if best is None or shrunk[player].call_to_raise > shrunk[best].call_to_raise:
            best = player
    return best


def villain_range(sit: Situation, villain: int | None, shrunk: dict[int, OpponentStats]) -> float:
    """Share of starting hands the villain can still hold."""
    if villain is None:
        return 1.0
    s = shrunk[villain]
    raised = villain in (sit.last_aggressor, sit.preflop_aggressor)
    pct = s.pfr if raised else s.vpip
    if not raised and sit.raises_preflop > 0:
        pct *= 1.0 - s.fold_to_raise
    if sit.street == 0 and sit.facing_allin and villain == sit.last_aggressor:
        pct = max(pct, s.allin_rate)
    return min(max(pct, 0.05), 1.0)


def villain_strength(sit: Situation, facing_: str, villain: int | None, shrunk: dict[int, OpponentStats],
                     shown: dict[int, tuple[int, int]]) -> float | None:
    """Post-flop: share of the villain's range that is still left after their action."""
    if sit.street == 0 or villain is None or facing_ not in ACTION_STRENGTH:
        return None
    s = shrunk[villain]
    pct = ACTION_STRENGTH[facing_]
    if facing_ == "all-in":
        strong, n = shown.get(villain, (0, 0))
        p_strong = (strong + SHOWN_K * SHOWN_PRIOR) / (n + SHOWN_K)
        return min(pct * (1 - p_strong) / (1 - SHOWN_PRIOR), 1.0)
    if facing_ in ("raise", "reraise"):
        return min(max(pct, s.raise_to_raise), 1.0)
    return pct


def _bust_cost(sit: Situation, risked: float, lose_p: float) -> float:
    """Expected tournament penalty for busting when we risk our whole stack."""
    if risked < sit.my_stack - 1e-9 or sit.effective_stack < sit.my_stack - 1e-9:
        return 0.0
    return lose_p * BUST_K * (sit.my_stack + sit.invested)


def _raise_ev(sit: Situation, n: Numbers, b: float) -> float:
    """EV of raising to a total cost of b: everyone folds, someone calls, or someone re-raises."""
    pot = n.pot
    c = n.to_call
    eta = n.realization
    v = min(max(b - c, 0.0), max(sit.effective_stack - c, 0.0))   # what a caller adds
    big = b > c + pot + c + 1e-9                                  # more than a pot-sized raise
    win_c = eta * (n.calling_equity_big if big else n.calling_equity)
    k = max(1.0, n.contestants)                                   # expected callers, each adds v
    called = win_c * (pot + b + k * v) - b - _bust_cost(sit, b, 1 - win_c)

    x = min(pot + b + v, max(sit.effective_stack - b, 0.0))       # pot-sized re-raise, capped
    call_p = n.call_p
    raise_p = n.raise_p
    if x <= 1e-9:
        call_p = call_p + raise_p
        raise_p = 0.0
    win_r = eta * n.reraise_equity
    call_rr = win_r * (pot + b + v + 2 * x) - x - _bust_cost(sit, b + x, 1 - win_r)
    v_rr = -b + max(0.0, call_rr)
    return n.fold_all * pot + call_p * called + raise_p * v_rr


def action_ev(sit: Situation, n: Numbers, action: str, cost: float) -> float:
    """EV in bb of one legal action that costs `cost`."""
    if action == FOLD:
        return 0.0
    if action == CHECK:
        return n.realization * n.equity * n.pot
    if action == CALL or (action == ALL_IN and cost <= n.to_call + 1e-9):
        win = n.realization * n.equity
        return win * (n.pot + cost + n.behind * cost) - cost - _bust_cost(sit, cost, 1 - win)
    return _raise_ev(sit, n, cost)


def winnable_pot(obs: Observation, sit: Situation) -> float:
    """The pot, minus chips from bigger stacks that we could never win."""
    pos = obs.positions
    contrib = {}
    for player in pos:
        contrib[player] = 0.0
    if len(pos) > 1:
        contrib[pos[0]] = 0.5
        contrib[pos[1]] = 1.0
    for player, _action, amount in obs.action_history:
        contrib[player] += amount
    cap = sit.invested + sit.my_stack
    capped = []
    for amount in contrib.values():
        capped.append(min(amount, cap))
    return min(sum(capped), sit.pot)


def _expected_opponents(obs: Observation, sit: Situation,
                        shrunk: dict[int, OpponentStats]) -> tuple[float, float, int]:
    """Return (contestants, behind, n_opp).

    Folded players are already out of opponents_in_hand. Players who have not acted
    yet mostly fold, so each counts as their vpip, not as a sure showdown opponent.
    """
    acted = set()
    for player, _action, _amount in obs.action_history:
        acted.add(player)
    stays = []
    behind_stays = []
    for player in sit.opponents_in_hand:
        if player in acted:
            stays.append(1.0)
        else:
            stays.append(shrunk[player].vpip)
            behind_stays.append(shrunk[player].vpip)
    contestants = sum(stays)
    behind = sum(behind_stays)
    n_opp = max(1, round(contestants)) if sit.opponents_in_hand else 0
    return contestants, behind, n_opp


def _can_raise(obs: Observation, sit: Situation) -> bool:
    legal = dict(obs.legal_actions)
    for action in (RAISE_HALF_POT, RAISE_POT, ALL_IN):
        if action in legal and legal[action] > sit.to_call + 1e-9:
            return True
    return False


def _raise_equities(obs: Observation, n_opp: int, v_range: float,
                    strength: float | None, vs: OpponentStats) -> tuple[float, float, float]:
    """Equity against the parts of the range that call a raise, call an overbet, or re-raise."""
    board = obs.community_cards
    hole = obs.hole_cards
    if board:
        # Post-flop the caller keeps the part of their range strong enough on this board: the
        # (1 - fold_to_raise) share for a normal raise, about half that for an overbet or
        # all-in (never under the all-in default), so a station still calls wide.
        limit = strength or 1.0
        keep = 1.0 - vs.fold_to_raise
        wc = equity_after_action(hole, board, n_opp, v_range, min(limit, keep))
        big_keep = max(keep / 2, ACTION_STRENGTH["all-in"])
        wc_big = equity_after_action(hole, board, n_opp, v_range, min(limit, big_keep))
        wr = equity_after_action(hole, board, n_opp, v_range, min(limit, ACTION_STRENGTH["reraise"]))
        return wc, wc_big, wr
    wc = equity_after_action(hole, board, n_opp, v_range * (1 - vs.fold_to_raise), None)
    wr = equity_after_action(hole, board, n_opp, v_range * vs.raise_to_raise, None)
    return wc, wc, wr


def _numbers(obs: Observation, sit: Situation, shrunk: dict[int, OpponentStats],
             villain: int | None, strength: float | None) -> Numbers:
    contestants, behind, n_opp = _expected_opponents(obs, sit, shrunk)
    v_range = villain_range(sit, villain, shrunk)
    w = equity_after_action(obs.hole_cards, obs.community_cards, n_opp, v_range, strength)
    vs = shrunk[villain] if villain is not None else PRIOR
    if _can_raise(obs, sit) and n_opp:
        wc, wc_big, wr = _raise_equities(obs, n_opp, v_range, strength, vs)
    else:
        wc = wc_big = wr = w

    if sit.allin_opponents:
        fold_all = 0.0
    else:
        fold_all = 1
        for player in sit.opponents_in_hand:
            fold_all *= shrunk[player].fold_to_raise

    cont = vs.call_to_raise + vs.raise_to_raise
    share = vs.call_to_raise / cont if cont > 0 else 1.0
    pot = winnable_pot(obs, sit)
    if sit.to_call > 0:
        pot_odds = sit.to_call / (pot + sit.to_call)
        price = pot_odds
    else:
        pot_odds = 0.0
        price = 1 / (n_opp + 1)

    n = Numbers(
        pot=pot, to_call=sit.to_call, pot_odds=pot_odds, price=price,
        equity=w, calling_equity=wc, calling_equity_big=wc_big, reraise_equity=wr,
        realization=realization(obs, sit),
        fold_all=fold_all, call_p=(1 - fold_all) * share, raise_p=(1 - fold_all) * (1 - share),
        contestants=contestants, behind=behind,
        percentile=hand_percentile(hand_class(obs.hole_cards)),
        open_range=opening_range(sit), roll=decision_roll(obs), ev={},
    )
    # The EV of each action needs the other numbers, so it is filled in last.
    ev = {}
    for action, cost in obs.legal_actions:
        ev[action] = action_ev(sit, n, action, cost)
    return replace(n, ev=ev)


def _edge(sit: Situation, n: Numbers, v_type: str) -> tuple[str, float, float]:
    """Return (label, value, cut): how far ahead of the price our hand is."""
    if sit.street == 0 and sit.raises_preflop == 0:
        value = n.open_range - n.percentile
        cut = n.open_range * (1 - OPEN_VALUE_SHARE)
    else:
        value = n.realization * n.equity - n.price
        cut = EDGE_BIG_VS_STATION if v_type == "station" else EDGE_BIG
    if value > cut:
        label = "big"
    elif value > 0:
        label = "thin"
    else:
        label = "negative"
    return label, value, cut


def _hand_tier(percentile: float) -> str:
    for name, top in TIERS:
        if percentile <= top:
            return name
    return "trash"


def _depth(effective_stack: float) -> str:
    if effective_stack < SHORT_BB:
        return "short"
    if effective_stack > DEEP_BB:
        return "deep"
    return "medium"


def _fold_equity(fold_all: float) -> str:
    if fold_all >= FE_HIGH:
        return "high"
    if fold_all < FE_LOW:
        return "low"
    return "medium"


def build_facts(obs: Observation, sit: Situation, stats: dict[int, OpponentStats],
                shown: dict[int, tuple[int, int]] | None = None) -> Facts:
    """Run layers 0 and 1 for one decision."""
    shrunk = {}
    for player, s in stats.items():
        shrunk[player] = shrink(s)
    villain = pick_villain(sit, shrunk)
    v_range = villain_range(sit, villain, shrunk)
    v_type = villain_type(stats[villain]) if villain is not None else "unknown"
    facing_ = facing(obs, sit)
    strength = villain_strength(sit, facing_, villain, shrunk, shown or {})
    n = _numbers(obs, sit, shrunk, villain, strength)

    if sit.street == 0:
        for player in sit.opponents_in_hand:
            if is_loose(stats[player]):
                n = replace(n, open_range=max(n.open_range, LOOSE_OPEN))
                break

    edge, edge_value, edge_cut = _edge(sit, n, v_type)
    tier = _hand_tier(n.percentile) if sit.street == 0 else None
    pot_type = "heads-up" if len(sit.opponents_in_hand) <= 1 else "multiway"
    return Facts(
        street=STREET_NAMES[sit.street], position=position_name(sit), facing=facing_,
        pot_type=pot_type, depth=_depth(sit.effective_stack),
        initiative=sit.i_was_aggressor, hand_tier=tier,
        edge=edge, edge_value=edge_value, edge_cut=edge_cut,
        villain=villain, villain_type=v_type, villain_range=v_range, villain_strength=strength,
        fold_equity=_fold_equity(n.fold_all), n=n,
    )


def cap_for(intent: str, sit: Situation, legal: dict[str, float]) -> float:
    """Most we are willing to put in for this intent."""
    c = sit.to_call
    pot = sit.pot
    if intent == "fold":
        return 0.0
    if intent == "check_call":
        return c
    if intent == "bluff":
        return legal.get(RAISE_HALF_POT, c + (pot + c) / 2)
    return inf  # value / shove: the whole stack
