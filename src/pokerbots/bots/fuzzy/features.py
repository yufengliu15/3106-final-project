"""Observable betting context and research-inspired equity inputs for Bot B."""

from __future__ import annotations

from math import prod

from pokerbots.bots.fuzzy.showdown import ShowdownEstimate, selective_showdown
from pokerbots.core import ALL_IN, FOLD, Observation
from pokerbots.core.cards import RANKS, SUITS, hand_class, rank_of, suit_of
from pokerbots.core.equity import equity, hand_percentile
from pokerbots.core.situation import AGGRESSIVE, Situation
from pokerbots.opponents import PRIOR, OpponentStats

_STRAIGHT_WINDOWS: tuple[frozenset[int], ...] = tuple(
    frozenset(12 if r == -1 else r for r in range(lo, lo + 5))
    for lo in range(-1, 9)
)


def _with_prior(value: float, prior: float, rounds: int) -> float:
    return (rounds * value + 16 * prior) / (rounds + 16)


def _preflop_callers(obs: Observation, opponents: dict[int, OpponentStats], bettor: int) -> list[int]:
    """Opponents in the hand who have matched the bettor's preflop bet or gone all-in."""
    contribs = dict.fromkeys(obs.positions, 0.0)
    if len(obs.positions) > 1:
        contribs[obs.positions[0]] = 0.5
        contribs[obs.positions[1]] = 1.0
    allin_pids: set[int] = set()
    for pid, action, amount in obs.action_history:
        contribs[pid] += amount
        if action == ALL_IN:
            allin_pids.add(pid)
    bet_level = contribs[bettor]
    return [pid for pid in opponents if pid != bettor and (contribs[pid] >= bet_level - 1e-9 or pid in allin_pids)]


def estimated_equity(obs: Observation, sit: Situation, opponents: dict[int, OpponentStats],
                     stack_call: bool) -> tuple[float, ShowdownEstimate | None, int]:
    """Unconditional equity, action-conditioned showdown estimate, and active opponent count."""
    count = len(opponents)
    raw_equity = equity(obs.hole_cards, obs.community_cards, count)
    bettor = sit.last_aggressor
    if sit.to_call <= 0 or bettor not in opponents:
        estimate = (selective_showdown(obs.hole_cards, obs.community_cards, (1.0,) * count)
                    if stack_call else None)
        return raw_equity, estimate, count

    stats = opponents[bettor]
    if sit.street == 0:
        pfr = _with_prior(stats.pfr, PRIOR.pfr, stats.rounds)
        # Facing a 3-bet/4-bet narrows the bettor's range compared to an open raise.
        scale = 1.5 if sit.raises_preflop <= 1 else 1.0 / sit.raises_preflop
        fraction = scale * pfr
    else:
        vpip = _with_prior(stats.vpip, PRIOR.vpip, stats.rounds)
        aggression = min(_with_prior(stats.aggression, PRIOR.aggression, stats.rounds), 4.0)
        # Scale preflop entry frequency by postflop aggression (~0.49 at PRIOR),
        # narrowing when facing a postflop raise or check-raise.
        fraction = 0.15 + vpip * (0.65 + 0.22 * aggression)
        if sit.raises_this_street >= 2:
            fraction /= 1.0 + 0.5 * (sit.raises_this_street - 1)

    last_aggressive = next(
        (action for pid, action, _ in reversed(obs.action_history) if pid == bettor and action in AGGRESSIVE), None
    )
    if last_aggressive == ALL_IN:
        frequency = _with_prior(stats.allin_rate, PRIOR.allin_rate, stats.rounds)
        fraction = max(fraction, 1.6 * frequency)
    min_frac = 0.08 if (sit.street == 0 and sit.raises_preflop >= 2) else 0.14
    fraction = min(1.0, max(min_frac, fraction))

    if sit.street == 0:
        # Preflop pot_odds only prices active bettors/callers, not unacted players behind.
        callers = _preflop_callers(obs, opponents, bettor)
        caller_ranges = tuple(
            min(1.0, max(0.25, 1.2 * _with_prior(opponents[p].vpip, PRIOR.vpip, opponents[p].rounds)))
            for p in callers
        )
        ranges = (fraction,) + caller_ranges
    else:
        ranges = (fraction,) + (1.0,) * (count - 1)

    weighted = selective_showdown(obs.hole_cards, obs.community_cards, ranges)
    return raw_equity, weighted, len(ranges)


def opening_ratio(obs: Observation, sit: Situation) -> float:
    """Starting-hand percentile divided by the opening range at this seat."""
    opponents = len(sit.opponents_in_hand)
    players_behind = sum(pid in sit.opponents_in_hand
                         for pid in obs.positions[sit.seat + 1:] + obs.positions[:min(sit.seat, 2)])
    if sit.seat < 2:
        players_behind = int(sit.seat == 0 and obs.positions[1] in sit.opponents_in_hand)
    late = 1.0 - players_behind / max(1, opponents)
    # The tighter practice profile shrank the position-based range by 9%.
    opening_range = (0.14 + 0.18 * late + 0.09 * max(0, 4 - opponents)) / 1.10
    return hand_percentile(hand_class(obs.hole_cards)) / opening_range


def stack_call_price(obs: Observation, sit: Situation, loss_probability: float) -> float:
    """Price of a stack-capped call, with the bust penalty weighted by loss."""
    # Only matched contributions belong to pots the caller can win.
    contributions = dict.fromkeys(obs.positions, 0.0)
    for pid, _action, amount in obs.action_history:
        contributions[pid] += amount
    blinds_in_pot = min(1.5, max(0.0, obs.pot - sum(contributions.values())))
    contributions[obs.positions[0]] += min(0.5, blinds_in_pot)
    contributions[obs.positions[1]] += max(0.0, blinds_in_pot - 0.5)
    cap = contributions[obs.player_id] + sit.to_call
    unmatchable = sum(max(0.0, amount - cap) for amount in contributions.values())
    contestable = max(0.0, obs.pot - unmatchable)

    # TournamentConfig.k defaults to one starting stack of additional loss
    # when a hand ends in a bust. The observation exposes no custom k.
    bust_cost = (sit.my_stack + sit.invested) * loss_probability
    return (sit.to_call + bust_cost) / max(contestable + sit.to_call, 1e-9)


def fold_equity(sit: Situation, opponents: dict[int, OpponentStats]) -> float:
    """Estimated chance that a small raise wins the pot immediately."""
    if not opponents or sit.allin_opponents or len(opponents) > 2:
        return 0.0
    fe = prod(_with_prior(stats.fold_to_raise, PRIOR.fold_to_raise, stats.rounds)
              for stats in opponents.values())
    if sit.street > 0:
        # Opponents who reach showdown almost every VPIP round rarely fold postflop.
        for stats in opponents.values():
            sd = _with_prior(stats.showdown_rate, PRIOR.showdown_rate, stats.rounds)
            fe *= min(1.0, max(0.0, 1.0 - max(0.0, sd - 0.50) / 0.45))
    return fe


def is_stack_call(legal: dict[str, float]) -> bool:
    return legal.keys() == {FOLD, ALL_IN}


def postflop_position(sit: Situation) -> float:
    """Postflop positional advantage in [0, 1] from remaining actors."""
    active = max(1, len(sit.opponents_in_hand) - sit.allin_opponents)
    return min(1.0, max(0.0, 1.0 - sit.left_to_act / active))


def raise_commitment(legal: dict[str, float], sit: Situation) -> float:
    """Effective-stack share committed by the smallest legal raise above to_call."""
    raises = [cost for action, cost in legal.items()
              if action in AGGRESSIVE and cost > sit.to_call + 1e-9]
    if not raises:
        return 1.0
    eff = min(sit.my_stack, sit.effective_stack) if sit.opponents_in_hand else sit.my_stack
    return min(1.0, max(0.0, min(raises) / max(eff, 1e-9)))


def _straight_draw_ranks(hole_ranks: set[int], board_ranks: set[int]) -> set[int]:
    all_ranks = hole_ranks | board_ranks
    if any(w <= all_ranks for w in _STRAIGHT_WINDOWS):
        return set()
    missing: set[int] = set()
    for window in _STRAIGHT_WINDOWS:
        if len(window & all_ranks) == 4 and len(window & board_ranks) < 4:
            missing.update(window - all_ranks)
    return missing


def draw_potential(hole: tuple[str, str], board: tuple[str, ...]) -> float:
    """Normalized postflop draw outs in [0, 1] on flop and turn."""
    if len(board) not in (3, 4):
        return 0.0
    cards = hole + board
    known = set(cards)
    outs: set[str] = set()

    suit_counts = {s: sum(1 for c in cards if suit_of(c) == s) for s in SUITS}
    if max(suit_counts.values()) < 5:
        for suit, count in suit_counts.items():
            if count == 4 and any(suit_of(c) == suit for c in hole):
                outs.update(suit + r for r in RANKS if (suit + r) not in known)

    hole_ranks = {rank_of(c) for c in hole}
    board_ranks = {rank_of(c) for c in board}
    for r in _straight_draw_ranks(hole_ranks, board_ranks):
        outs.update(s + RANKS[r] for s in SUITS if (s + RANKS[r]) not in known)

    # Discount two live flop overcards conservatively (~3 clean outs) so air isn't overstated.
    overcard_bonus = 0.0
    if len(board) == 3 and len(hole_ranks) == 2 and not (hole_ranks & board_ranks) and min(hole_ranks) > max(board_ranks):
        overcard_bonus = 3.0

    return min(1.0, (len(outs) + overcard_bonus) / 12.0)
