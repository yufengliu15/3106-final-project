from __future__ import annotations

from pokerbots.bots.fuzzy.showdown import ShowdownEstimate, selective_showdown
from pokerbots.core import ALL_IN, FOLD, Observation
from pokerbots.core.cards import RANKS, SUITS, hand_class, rank_of, suit_of
from pokerbots.core.equity import equity, hand_percentile
from pokerbots.core.situation import AGGRESSIVE, Situation
from pokerbots.opponents import PRIOR, OpponentStats


def _straight_windows() -> tuple[frozenset[int], ...]:
    """Every set of 5 rank indexes that makes a straight (rank -1 is the ace)."""
    windows = []
    for low in range(-1, 9):
        ranks = set()
        for r in range(low, low + 5):
            ranks.add(12 if r == -1 else r)
        windows.append(frozenset(ranks))
    return tuple(windows)


_STRAIGHT_WINDOWS = _straight_windows()


def _with_prior(value: float, prior: float, rounds: int) -> float:
    return (rounds * value + 16 * prior) / (rounds + 16)


def _preflop_callers(obs: Observation, opponents: dict[int, OpponentStats], bettor: int) -> list[int]:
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
    callers = []
    for pid in opponents:
        if pid == bettor:
            continue
        if contribs[pid] >= bet_level - 1e-9 or pid in allin_pids:
            callers.append(pid)
    return callers


def _last_aggressive_action(obs: Observation, bettor: int) -> str | None:
    """The bettor's most recent bet or raise this hand, or None."""
    for pid, action, _amount in reversed(obs.action_history):
        if pid == bettor and action in AGGRESSIVE:
            return action
    return None


def estimated_equity(obs: Observation, sit: Situation, opponents: dict[int, OpponentStats],
                     stack_call: bool) -> tuple[float, ShowdownEstimate | None, int]:
    """Return (raw equity, range-weighted showdown estimate, number of opponents counted).

    When facing a bet, the bettor's range is narrowed using their stats.
    """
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

    if _last_aggressive_action(obs, bettor) == ALL_IN:
        frequency = _with_prior(stats.allin_rate, PRIOR.allin_rate, stats.rounds)
        fraction = max(fraction, 1.6 * frequency)
    min_frac = 0.08 if (sit.street == 0 and sit.raises_preflop >= 2) else 0.14
    fraction = min(1.0, max(min_frac, fraction))

    if sit.street == 0:
        # Preflop pot_odds only prices active bettors/callers, not unacted players behind.
        callers = _preflop_callers(obs, opponents, bettor)
        caller_ranges = []
        for p in callers:
            vpip = _with_prior(opponents[p].vpip, PRIOR.vpip, opponents[p].rounds)
            caller_ranges.append(min(1.0, max(0.25, 1.2 * vpip)))
        ranges = (fraction, *caller_ranges)
    else:
        ranges = (fraction,) + (1.0,) * (count - 1)

    weighted = selective_showdown(obs.hole_cards, obs.community_cards, ranges)
    return raw_equity, weighted, len(ranges)


def opening_ratio(obs: Observation, sit: Situation) -> float:
    opponents = len(sit.opponents_in_hand)
    players_behind = 0
    for pid in obs.positions[sit.seat + 1:] + obs.positions[:min(sit.seat, 2)]:
        if pid in sit.opponents_in_hand:
            players_behind += 1
    if sit.seat < 2:
        players_behind = int(sit.seat == 0 and obs.positions[1] in sit.opponents_in_hand)
    late = 1.0 - players_behind / max(1, opponents)
    # Dividing by 1.10 makes the position-based range about 9% tighter.
    opening_range = (0.14 + 0.18 * late + 0.09 * max(0, 4 - opponents)) / 1.10
    return hand_percentile(hand_class(obs.hole_cards)) / opening_range


def stack_call_price(obs: Observation, sit: Situation, loss_probability: float) -> float:
    # Only matched contributions belong to pots the caller can win.
    contributions = dict.fromkeys(obs.positions, 0.0)
    for pid, _action, amount in obs.action_history:
        contributions[pid] += amount
    blinds_in_pot = min(1.5, max(0.0, obs.pot - sum(contributions.values())))
    contributions[obs.positions[0]] += min(0.5, blinds_in_pot)
    contributions[obs.positions[1]] += max(0.0, blinds_in_pot - 0.5)
    cap = contributions[obs.player_id] + sit.to_call
    over_cap = []
    for amount in contributions.values():
        over_cap.append(max(0.0, amount - cap))
    unmatchable = sum(over_cap)
    contestable = max(0.0, obs.pot - unmatchable)

    # TournamentConfig.k defaults to one starting stack of additional loss
    # when a hand ends in a bust. The observation exposes no custom k.
    bust_cost = (sit.my_stack + sit.invested) * loss_probability
    return (sit.to_call + bust_cost) / max(contestable + sit.to_call, 1e-9)


def fold_equity(sit: Situation, opponents: dict[int, OpponentStats]) -> float:
    if not opponents or sit.allin_opponents or len(opponents) > 2:
        return 0.0
    fe = 1
    for stats in opponents.values():
        fe *= _with_prior(stats.fold_to_raise, PRIOR.fold_to_raise, stats.rounds)
    if sit.street > 0:
        # Opponents who reach showdown almost every VPIP round rarely fold postflop.
        for stats in opponents.values():
            sd = _with_prior(stats.showdown_rate, PRIOR.showdown_rate, stats.rounds)
            fe *= min(1.0, max(0.0, 1.0 - max(0.0, sd - 0.50) / 0.45))
    return fe


def is_stack_call(legal: dict[str, float]) -> bool:
    return legal.keys() == {FOLD, ALL_IN}


def postflop_position(sit: Situation) -> float:
    active = max(1, len(sit.opponents_in_hand) - sit.allin_opponents)
    return min(1.0, max(0.0, 1.0 - sit.left_to_act / active))


def raise_commitment(legal: dict[str, float], sit: Situation) -> float:
    raises = []
    for action, cost in legal.items():
        if action in AGGRESSIVE and cost > sit.to_call + 1e-9:
            raises.append(cost)
    if not raises:
        return 1.0
    eff = min(sit.my_stack, sit.effective_stack) if sit.opponents_in_hand else sit.my_stack
    return min(1.0, max(0.0, min(raises) / max(eff, 1e-9)))


def _straight_draw_ranks(hole_ranks: set[int], board_ranks: set[int]) -> set[int]:
    all_ranks = hole_ranks | board_ranks
    for window in _STRAIGHT_WINDOWS:
        if window <= all_ranks:
            return set()  # already a straight
    missing: set[int] = set()
    for window in _STRAIGHT_WINDOWS:
        if len(window & all_ranks) == 4 and len(window & board_ranks) < 4:
            missing.update(window - all_ranks)
    return missing


def _flush_outs(hole: tuple[str, str], cards: tuple[str, ...]) -> set[str]:
    """Cards that complete a flush draw that uses at least one hole card."""
    suit_counts = dict.fromkeys(SUITS, 0)
    for card in cards:
        suit_counts[suit_of(card)] += 1
    outs: set[str] = set()
    if max(suit_counts.values()) >= 5:
        return outs  # already a flush
    hole_suits = {suit_of(hole[0]), suit_of(hole[1])}
    for suit, count in suit_counts.items():
        if count == 4 and suit in hole_suits:
            for r in RANKS:
                if suit + r not in cards:
                    outs.add(suit + r)
    return outs


def draw_potential(hole: tuple[str, str], board: tuple[str, ...]) -> float:
    """Rough 0 to 1 score for how many outs the hand has on the flop or turn."""
    if len(board) not in (3, 4):
        return 0.0
    cards = hole + board
    outs = _flush_outs(hole, cards)

    hole_ranks = {rank_of(hole[0]), rank_of(hole[1])}
    board_ranks = set()
    for card in board:
        board_ranks.add(rank_of(card))
    for r in _straight_draw_ranks(hole_ranks, board_ranks):
        for suit in SUITS:
            if suit + RANKS[r] not in cards:
                outs.add(suit + RANKS[r])

    # Discount two live flop overcards conservatively (~3 clean outs) so air isn't overstated.
    overcard_bonus = 0.0
    if len(board) == 3 and len(hole_ranks) == 2 and not (hole_ranks & board_ranks) and min(hole_ranks) > max(board_ranks):
        overcard_bonus = 3.0

    return min(1.0, (len(outs) + overcard_bonus) / 12.0)
