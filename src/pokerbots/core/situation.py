"""Rebuild the state of the hand (street, bets, raises, stacks) from an Observation."""

from __future__ import annotations

from dataclasses import dataclass

from pokerbots.core import ALL_IN, CALL, CHECK, FOLD, RAISE_HALF_POT, RAISE_POT, Observation

AGGRESSIVE = (RAISE_HALF_POT, RAISE_POT, ALL_IN)
STREET_OF_BOARD = {0: 0, 3: 1, 4: 2, 5: 3}


@dataclass(frozen=True)
class Situation:
    """A summary of the hand from our point of view. Amounts are in bb."""

    street: int                 # 0 pre-flop .. 3 river
    n_players: int              # live players at the table
    seat: int                   # our index in positions (0 = SB, last = button)
    seats_to_button: int        # 0 = we are the button
    opponents_in_hand: tuple[int, ...]  # not folded, excluding us
    allin_opponents: int
    left_to_act: int            # opponents still to act after us this street
    pot: float
    to_call: float
    pot_odds: float             # to_call / (pot + to_call)
    my_stack: float
    effective_stack: float      # min(our stack, biggest stack of an opponent in hand)
    spr: float                  # effective stack / pot
    raises_this_street: int
    raises_preflop: int
    last_aggressor: int | None  # player ID of the last raiser this street
    preflop_aggressor: int | None
    i_was_aggressor: bool       # we made the last raise of the previous street
    facing_allin: bool
    invested: float             # our chips in the pot this hand


@dataclass
class _Replay:
    """What we learn by replaying the action history."""

    folded: set[int]
    allin: set[int]
    street: int
    bet: dict[int, float]                # chips put in on the current street
    raises: dict[int, int]               # number of raises on each street
    last_aggressor: dict[int, int | None]  # last raiser on each street


def _street_done(pos, folded, allin, bet, acted) -> bool:
    """True when the betting round is over."""
    still_in = 0
    for p in pos:
        if p not in folded:
            still_in += 1
    if still_in <= 1:
        return True
    top = 0.0
    for i, p in enumerate(pos):
        amount = bet.get(p, 0.0)
        if i == 0 or amount > top:
            top = amount
    for p in pos:
        if p in folded or p in allin:
            continue
        if p not in acted or abs(bet.get(p, 0.0) - top) >= 1e-9:
            return False
    return True


def _highest_other_bet(bet: dict[int, float], pid: int) -> float:
    """Biggest bet on this street by anyone other than pid (0 if nobody else bet)."""
    if len(bet) <= 1:
        return 0.0
    top = None
    for player, amount in bet.items():
        if player != pid and (top is None or amount > top):
            top = amount
    return top


def _replay(obs: Observation, blinds: dict[int, float], allin: set[int]) -> _Replay:
    """Walk through the action history street by street."""
    pos = obs.positions
    folded: set[int] = set()
    street = 0
    bet = dict(blinds)
    acted: set[int] = set()
    raises = {0: 0, 1: 0, 2: 0, 3: 0}
    last_agg: dict[int, int | None] = {0: None, 1: None, 2: None, 3: None}

    for pid, action, amount in obs.action_history:
        bet[pid] = bet.get(pid, 0.0) + amount
        if action == FOLD:
            folded.add(pid)
        elif action in AGGRESSIVE:
            if bet[pid] > _highest_other_bet(bet, pid) + 1e-9:
                raises[street] += 1
                last_agg[street] = pid
                acted = set()
            if action == ALL_IN:
                allin.add(pid)
        acted.add(pid)
        if _street_done(pos, folded, allin, bet, acted) and street < 3:
            street += 1
            bet = {}
            acted = set()

    # The board is the final word on which street we are on.
    street = STREET_OF_BOARD.get(len(obs.community_cards), street)
    return _Replay(folded, allin, street, bet, raises, last_agg)


def _count_left_to_act(obs: Observation, seat: int, in_hand, replay: _Replay) -> int:
    """Opponents who still have to act after us on this street."""
    n = len(obs.positions)
    bet = replay.bet
    # Post-flop the order is index 0..n-1; pre-flop it starts at index 2 and the blinds act last.
    if replay.street > 0:
        order = list(range(n))
    else:
        order = []
        for i in range(n):
            order.append((2 + i) % n)
    my_turn = order.index(seat)
    after = []
    for i in order[my_turn + 1:]:
        after.append(obs.positions[i])
    top = max(bet.values()) if bet else 0.0

    left = 0
    for p in in_hand:
        if p in replay.allin:
            continue
        if p in after or abs(bet.get(p, 0.0) - top) > 1e-9:
            left += 1
    return left


def _amount_to_call(obs: Observation) -> float:
    names = []
    for action, _cost in obs.legal_actions:
        names.append(action)
    to_call = 0.0
    for action, cost in obs.legal_actions:
        if action == CALL:
            to_call = cost
        elif action == ALL_IN and CALL not in names and CHECK not in names:
            to_call = cost  # short all-in call
    return to_call


def _effective_stack(my_stack: float, my_bet: float, in_hand, stacks_now, bet) -> float:
    """Our stack, capped at what the biggest opponent still in the hand can match."""
    if not in_hand:
        return my_stack
    opp_max = None
    for p in in_hand:
        total = stacks_now[p] + bet.get(p, 0.0)
        if opp_max is None or total > opp_max:
            opp_max = total
    return min(my_stack, max(opp_max - my_bet, 0.0))


def analyse(obs: Observation) -> Situation:
    """Build the Situation for the player in `obs`."""
    pos = obs.positions
    n = len(pos)
    me = obs.player_id
    seat = pos.index(me)

    stacks_now = {}
    for i, p in enumerate(pos):
        stacks_now[p] = obs.stacks[i]
    contrib_total = {}
    for p in pos:
        contrib_total[p] = 0.0
    for pid, _action, amount in obs.action_history:
        contrib_total[pid] += amount

    # Blinds are not in the history. A blind can be short if the stack was tiny.
    blinds = {pos[0]: 0.5, pos[1]: 1.0} if n > 1 else {}
    start = {}
    for p in pos:
        start[p] = stacks_now[p] + contrib_total[p] + blinds.get(p, 0.0)
    for p in list(blinds):
        blinds[p] = min(blinds[p], start[p])

    allin: set[int] = set()
    for p in pos:
        if start[p] - blinds.get(p, 0.0) <= 1e-9:
            allin.add(p)

    replay = _replay(obs, blinds, allin)
    street = replay.street
    bet = replay.bet

    in_hand_list = []
    for p in pos:
        if p not in replay.folded and p != me:
            in_hand_list.append(p)
    in_hand = tuple(in_hand_list)

    allin_opponents = 0
    for p in in_hand:
        if p in replay.allin:
            allin_opponents += 1

    to_call = _amount_to_call(obs)
    my_stack = stacks_now[me]
    eff = _effective_stack(my_stack, bet.get(me, 0.0), in_hand, stacks_now, bet)
    facing_allin = bool(obs.action_history) and allin_opponents > 0 and to_call > 0
    prev = street - 1
    pot_odds = to_call / (obs.pot + to_call) if to_call > 0 else 0.0

    return Situation(
        street=street,
        n_players=n,
        seat=seat,
        seats_to_button=n - 1 - seat,
        opponents_in_hand=in_hand,
        allin_opponents=allin_opponents,
        left_to_act=_count_left_to_act(obs, seat, in_hand, replay),
        pot=obs.pot,
        to_call=to_call,
        pot_odds=pot_odds,
        my_stack=my_stack,
        effective_stack=eff,
        spr=eff / max(obs.pot, 1e-9),
        raises_this_street=replay.raises[street],
        raises_preflop=replay.raises[0],
        last_aggressor=replay.last_aggressor[street],
        preflop_aggressor=replay.last_aggressor[0],
        i_was_aggressor=prev >= 0 and replay.last_aggressor[prev] == me,
        facing_allin=facing_allin,
        invested=contrib_total[me] + blinds.get(me, 0.0),
    )
