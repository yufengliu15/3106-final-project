from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import rlcard
from rlcard.games.limitholdem import PlayerStatus
from rlcard.games.limitholdem.utils import compare_hands
from rlcard.games.nolimitholdem.round import Action

from pokerbots.core import (
    ALL_IN,
    CALL,
    CHECK,
    FOLD,
    RAISE_HALF_POT,
    RAISE_POT,
    STREETS,
    Bot,
    Observation,
    RoundLog,
    Street,
)

CHIPS_PER_BB = 100
SMALL_BLIND_CHIPS = CHIPS_PER_BB // 2
BIG_BLIND_CHIPS = CHIPS_PER_BB


class IllegalActionError(Exception):
    """Raised when a bot picks an action that is not legal right now."""


def card_names(cards) -> tuple[str, ...]:
    """Turn RLCard card objects into strings like 'SA'."""
    names = []
    for card in cards:
        names.append(card.get_index())
    return tuple(names)


def bb_to_chips(bb: float) -> int:
    return int(round(bb * CHIPS_PER_BB))


def chips_to_bb(chips: float) -> float:
    return float(chips) / CHIPS_PER_BB


def settle_pots(in_chips: Sequence[int], hands: Sequence[Sequence[str] | None]) -> list[int]:
    """Split the main pot and side pots and return each seat's net chips.

    hands[i] is None for a folded seat, otherwise its 7 cards.
    """
    live = [i for i, h in enumerate(hands) if h is not None]
    won = [0] * len(in_chips)
    levels = sorted({in_chips[i] for i in live})
    prev = 0
    for n, level in enumerate(levels):
        top = float("inf") if n == len(levels) - 1 else level  # top layer also takes folded overbets
        pot = 0
        for c in in_chips:
            pot += min(c, top) - min(c, prev)
        eligible = [i for i in live if in_chips[i] >= level]
        if len(eligible) == 1:
            winners = eligible
        else:
            contenders = []
            for i in range(len(hands)):
                contenders.append(hands[i] if i in eligible else None)
            flags = compare_hands(contenders)
            winners = [i for i in eligible if flags[i]]
        share, odd = divmod(pot, len(winners))
        for k, i in enumerate(winners):
            won[i] += share + (1 if k < odd else 0)
        prev = level
    net = []
    for i in range(len(in_chips)):
        net.append(won[i] - in_chips[i])
    return net


def _card_index(card) -> str:
    return card.get_index()


def _shuffle_unused(pool, unused: Mapping[str, object], rng: np.random.RandomState) -> list:
    """Shuffle the cards in pool whose names are still in unused."""
    # Sort first so the re-deal depends only on the seed, not on the true deal order.
    remaining = []
    for card in pool:
        if card.get_index() in unused:
            remaining.append(card)
    remaining.sort(key=_card_index)
    shuffled = []
    for j in rng.permutation(len(remaining)):
        shuffled.append(remaining[j])
    return shuffled


@dataclass(frozen=True)
class Snapshot:
    """A saved copy of a round in progress (bots removed)."""

    _sim: "Simulator"


class Simulator:
    """Plays one round of no-limit hold'em on top of RLCard.

    Stacks and actions are in big blinds outside this class and in chips inside.
    """

    def __init__(
        self,
        bots: Mapping[int, Bot],
        positions: Sequence[int],
        stacks: Sequence[float],
        seed: int,
        game_id: int,
        rotation_id: int,
        round_id: int,
    ) -> None:
        if len(positions) < 2:
            raise ValueError("need at least 2 players")
        if len(positions) != len(stacks):
            raise ValueError("positions and stacks must have the same length")
        if len(set(positions)) != len(positions):
            raise ValueError("duplicate player IDs in positions")
        missing = [pid for pid in positions if pid not in bots]
        if missing:
            raise ValueError(f"no bot for player IDs {missing}")

        chips = [bb_to_chips(s) for s in stacks]
        if min(chips) <= 0:
            raise ValueError(f"every stack must be at least 1 chip, got {list(stacks)}")

        self.bots = bots
        self.positions: tuple[int, ...] = tuple(positions)
        self.starting_chips: tuple[int, ...] = tuple(chips)
        self.game_id = game_id
        self.rotation_id = rotation_id
        self.round_id = round_id
        self.seed = seed
        # (player_id, street, action, chips) for every action, in order
        self._actions: list[tuple[int, Street, str, int]] = []

        n = len(self.positions)
        env = rlcard.make("no-limit-holdem", config={"game_num_players": n, "seed": seed})
        game = env.game
        # init_game() (run by reset) reads these, so set them first.
        game.small_blind = SMALL_BLIND_CHIPS
        game.big_blind = BIG_BLIND_CHIPS
        game.init_chips = list(chips)
        game.dealer_id = n - 1  # last index = button, so blinds land on 0 and 1
        env.reset()
        self._game = game
        self._skip_all_in_players()

    # --- Queries -------------------------------------------------------------

    def is_over(self) -> bool:
        return bool(self._game.is_over())

    def current_player(self) -> int:
        return self.positions[self._game.game_pointer]

    def observation(self) -> Observation:
        self._require_not_over()
        game = self._game
        seat = game.game_pointer
        stacks = []
        for player in game.players:
            stacks.append(chips_to_bb(player.remained_chips))
        history = []
        for pid, _street, action, amount in self._actions:
            history.append((pid, action, chips_to_bb(amount)))
        legal = []
        for name, (cost, _rl_action) in self._legal().items():
            legal.append((name, chips_to_bb(cost)))
        return Observation(
            hole_cards=card_names(game.players[seat].hand),
            community_cards=card_names(game.public_cards),
            pot=chips_to_bb(self._pot()),
            player_id=self.positions[seat],
            positions=self.positions,
            stacks=tuple(stacks),
            action_history=tuple(history),
            legal_actions=tuple(legal),
            game_id=self.game_id,
            rotation_id=self.rotation_id,
            round_id=self.round_id,
        )

    def hole_cards(self) -> dict[int, tuple[str, str]]:
        """Every player's hole cards, keyed by player ID."""
        hands = {}
        for seat, pid in enumerate(self.positions):
            hands[pid] = card_names(self._game.players[seat].hand)
        return hands

    # --- Playing ---------------------------------------------------------------

    def step(self, action: str) -> None:
        self._require_not_over()
        game = self._game
        seat = game.game_pointer
        pid = self.positions[seat]
        legal = self._legal()
        if action not in legal:
            costs = {}
            for name, (cost, _rl_action) in legal.items():
                costs[name] = chips_to_bb(cost)
            raise IllegalActionError(
                f"player {pid} chose {action!r}; legal actions were {costs} "
                f"(game {self.game_id}, rotation {self.rotation_id}, round {self.round_id})"
            )

        cost, rl_action = legal[action]
        street = self._street()
        before = game.players[seat].in_chips
        game.step(rl_action)
        put_in = game.players[seat].in_chips - before
        assert put_in == cost, f"{action}: expected {cost} chips, RLCard took {put_in}"

        self._actions.append((pid, street, action, cost))
        self._skip_all_in_players()

    def play(self) -> RoundLog:
        """Ask the bots for actions until the round ends."""
        while not self.is_over():
            obs = self.observation()
            self.step(self.bots[obs.player_id].act(obs))
        return self.round_log()

    def round_log(self) -> RoundLog:
        if not self.is_over():
            raise RuntimeError("round is not finished")
        game = self._game
        payoffs, live = self._settle()
        showdown = {}
        if len(live) >= 2:
            for i in live:
                showdown[self.positions[i]] = card_names(game.players[i].hand)
        actions = []
        for pid, street, action, amount in self._actions:
            actions.append((pid, street, action, chips_to_bb(amount)))
        deltas = {}
        for i, pid in enumerate(self.positions):
            deltas[pid] = chips_to_bb(payoffs[i])
        starting = []
        for chips in self.starting_chips:
            starting.append(chips_to_bb(chips))
        return RoundLog(
            game_id=self.game_id,
            rotation_id=self.rotation_id,
            round_id=self.round_id,
            seed=self.seed,
            positions=self.positions,
            starting_stacks=tuple(starting),
            actions=tuple(actions),
            community_cards=card_names(game.public_cards),
            showdown_cards=showdown,
            chip_deltas=deltas,
        )

    def _settle(self) -> tuple[list[int], list[int]]:
        """Return each seat's net chips and the seats that did not fold."""
        game = self._game
        in_chips = []
        hands = []
        live = []
        for i, p in enumerate(game.players):
            in_chips.append(p.in_chips)
            if p.status == PlayerStatus.FOLDED:
                hands.append(None)
            else:
                hands.append(list(card_names(p.hand + game.public_cards)))
                live.append(i)
        return settle_pots(in_chips, hands), live

    # --- Snapshots -----------------------------------------------------------

    def snapshot(self) -> Snapshot:
        """Save the round so it can be replayed from here (used for rollouts)."""
        self._require_not_over()
        saved = copy.copy(self)
        saved.bots = {}
        saved._actions = list(self._actions)
        saved._game = copy.deepcopy(self._game)
        return Snapshot(saved)

    @classmethod
    def from_snapshot(
        cls,
        snapshot: Snapshot,
        bots: Mapping[int, Bot],
        seed: int,
        hands: Mapping[int, tuple[str, str]] | None = None,
    ) -> "Simulator":
        """Restart a saved round with new bots and a fresh deal of the unseen cards."""
        sim = copy.copy(snapshot._sim)
        sim.bots = bots
        sim._actions = list(snapshot._sim._actions)
        sim._game = copy.deepcopy(snapshot._sim._game)
        missing = [pid for pid in sim.positions if pid not in bots]
        if missing:
            raise ValueError(f"no bot for player IDs {missing}")
        sim._redeal_unseen(seed, hands or {})
        return sim

    def unseen_cards(self) -> tuple[str, ...]:
        """Cards the player to act cannot see: the deck plus the other hands."""
        game = self._game
        viewer = game.game_pointer
        out = [c.get_index() for c in game.dealer.deck]
        for i, p in enumerate(game.players):
            if i != viewer:
                out.extend(card_names(p.hand))
        return tuple(out)

    # --- Internals -------------------------------------------------------------

    def _legal(self) -> dict[str, tuple[int, Action]]:
        game = self._game
        seat = game.game_pointer
        rnd = game.round
        player = game.players[seat]
        stack = player.remained_chips
        diff = max(rnd.raised) - rnd.raised[seat]
        pot = self._pot()
        rl_legal = set(game.get_legal_actions())

        legal: dict[str, tuple[int, Action]] = {}
        if diff > 0:
            legal[FOLD] = (0, Action.FOLD)
        if diff == 0:
            legal[CHECK] = (0, Action.CHECK_CALL)
        elif diff < stack:
            legal[CALL] = (diff, Action.CHECK_CALL)
        if Action.RAISE_HALF_POT in rl_legal:
            legal[RAISE_HALF_POT] = (int(pot / 2), Action.RAISE_HALF_POT)
        if Action.RAISE_POT in rl_legal:
            legal[RAISE_POT] = (pot, Action.RAISE_POT)
        if diff >= stack:
            # Short all-in call: RLCard removes ALL_IN and caps CHECK_CALL at the stack.
            legal[ALL_IN] = (stack, Action.CHECK_CALL)
        elif Action.ALL_IN in rl_legal:
            legal[ALL_IN] = (stack, Action.ALL_IN)
        return legal

    def _pot(self) -> int:
        # RLCard only refreshes dealer.pot inside get_state(); compute it directly.
        total = 0
        for p in self._game.players:
            total += p.in_chips
        return int(total)

    def _street(self) -> Street:
        return STREETS[self._game.stage.value]

    def _skip_all_in_players(self) -> None:
        game = self._game
        while not game.is_over():
            player = game.players[game.game_pointer]
            if player.status == PlayerStatus.FOLDED or player.remained_chips > 0:
                break
            before = player.in_chips
            game.step(Action.CHECK_CALL)
            assert player.in_chips == before, "all-in player was charged chips"

    def _redeal_unseen(self, seed: int, fixed: Mapping[int, tuple[str, str]]) -> None:
        game = self._game
        viewer = game.game_pointer
        rng = np.random.RandomState(seed)
        others = []
        for i in range(len(game.players)):
            if i != viewer:
                others.append(i)

        pool = list(game.dealer.deck)
        for i in others:
            pool.extend(game.players[i].hand)
        by_index = {}
        for c in pool:
            by_index[c.get_index()] = c
        fixed_seats: dict[int, list] = {}
        for pid, cards in fixed.items():
            seat = self.positions.index(pid)
            if seat == viewer:
                raise ValueError("cannot fix the hole cards of the player to act")
            # pop raises KeyError if the card is visible or used twice
            fixed_seats[seat] = []
            for card in cards:
                fixed_seats[seat].append(by_index.pop(card))
        pool = _shuffle_unused(pool, by_index, rng)

        for i in others:
            game.players[i].hand = fixed_seats.get(i) or [pool.pop(), pool.pop()]
        game.dealer.deck = pool

        # Fresh randomness everywhere RLCard keeps a generator (e.g. split-pot remainders).
        game.np_random = rng
        game.dealer.np_random = rng
        game.judger.np_random = rng
        game.round.np_random = rng
        for p in game.players:
            p.np_random = rng

    def _require_not_over(self) -> None:
        if self.is_over():
            raise RuntimeError("round is over")
