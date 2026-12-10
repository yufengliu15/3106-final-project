"""Shared formats every component uses to talk to each other.

Units of play:
    Game:     up to N rotations (or until one player is left). Player IDs
              stay fixed within a game and are redrawn for the next one.
    Rotation: x rounds (x = live players) from the same seed and the same
              starting stacks, so each player plays every position once.
    Round:    one hand, from dealing the hole cards until the pot is awarded.

Cards use RLCard's format (e.g. "H4", "SK", "CT"). Chip amounts are in big blinds (bb).

Observation and RoundLog are frozen snapshots: the simulator builds a new
one for every decision / round, and bots must never modify them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

# Action names. Bots return one of these strings from act().
# Use the constants, not the string literals.
FOLD = "fold"
CHECK = "check"
CALL = "call"
RAISE_HALF_POT = "raise_half_pot"
RAISE_POT = "raise_pot"
ALL_IN = "all_in"

ACTIONS = (FOLD, CHECK, CALL, RAISE_HALF_POT, RAISE_POT, ALL_IN)

# Streets
Street = Literal["preflop", "flop", "turn", "river"]
STREETS: tuple[Street, ...] = ("preflop", "flop", "turn", "river")


@dataclass(frozen=True)
class Observation:
    """Everything a bot sees when it must act. Built by the simulator.

    legal_actions lists (action, cost in bb), where cost is the extra chips
    the action puts in, not the total bet. If there is nothing to call, CHECK
    is offered instead of CALL and FOLD is not offered. If calling would cost
    the whole stack, only ALL_IN is offered, not CALL.
    """

    hole_cards: tuple[str, str]       # our two private cards, e.g. ("C7", "HQ")
    community_cards: tuple[str, ...]  # board cards so far: 0, 3, 4 or 5 of them
    pot: float                        # total chips in the pot
    player_id: int                    # our ID: random 1000-9999, fixed for the game
    positions: tuple[int, ...]        # live player IDs by seat: 0 = SB, 1 = BB, last = button
    stacks: tuple[float, ...]         # chips left; stacks[i] belongs to positions[i]
    action_history: tuple[tuple[int, str, float], ...]  # this round: (player_id, action, amount)
    legal_actions: tuple[tuple[str, float], ...]        # (action, cost), see above
    game_id: int
    rotation_id: int
    round_id: int                     # index within the rotation, 0 to x-1


@dataclass(frozen=True)
class RoundLog:
    """Full record of one finished round.

    Passed to every bot after every round (including rounds it folded) and
    written to JSON by the tournament. The dict fields can still be changed
    in place, so bots must treat them as read-only. JSON turns int dict keys
    into strings, so convert them back when loading.
    """

    game_id: int
    rotation_id: int
    round_id: int
    seed: int                          # dealt this round's cards; shared by the whole rotation
    positions: tuple[int, ...]         # player IDs by seat: 0 = SB, 1 = BB, last = button
    starting_stacks: tuple[float, ...]  # stacks at the start; starting_stacks[i] is positions[i]
    actions: tuple[tuple[int, Street, str, float], ...]  # (player_id, street, action, amount)
    community_cards: tuple[str, ...]   # final board; always 5 cards when there was a showdown
    showdown_cards: dict[int, tuple[str, str]]  # hole cards of players who showed down
    chip_deltas: dict[int, float]      # chips won (+) or lost (-) this round, by player ID


class Bot(ABC):
    """Interface every bot implements.

    Bots only depend on pokerbots.core and pokerbots.opponents, never on
    RLCard or the simulator.
    """

    @abstractmethod
    def new_game(self, game_id: int, player_id: int) -> None:
        """Start a new game: remember our ID and clear opponent memory."""

    @abstractmethod
    def act(self, obs: Observation) -> str:
        """Return the name of one action from obs.legal_actions."""

    @abstractmethod
    def explain(self) -> str:
        """Return a human-readable reason for the last action taken."""

    @abstractmethod
    def observe_result(self, log: RoundLog) -> None:
        """Called after every round, including ones this bot folded."""
