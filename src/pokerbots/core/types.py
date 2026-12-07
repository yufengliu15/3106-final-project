from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

# --- Action names -----------------------------------------------------------
# Bots return one of these strings from act(). Use the constants, not literals.

FOLD = "fold"
CHECK = "check"
CALL = "call"
RAISE_HALF_POT = "raise_half_pot"
RAISE_POT = "raise_pot"
ALL_IN = "all_in"

ACTIONS = (FOLD, CHECK, CALL, RAISE_HALF_POT, RAISE_POT, ALL_IN)

# --- Streets ----------------------------------------------------------------

Street = Literal["preflop", "flop", "turn", "river"]
STREETS: tuple[Street, ...] = ("preflop", "flop", "turn", "river")


@dataclass(frozen=True)
class Observation:
    hole_cards: tuple[str, str]

    community_cards: tuple[str, ...]

    pot: float

    player_id: int

    positions: tuple[int, ...]

    stacks: tuple[float, ...]

    action_history: tuple[tuple[int, str, float], ...]

    legal_actions: tuple[tuple[str, float], ...]

    game_id: int

    rotation_id: int

    round_id: int


@dataclass(frozen=True)
class RoundLog:
    game_id: int

    rotation_id: int

    round_id: int

    seed: int

    positions: tuple[int, ...]

    starting_stacks: tuple[float, ...]

    actions: tuple[tuple[int, Street, str, float], ...]

    community_cards: tuple[str, ...]

    showdown_cards: dict[int, tuple[str, str]]

    chip_deltas: dict[int, float]


class Bot(ABC):
    @abstractmethod
    def new_game(self, game_id: int, player_id: int) -> None:
        pass

    @abstractmethod
    def act(self, obs: Observation) -> str:
        pass

    @abstractmethod
    def explain(self) -> str:
        pass

    @abstractmethod
    def observe_result(self, log: RoundLog) -> None:
        pass
