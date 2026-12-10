from __future__ import annotations

import random

from pokerbots.core import (
    ALL_IN, CALL, CHECK, FOLD, RAISE_HALF_POT, RAISE_POT, Bot, Observation, RoundLog,
)
from pokerbots.bots.simple.always_all_in import AlwaysAllInBot
from pokerbots.core.cards import hand_class
from pokerbots.core.equity import top_range


# Raise sizes an aggressive bot tries, in order of preference.
PREFLOP_RAISES = (RAISE_POT, RAISE_HALF_POT, ALL_IN)
POSTFLOP_RAISES = (RAISE_HALF_POT, RAISE_POT, ALL_IN)


def _first_legal(order, legal, default):
    """Return the first action in order that is legal, or default."""
    for action in order:
        if action in legal:
            return action
    return default


class ScriptedBot(Bot):
    """Fixed-style bot: plays the top range_pct of hands, raising or calling."""

    range_pct: float = 1.0
    aggressive: bool = False
    name = "Scripted"

    def __init__(self) -> None:
        self._last = ""

    def new_game(self, game_id: int, player_id: int) -> None:
        pass

    def playable(self, obs: Observation) -> bool:
        return hand_class(obs.hole_cards) in top_range(self.range_pct)

    def act(self, obs: Observation) -> str:
        legal = dict(obs.legal_actions)
        if not self.playable(obs):
            choice = CHECK if CHECK in legal else FOLD
        elif self.aggressive:
            order = POSTFLOP_RAISES if obs.community_cards else PREFLOP_RAISES
            choice = _first_legal(order, legal, CHECK)
        else:
            choice = _first_legal((CHECK, CALL, ALL_IN), legal, None)
            if choice is None:
                raise RuntimeError("no passive action is legal")
        self._last = choice
        return choice

    def explain(self) -> str:
        return f"{self.name}: {self._last}"

    def observe_result(self, log: RoundLog) -> None:
        pass


class TightAggressiveBot(ScriptedBot):
    range_pct, aggressive, name = 0.15, True, "TAG"


class TightPassiveBot(ScriptedBot):
    range_pct, aggressive, name = 0.10, False, "TP"


class LooseAggressiveBot(ScriptedBot):
    range_pct, aggressive, name = 0.40, True, "LAG"


class CallingMachineBot(ScriptedBot):
    range_pct, aggressive, name = 0.75, False, "CallingMachine"


class SwitcherBot(Bot):
    STYLES = (TightAggressiveBot, TightPassiveBot, LooseAggressiveBot,
              CallingMachineBot, AlwaysAllInBot)

    def __init__(self, period: int = 50) -> None:
        self.period = period
        self.rng = random.Random(0)
        self.block = 0
        self.style: Bot = self.STYLES[0]()
        self.switches: list[tuple[int, str]] = []

    def new_game(self, game_id: int, player_id: int) -> None:
        self.rng = random.Random(game_id * 10_000 + player_id)
        self.block = 0
        self.style = self.rng.choice(self.STYLES)()
        self.switches = [(0, type(self.style).__name__)]

    def act(self, obs: Observation) -> str:
        block = obs.rotation_id // self.period
        if block != self.block:
            self.block = block
            options = [s for s in self.STYLES if not isinstance(self.style, s)]
            self.style = self.rng.choice(options)()
            self.switches.append((obs.rotation_id, type(self.style).__name__))
        return self.style.act(obs)

    def explain(self) -> str:
        return f"Switcher as {self.style.explain()}"

    def observe_result(self, log: RoundLog) -> None:
        pass
