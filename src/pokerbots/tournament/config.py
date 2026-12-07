from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pokerbots.bots.simple import RandomBot
from pokerbots.core import Bot

Mode = Literal["dev", "eval"]

# Dev seeds are game_id * 1000 + rotation_id, so both must stay below 1000.
MAX_ID = 999


@dataclass(frozen=True)
class TournamentConfig:
    main_bots: tuple[type[Bot], ...] = ()

    simple_bots: tuple[type[Bot], ...] = (RandomBot,)

    seats: int = 10

    games: int = 5

    rotations: int = 100

    starting_stack: float = 100.0

    k: float = 1.0

    mode: Mode = "eval"

    base_seed: int = 0

    log_file: Path | None = None

    def validate(self) -> None:
        if self.seats < 2:
            raise ValueError("need at least 2 seats")
        if self.seats > 9000:
            raise ValueError("at most 9000 seats (player IDs are 1000-9999)")
        if len(self.main_bots) > self.seats:
            raise ValueError(f"{len(self.main_bots)} main bots but only {self.seats} seats")
        if len(self.main_bots) < self.seats and not self.simple_bots:
            raise ValueError("simple_bots is empty but there are seats left to fill")
        if not 1 <= self.games <= MAX_ID:
            raise ValueError(f"games must be 1-{MAX_ID}")
        if not 1 <= self.rotations <= MAX_ID:
            raise ValueError(f"rotations must be 1-{MAX_ID}")
        if self.starting_stack <= 0:
            raise ValueError("starting_stack must be positive")
        if self.k < 0:
            raise ValueError("k must be >= 0")
        if self.mode not in ("dev", "eval"):
            raise ValueError("mode must be 'dev' or 'eval'")
