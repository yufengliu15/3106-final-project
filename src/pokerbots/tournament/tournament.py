from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Callable

from pokerbots.core import Bot, RoundLog
from pokerbots.sim import CHIPS_PER_BB, Simulator
from pokerbots.tournament.config import TournamentConfig

SEED_RANGE = 2**31


@dataclass(frozen=True)
class PlayerResult:
    player_id: int
    bot: str
    final_stack: float
    eliminated_in: int | None


@dataclass(frozen=True)
class GameResult:
    game_id: int
    rotations_played: int
    standings: tuple[PlayerResult, ...]


@dataclass(frozen=True)
class OverallRow:
    bot: str
    appearances: int
    mean_final_stack: float
    mean_eliminated_in: float


def rotation_average(start_chips: int, ending_chips: list[int], k: float) -> int:
    values = [e if e > 0 else -k * start_chips for e in ending_chips]
    return math.trunc(sum(values) / len(values))


def rank(players: list[PlayerResult], rotations_played: int) -> tuple[PlayerResult, ...]:
    def key(p: PlayerResult):
        survived_until = p.eliminated_in if p.eliminated_in is not None else rotations_played + 1
        return (-p.final_stack, -survived_until, p.player_id)

    return tuple(sorted(players, key=key))


def overall_leaderboard(results: list[GameResult]) -> tuple[OverallRow, ...]:
    stacks: dict[str, list[float]] = defaultdict(list)
    elims: dict[str, list[int]] = defaultdict(list)
    for game in results:
        for p in game.standings:
            stacks[p.bot].append(p.final_stack)
            elims[p.bot].append(p.eliminated_in if p.eliminated_in is not None else game.rotations_played + 1)
    rows = []
    for bot in stacks:
        mean_stack = sum(stacks[bot]) / len(stacks[bot])
        mean_elim = sum(elims[bot]) / len(elims[bot])
        rows.append(OverallRow(bot, len(stacks[bot]), mean_stack, mean_elim))
    rows.sort(key=_overall_key)
    return tuple(rows)


def _overall_key(row: OverallRow) -> tuple[float, float, str]:
    # best average stack first, then whoever lasted longest, then by name
    return (-row.mean_final_stack, -row.mean_eliminated_in, row.bot)


class Tournament:
    """Runs the configured number of games and logs every hand as JSON lines."""

    def __init__(self, config: TournamentConfig, observer: Callable[[dict], None] | None = None) -> None:
        config.validate()
        self.config = config
        self.observer = observer
        self.rng = random.Random(config.base_seed)
        self.results: list[GameResult] = []
        self._out: IO[str] | None = None

    def run(self) -> list[GameResult]:
        self._out = self._open_log()
        try:
            for game_id in range(1, self.config.games + 1):
                self.results.append(self.play_game(game_id))
        finally:
            if self._out is not None:
                self._out.close()
                self._out = None
        return self.results

    def play_game(self, game_id: int) -> GameResult:
        cfg = self.config
        ids, bots, names, seat_order = self._seat_bots(game_id)
        stacks = {}
        for pid in ids:
            stacks[pid] = round(cfg.starting_stack * CHIPS_PER_BB)
        live = seat_order
        eliminated_in: dict[int, int] = {}
        rotations_played = 0

        self._emit({"type": "game", "game_id": game_id, "players": names,
                    "seat_order": seat_order, "mode": cfg.mode})
        for rotation_id in range(1, cfg.rotations + 1):
            if len(live) < 2:
                break
            seed = self._card_seed(game_id, rotation_id)
            endings = self._play_rotation(bots, live, stacks, seed, game_id, rotation_id)
            rotations_played = rotation_id

            still_live = []
            for pid in live:
                avg = rotation_average(stacks[pid], endings[pid], cfg.k)
                if avg <= 0:
                    stacks[pid] = 0
                    eliminated_in[pid] = rotation_id
                else:
                    stacks[pid] = avg
                    still_live.append(pid)
            stacks_bb = {}
            out = []
            for p in live:
                stacks_bb[p] = stacks[p] / CHIPS_PER_BB
                if p not in still_live:
                    out.append(p)
            self._emit({"type": "rotation", "game_id": game_id, "rotation_id": rotation_id,
                        "seed": seed, "stacks": stacks_bb, "eliminated": out})
            live = still_live

        return self._finish_game(game_id, ids, names, stacks, eliminated_in, rotations_played)

    # --- Internals -------------------------------------------------------------

    def _finish_game(self, game_id, ids, names, stacks, eliminated_in, played) -> GameResult:  # noqa: PLR0913, PLR0917
        players = []
        for pid in ids:
            players.append(PlayerResult(pid, names[pid], stacks[pid] / CHIPS_PER_BB, eliminated_in.get(pid)))
        standings = rank(players, played)
        result = GameResult(game_id, played, standings)
        self._emit({"type": "result", **asdict(result)})
        return result

    def _seat_bots(self, game_id: int) -> tuple[list[int], dict[int, Bot], dict[int, str], list[int]]:
        cfg, rng = self.config, self.rng
        classes = list(cfg.main_bots)
        for _ in range(cfg.seats - len(cfg.main_bots)):
            classes.append(rng.choice(cfg.simple_bots))
        ids = rng.sample(range(1000, 10000), cfg.seats)
        bots: dict[int, Bot] = {}
        names: dict[int, str] = {}
        for i, pid in enumerate(ids):
            bots[pid] = classes[i]()
            names[pid] = type(bots[pid]).__name__
        seat_order = list(ids)
        rng.shuffle(seat_order)
        for pid, bot in bots.items():
            bot.new_game(game_id, pid)
        return ids, bots, names, seat_order

    def _play_rotation(self, bots, live, stacks, seed, game_id, rotation_id) -> dict[int, list[int]]:
        x = len(live)
        endings: dict[int, list[int]] = {}
        for pid in live:
            endings[pid] = []
        for round_id in range(x):
            positions = [0] * x
            for i, pid in enumerate(live):
                positions[(i + round_id) % x] = pid
            start_bb = [stacks[pid] / CHIPS_PER_BB for pid in positions]
            sim = Simulator(bots, positions, start_bb, seed, game_id, rotation_id, round_id)
            log = self._play_hand(sim, bots)
            for pid in positions:
                endings[pid].append(stacks[pid] + round(log.chip_deltas[pid] * CHIPS_PER_BB))
        return endings

    def _play_hand(self, sim: Simulator, bots: dict[int, Bot]) -> RoundLog:
        log = self._play_round(sim, bots) if self.observer else sim.play()
        self._emit({"type": "round", **asdict(log)})
        for bot in bots.values():
            bot.observe_result(log)
        return log

    def _play_round(self, sim: Simulator, bots: dict[int, Bot]) -> RoundLog:
        observer = self.observer
        observer({"type": "round_start", "game_id": sim.game_id, "rotation_id": sim.rotation_id,
                  "round_id": sim.round_id, "seed": sim.seed, "positions": list(sim.positions),
                  "stacks": [c / CHIPS_PER_BB for c in sim.starting_chips], "hole_cards": sim.hole_cards()})
        while not sim.is_over():
            obs = sim.observation()
            bot = bots[obs.player_id]
            action = bot.act(obs)
            observer({"type": "action", "game_id": obs.game_id, "rotation_id": obs.rotation_id,
                      "round_id": obs.round_id, "player_id": obs.player_id, "action": action,
                      "cost": dict(obs.legal_actions).get(action), "pot": obs.pot, "stacks": list(obs.stacks),
                      "board": list(obs.community_cards), "legal": [list(a) for a in obs.legal_actions],
                      "explain": bot.explain()})
            sim.step(action)
        return sim.round_log()

    def _card_seed(self, game_id: int, rotation_id: int) -> int:
        if self.config.mode == "dev":
            return game_id * 1000 + rotation_id
        return self.rng.randrange(SEED_RANGE)

    def _open_log(self) -> IO[str] | None:
        if self.config.log_file is None:
            return None
        path = Path(self.config.log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        return open(path, "w", buffering=1)  # line-buffered: jq can read a live run

    def _emit(self, record: dict) -> None:
        if self._out is not None:
            self._out.write(json.dumps(record) + "\n")
        if self.observer is not None:
            self.observer(record)
