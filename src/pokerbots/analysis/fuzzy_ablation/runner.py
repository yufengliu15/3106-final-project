"""Deterministic multi-worker runner for Bot B ablation Experiments 1-3."""

from __future__ import annotations

import os
import random
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from typing import Any

import numpy as np

from pokerbots.analysis.fuzzy_ablation.stats import (
    MeanSummary,
    PairedSummary,
    summarize_mean,
    summarize_paired,
)
from pokerbots.bots.crisp import CrispBot
from pokerbots.bots.fuzzy import FuzzyBot
from pokerbots.bots.simple import SCRIPTED_POOL, SwitcherBot
from pokerbots.core import Bot
from pokerbots.sim import Simulator
from pokerbots.tournament import Tournament, TournamentConfig
from pokerbots.tournament.config import MAX_ID
from pokerbots.tournament.tournament import SEED_RANGE


class FuzzyOmOn(FuzzyBot):
    """FuzzyBot with opponent modeling enabled."""

    def __init__(self) -> None:
        super().__init__(use_opponent_model=True)


class FuzzyOmOff(FuzzyBot):
    """FuzzyBot with opponent modeling disabled."""

    def __init__(self) -> None:
        super().__init__(use_opponent_model=False)


@dataclass(frozen=True)
class AblationConfig:
    """Configuration for Experiments 1-3."""

    seeds: int = 8
    rotations: int = 20
    switcher_rotations: int = 150
    switcher_period: int = 50
    first_seed: int = 700_000
    workers: int = os.cpu_count() or 1
    seats: int = 10
    starting_stack: float = 100.0
    k: float = 1.0
    skip_tournament: bool = False
    skip_switcher: bool = False

    def validate(self) -> None:
        if self.seeds < 1:
            raise ValueError("seeds must be >= 1")
        if not 1 <= self.rotations <= MAX_ID:
            raise ValueError(f"rotations must be 1-{MAX_ID}")
        if self.switcher_rotations < 1:
            raise ValueError("switcher_rotations must be >= 1")
        if self.switcher_period < 1:
            raise ValueError("switcher_period must be >= 1")
        if self.workers < 1:
            raise ValueError("workers must be >= 1")
        if self.seats < 3:
            raise ValueError("seats must be >= 3")


@dataclass(frozen=True)
class TournamentBotRow:
    """Per-bot summary across Experiment 1 duplicate/rotated games."""

    bot: str
    seats: int
    seeds_present: int
    stack: MeanSummary
    mean_eliminated_in: float
    survival_rate: float


@dataclass(frozen=True)
class TournamentReport:
    """Experiment 1: Chip tournament with FuzzyBot, CrispBot, MLBot, SCRIPTED_POOL."""

    seeds: int
    rotations: int
    games: int
    elapsed_sec: float
    standings: tuple[TournamentBotRow, ...]
    pairwise: tuple[PairedSummary, ...]


@dataclass(frozen=True)
class OmAblationReport:
    """Experiment 3: Paired duplicate-seat OM-on vs OM-off vs SCRIPTED_POOL."""

    seeds: int
    rotations: int
    games: int
    elapsed_sec: float
    om_on: MeanSummary
    om_off: MeanSummary
    on_mean_elim: float
    off_mean_elim: float
    on_survival_rate: float
    off_survival_rate: float
    delta: PairedSummary


@dataclass(frozen=True)
class SwitcherWindowRow:
    """Post-switch bb/rotation comparison across a named rotation window."""

    window: str
    rotations_count: int
    om_on: MeanSummary
    om_off: MeanSummary
    delta: PairedSummary


@dataclass(frozen=True)
class RecoveryMetrics:
    """Recovery speed and cumulative post-switch gain across switch events."""

    events_total: int
    on_recovered: int
    off_recovered: int
    on_mean_rots_to_positive: float | None
    off_mean_rots_to_positive: float | None
    on_mean_hands_to_positive: float | None
    off_mean_hands_to_positive: float | None
    on_post_switch_total_bb: MeanSummary
    off_post_switch_total_bb: MeanSummary
    delta_post_switch_total_bb: PairedSummary


@dataclass(frozen=True)
class SwitcherReport:
    """Experiment 2: Switcher adaptation across rotations (100 bb fixed stacks)."""

    seeds: int
    rotations: int
    period: int
    switch_rotations: tuple[int, ...]
    games: int
    elapsed_sec: float
    windows: tuple[SwitcherWindowRow, ...]
    recovery: RecoveryMetrics
    on_rotation_curve: tuple[float, ...]
    off_rotation_curve: tuple[float, ...]


@dataclass(frozen=True)
class AblationReport:
    """Combined output of Experiments 1-3."""

    config: dict[str, Any]
    tournament: TournamentReport | None
    om_ablation: OmAblationReport | None
    switcher: SwitcherReport | None


@dataclass(frozen=True)
class _TournamentJob:
    seed: int
    order_idx: int
    rotations: int
    seats: int
    starting_stack: float
    k: float


@dataclass(frozen=True)
class _OmPairJob:
    seed: int
    order_idx: int
    rotations: int
    seats: int
    starting_stack: float
    k: float


@dataclass(frozen=True)
class _SwitcherJob:
    seed: int
    order_idx: int
    rotations: int
    period: int
    seats: int
    starting_stack: float


def _worker_init() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")


def _map_jobs(fn: Callable[[Any], Any], jobs: list[Any], workers: int) -> list[Any]:
    if workers <= 1 or len(jobs) <= 1:
        _worker_init()
        return [fn(job) for job in jobs]
    with Pool(processes=workers, initializer=_worker_init) as pool:
        return pool.map(fn, jobs, chunksize=1)


def _run_tournament_game(job: _TournamentJob) -> tuple[int, int, int, list[tuple[str, float, int | None]]]:
    from pokerbots.bots.ml.bot_c import MLBot

    orders = (
        (FuzzyBot, CrispBot, MLBot),
        (CrispBot, MLBot, FuzzyBot),
        (MLBot, FuzzyBot, CrispBot),
    )
    cfg = TournamentConfig(
        main_bots=orders[job.order_idx],
        simple_bots=SCRIPTED_POOL,
        seats=job.seats,
        games=1,
        rotations=job.rotations,
        starting_stack=job.starting_stack,
        k=job.k,
        mode="eval",
        base_seed=job.seed,
    )
    (game,) = Tournament(cfg).run()
    rows = [(p.bot, p.final_stack, p.eliminated_in) for p in game.standings]
    return job.seed, job.order_idx, game.rotations_played, rows


def _aggregate_tournament(cfg: AblationConfig, raw_rows: list[Any], elapsed: float) -> TournamentReport:
    by_bot_seed: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_bot_elim: dict[str, list[int]] = defaultdict(list)
    by_bot_surv: dict[str, list[bool]] = defaultdict(list)
    main_by_seed: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for seed, _order_idx, rots_played, standings in raw_rows:
        for bot_name, stack, elim in standings:
            by_bot_seed[bot_name][seed].append(stack)
            by_bot_elim[bot_name].append(elim if elim is not None else rots_played + 1)
            by_bot_surv[bot_name].append(elim is None)
            if bot_name in ("FuzzyBot", "CrispBot", "MLBot"):
                main_by_seed[bot_name][seed].append(stack)

    standings_rows: list[TournamentBotRow] = []
    for bot_name, seed_map in by_bot_seed.items():
        seed_means = [sum(vals) / len(vals) for vals in seed_map.values()]
        all_elims = by_bot_elim[bot_name]
        all_survs = by_bot_surv[bot_name]
        standings_rows.append(
            TournamentBotRow(
                bot=bot_name,
                seats=len(all_elims),
                seeds_present=len(seed_means),
                stack=summarize_mean(seed_means),
                mean_eliminated_in=sum(all_elims) / len(all_elims),
                survival_rate=sum(all_survs) / len(all_survs),
            )
        )
    standings_rows.sort(key=lambda r: (-r.stack.mean, -r.mean_eliminated_in, r.bot))

    seeds_sorted = sorted(main_by_seed["FuzzyBot"])
    pairwise = tuple(
        summarize_paired(
            f"FuzzyBot - {opp}",
            [
                (sum(main_by_seed["FuzzyBot"][s]) / len(main_by_seed["FuzzyBot"][s]))
                - (sum(main_by_seed[opp][s]) / len(main_by_seed[opp][s]))
                for s in seeds_sorted
            ],
        )
        for opp in ("CrispBot", "MLBot")
    )
    return TournamentReport(
        seeds=cfg.seeds,
        rotations=cfg.rotations,
        games=len(raw_rows),
        elapsed_sec=elapsed,
        standings=tuple(standings_rows),
        pairwise=pairwise,
    )


def run_chip_tournament(cfg: AblationConfig) -> TournamentReport:
    """Run Experiment 1: duplicate/rotated games with FuzzyBot, CrispBot, MLBot, and SCRIPTED_POOL."""
    t0 = time.perf_counter()
    jobs = [
        _TournamentJob(
            seed=cfg.first_seed + s,
            order_idx=order_idx,
            rotations=cfg.rotations,
            seats=cfg.seats,
            starting_stack=cfg.starting_stack,
            k=cfg.k,
        )
        for s in range(cfg.seeds)
        for order_idx in range(3)
    ]
    raw_rows = _map_jobs(_run_tournament_game, jobs, cfg.workers)
    return _aggregate_tournament(cfg, raw_rows, time.perf_counter() - t0)


def _run_om_pair_game(job: _OmPairJob) -> tuple[int, int, float, float, int, int, bool, bool]:
    order = (FuzzyOmOn, FuzzyOmOff) if job.order_idx == 0 else (FuzzyOmOff, FuzzyOmOn)
    cfg = TournamentConfig(
        main_bots=order,
        simple_bots=SCRIPTED_POOL,
        seats=job.seats,
        games=1,
        rotations=job.rotations,
        starting_stack=job.starting_stack,
        k=job.k,
        mode="eval",
        base_seed=job.seed,
    )
    (game,) = Tournament(cfg).run()
    by_name = {p.bot: p for p in game.standings}
    on_p, off_p = by_name["FuzzyOmOn"], by_name["FuzzyOmOff"]
    on_elim = on_p.eliminated_in if on_p.eliminated_in is not None else game.rotations_played + 1
    off_elim = off_p.eliminated_in if off_p.eliminated_in is not None else game.rotations_played + 1
    return (
        job.seed,
        job.order_idx,
        on_p.final_stack,
        off_p.final_stack,
        on_elim,
        off_elim,
        on_p.eliminated_in is None,
        off_p.eliminated_in is None,
    )


def _aggregate_om(cfg: AblationConfig, raw_rows: list[Any], elapsed: float) -> OmAblationReport:
    by_seed: dict[int, list[tuple[float, float, int, int, bool, bool]]] = defaultdict(list)
    for seed, _order, on_s, off_s, on_e, off_e, on_surv, off_surv in raw_rows:
        by_seed[seed].append((on_s, off_s, on_e, off_e, on_surv, off_surv))

    on_means, off_means, diffs = [], [], []
    on_elims, off_elims, on_survs, off_survs = [], [], [], []
    for seed in sorted(by_seed):
        pair = by_seed[seed]
        on_m = sum(x[0] for x in pair) / len(pair)
        off_m = sum(x[1] for x in pair) / len(pair)
        on_means.append(on_m)
        off_means.append(off_m)
        diffs.append(on_m - off_m)
        on_elims.extend(x[2] for x in pair)
        off_elims.extend(x[3] for x in pair)
        on_survs.extend(x[4] for x in pair)
        off_survs.extend(x[5] for x in pair)

    return OmAblationReport(
        seeds=cfg.seeds,
        rotations=cfg.rotations,
        games=len(raw_rows),
        elapsed_sec=elapsed,
        om_on=summarize_mean(on_means),
        om_off=summarize_mean(off_means),
        on_mean_elim=sum(on_elims) / len(on_elims),
        off_mean_elim=sum(off_elims) / len(off_elims),
        on_survival_rate=sum(on_survs) / len(on_survs),
        off_survival_rate=sum(off_survs) / len(off_survs),
        delta=summarize_paired("OM On - OM Off", diffs),
    )


def run_om_ablation(cfg: AblationConfig) -> OmAblationReport:
    """Run Experiment 3: paired duplicate-seat OM-on vs OM-off against SCRIPTED_POOL."""
    t0 = time.perf_counter()
    jobs = [
        _OmPairJob(
            seed=cfg.first_seed + s,
            order_idx=order_idx,
            rotations=cfg.rotations,
            seats=cfg.seats,
            starting_stack=cfg.starting_stack,
            k=cfg.k,
        )
        for s in range(cfg.seeds)
        for order_idx in range(2)
    ]
    raw_rows = _map_jobs(_run_om_pair_game, jobs, cfg.workers)
    return _aggregate_om(cfg, raw_rows, time.perf_counter() - t0)


def _play_fixed_rotation(
    bots: dict[int, Bot],
    seat_order: list[int],
    card_seed: int,
    rot_id: int,
    starting_stack: float,
) -> dict[int, float]:
    x = len(seat_order)
    stacks = [starting_stack] * x
    totals = dict.fromkeys(seat_order, 0.0)
    for round_id in range(x):
        positions = [seat_order[(i - round_id) % x] for i in range(x)]
        log = Simulator(bots, positions, stacks, card_seed, 1, rot_id, round_id).play()
        for bot in bots.values():
            bot.observe_result(log)
        for pid in seat_order:
            totals[pid] += log.chip_deltas[pid]
    return {pid: total / x for pid, total in totals.items()}


def _run_switcher_game(job: _SwitcherJob) -> tuple[int, int, list[float], list[float]]:
    rng = random.Random(job.seed)
    main = (FuzzyOmOn, FuzzyOmOff) if job.order_idx == 0 else (FuzzyOmOff, FuzzyOmOn)
    # Match Tournament._seat_bots RNG draw sequence on simple_bots=(SwitcherBot,).
    _ = [rng.choice((SwitcherBot,)) for _ in range(job.seats - 2)]
    ids = rng.sample(range(1000, 10000), job.seats)
    bots: dict[int, Bot] = {ids[0]: main[0](), ids[1]: main[1]()}
    for pid in ids[2:]:
        bots[pid] = SwitcherBot(period=job.period)
    seat_order = list(ids)
    rng.shuffle(seat_order)
    for pid, bot in bots.items():
        bot.new_game(1, pid)

    on_pid = ids[0] if job.order_idx == 0 else ids[1]
    off_pid = ids[1] if job.order_idx == 0 else ids[0]
    on_curve: list[float] = []
    off_curve: list[float] = []
    for rot_id in range(1, job.rotations + 1):
        card_seed = rng.randrange(SEED_RANGE)
        means = _play_fixed_rotation(bots, seat_order, card_seed, rot_id, job.starting_stack)
        on_curve.append(means[on_pid])
        off_curve.append(means[off_pid])
    return job.seed, job.order_idx, on_curve, off_curve


def _window_row(
    label: str,
    rot_count: int,
    on_vals: np.ndarray,
    off_vals: np.ndarray,
) -> SwitcherWindowRow:
    return SwitcherWindowRow(
        window=label,
        rotations_count=rot_count,
        om_on=summarize_mean(on_vals),
        om_off=summarize_mean(off_vals),
        delta=summarize_paired(label, on_vals - off_vals),
    )


def _build_switcher_windows(
    on_mat: np.ndarray,
    off_mat: np.ndarray,
    rotations: int,
    period: int,
    switches: tuple[int, ...],
) -> tuple[SwitcherWindowRow, ...]:
    rows: list[SwitcherWindowRow] = []
    if switches:
        pre_end = min(period - 1, rotations)
        if pre_end > 0:
            rows.append(_window_row(f"pre_switch (1-{pre_end})", pre_end, on_mat[:, :pre_end].mean(axis=1), off_mat[:, :pre_end].mean(axis=1)))

        post_indices = [(s - 1, min(s - 1 + period, rotations)) for s in switches]
        for lo, hi in post_indices:
            rows.append(_window_row(f"switch_block ({lo + 1}-{hi})", hi - lo, on_mat[:, lo:hi].mean(axis=1), off_mat[:, lo:hi].mean(axis=1)))

        for w_name, off_lo, off_hi in (("turnover (+0..+4)", 0, 5), ("early_adapt (+5..+14)", 5, 15), ("steady (+15..end)", 15, period)):
            cols = [idx for lo, hi in post_indices for idx in range(lo + off_lo, min(hi, lo + off_hi))]
            if cols:
                rows.append(_window_row(w_name, len(cols), on_mat[:, cols].mean(axis=1), off_mat[:, cols].mean(axis=1)))

        all_post_cols = [idx for lo, hi in post_indices for idx in range(lo, hi)]
        rows.append(_window_row("all_post_switch", len(all_post_cols), on_mat[:, all_post_cols].mean(axis=1), off_mat[:, all_post_cols].mean(axis=1)))

    rows.append(_window_row(f"overall (1-{rotations})", rotations, on_mat.mean(axis=1), off_mat.mean(axis=1)))
    return tuple(rows)


def _first_positive_rot(block: np.ndarray) -> int | None:
    cum = np.cumsum(block)
    hits = np.flatnonzero(cum > 0.0)
    return int(hits[0] + 1) if hits.size else None


def _compute_recovery(
    on_mat: np.ndarray,
    off_mat: np.ndarray,
    cfg: AblationConfig,
    switches: tuple[int, ...],
) -> RecoveryMetrics:
    on_rots: list[int] = []
    off_rots: list[int] = []
    on_totals: list[float] = []
    off_totals: list[float] = []
    for seed_idx in range(on_mat.shape[0]):
        on_seed_total = 0.0
        off_seed_total = 0.0
        for s_rot in switches:
            lo = s_rot - 1
            hi = min(lo + cfg.switcher_period, cfg.switcher_rotations)
            on_blk = on_mat[seed_idx, lo:hi]
            off_blk = off_mat[seed_idx, lo:hi]
            on_seed_total += float(on_blk.sum())
            off_seed_total += float(off_blk.sum())
            on_hit = _first_positive_rot(on_blk)
            off_hit = _first_positive_rot(off_blk)
            if on_hit is not None:
                on_rots.append(on_hit)
            if off_hit is not None:
                off_rots.append(off_hit)
        if switches:
            on_totals.append(on_seed_total)
            off_totals.append(off_seed_total)

    on_mean_r = sum(on_rots) / len(on_rots) if on_rots else None
    off_mean_r = sum(off_rots) / len(off_rots) if off_rots else None
    return RecoveryMetrics(
        events_total=on_mat.shape[0] * len(switches),
        on_recovered=len(on_rots),
        off_recovered=len(off_rots),
        on_mean_rots_to_positive=on_mean_r,
        off_mean_rots_to_positive=off_mean_r,
        on_mean_hands_to_positive=on_mean_r * cfg.seats if on_mean_r is not None else None,
        off_mean_hands_to_positive=off_mean_r * cfg.seats if off_mean_r is not None else None,
        on_post_switch_total_bb=summarize_mean(on_totals),
        off_post_switch_total_bb=summarize_mean(off_totals),
        delta_post_switch_total_bb=summarize_paired("Post-switch total bb", np.asarray(on_totals) - np.asarray(off_totals)),
    )


def _aggregate_switcher(cfg: AblationConfig, raw_rows: list[Any], elapsed: float) -> SwitcherReport:
    by_seed: dict[int, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for seed, _order, on_c, off_c in raw_rows:
        by_seed[seed].append((np.asarray(on_c, dtype=float), np.asarray(off_c, dtype=float)))

    on_mat = np.vstack([np.mean([p[0] for p in by_seed[s]], axis=0) for s in sorted(by_seed)])
    off_mat = np.vstack([np.mean([p[1] for p in by_seed[s]], axis=0) for s in sorted(by_seed)])
    switches = tuple(range(cfg.switcher_period, cfg.switcher_rotations, cfg.switcher_period))
    windows = _build_switcher_windows(on_mat, off_mat, cfg.switcher_rotations, cfg.switcher_period, switches)
    recovery = _compute_recovery(on_mat, off_mat, cfg, switches)
    return SwitcherReport(
        seeds=cfg.seeds,
        rotations=cfg.switcher_rotations,
        period=cfg.switcher_period,
        switch_rotations=switches,
        games=len(raw_rows),
        elapsed_sec=elapsed,
        windows=windows,
        recovery=recovery,
        on_rotation_curve=tuple(float(x) for x in on_mat.mean(axis=0)),
        off_rotation_curve=tuple(float(x) for x in off_mat.mean(axis=0)),
    )


def run_switcher_adaptation(cfg: AblationConfig) -> SwitcherReport:
    """Run Experiment 2: Switcher adaptation with fixed 100 bb stacks per rotation."""
    t0 = time.perf_counter()
    jobs = [
        _SwitcherJob(
            seed=cfg.first_seed + s,
            order_idx=order_idx,
            rotations=cfg.switcher_rotations,
            period=cfg.switcher_period,
            seats=cfg.seats,
            starting_stack=cfg.starting_stack,
        )
        for s in range(cfg.seeds)
        for order_idx in range(2)
    ]
    raw_rows = _map_jobs(_run_switcher_game, jobs, cfg.workers)
    return _aggregate_switcher(cfg, raw_rows, time.perf_counter() - t0)


def run_ablation(cfg: AblationConfig) -> AblationReport:
    """Run configured Bot B ablation experiments and return structured results."""
    cfg.validate()
    tournament = None if cfg.skip_tournament else run_chip_tournament(cfg)
    om_ablation = run_om_ablation(cfg)
    switcher = None if cfg.skip_switcher else run_switcher_adaptation(cfg)
    return AblationReport(
        config=asdict(cfg),
        tournament=tournament,
        om_ablation=om_ablation,
        switcher=switcher,
    )
