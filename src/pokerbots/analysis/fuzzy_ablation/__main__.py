"""CLI entry point for Bot B ablation benchmarks (Proposal Experiments 1-3).

    python -m pokerbots.analysis.fuzzy_ablation
    python -m pokerbots.analysis.fuzzy_ablation --seeds 8 --rotations 20
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from pokerbots.analysis.fuzzy_ablation.runner import (
    AblationConfig,
    OmAblationReport,
    SwitcherReport,
    TournamentReport,
    run_ablation,
)


def _fmt_ci(lo: float, hi: float, signed: bool = False) -> str:
    fmt = "+6.2f" if signed else "6.2f"
    return f"[{lo:{fmt}}, {hi:{fmt}}]"


def _print_tournament(rep: TournamentReport) -> None:
    print(
        f"\n=== Exp 1: Chip Tournament ({rep.seeds} seeds x 3 cyclic rotations = {rep.games} games, "
        f"{rep.rotations} rotations, {rep.elapsed_sec:.2f}s) ==="
    )
    print(f"  {'Bot':<20} {'Seats':>5} {'Seeds':>5} {'Mean Stack':>11} {'95% CI':>18} {'Elim Rot':>9} {'Surv%':>6}")
    for r in rep.standings:
        ci = _fmt_ci(r.stack.ci_lo, r.stack.ci_hi)
        print(
            f"  {r.bot:<20} {r.seats:>5} {r.seeds_present:>5} {r.stack.mean:>8.2f} bb {ci:>18} "
            f"{r.mean_eliminated_in:>9.2f} {100.0 * r.survival_rate:>5.1f}%"
        )
    print("  Pairwise (per-seed cyclic mean):")
    for p in rep.pairwise:
        ci = _fmt_ci(p.ci_lo, p.ci_hi, signed=True)
        print(
            f"    {p.label:<22} {p.mean:+8.2f} bb  CI {ci}  "
            f"p1={p.p_one_sided:.3g} p2={p.p_two_sided:.3g}  wins={p.wins}/{p.n}"
        )


def _print_om_ablation(rep: OmAblationReport) -> None:
    print(
        f"\n=== Exp 3: Opponent-Model Ablation ({rep.seeds} duplicate pairs = {rep.games} games, "
        f"{rep.rotations} rotations vs SCRIPTED_POOL, {rep.elapsed_sec:.2f}s) ==="
    )
    for label, s, elim, surv in (
        ("FuzzyBot (OM=True)", rep.om_on, rep.on_mean_elim, rep.on_survival_rate),
        ("FuzzyBot (OM=False)", rep.om_off, rep.off_mean_elim, rep.off_survival_rate),
    ):
        ci = _fmt_ci(s.ci_lo, s.ci_hi)
        print(f"  {label:<22} {s.mean:>8.2f} bb  CI {ci}  elim={elim:.2f}  surv={100.0 * surv:.1f}%")
    d = rep.delta
    ci = _fmt_ci(d.ci_lo, d.ci_hi, signed=True)
    print(
        f"  Paired delta (On-Off): {d.mean:+8.2f} bb  CI {ci}  "
        f"p1={d.p_one_sided:.3g} p2={d.p_two_sided:.3g}  wins={d.wins}/{d.n}"
    )


def _print_switcher(rep: SwitcherReport) -> None:
    switches = ", ".join(str(s) for s in rep.switch_rotations) or "none"
    print(
        f"\n=== Exp 2: Switcher Adaptation ({rep.seeds} duplicate pairs = {rep.games} games, "
        f"{rep.rotations} fixed-100bb rotations, switches=[{switches}], {rep.elapsed_sec:.2f}s) ==="
    )
    print(f"  {'Window':<22} {'Rots':>4} {'OM=True bb/r':>13} {'OM=False bb/r':>14} {'Delta (On-Off)':>15} {'95% CI':>18} {'p1':>8}")
    for w in rep.windows:
        ci = _fmt_ci(w.delta.ci_lo, w.delta.ci_hi, signed=True)
        print(
            f"  {w.window:<22} {w.rotations_count:>4} {w.om_on.mean:>+13.3f} {w.om_off.mean:>+14.3f} "
            f"{w.delta.mean:>+15.3f} {ci:>18} {w.delta.p_one_sided:>8.3g}"
        )
    rec = rep.recovery
    if rec.events_total > 0:
        on_r = (
            f"{rec.on_mean_rots_to_positive:.2f} rots ({rec.on_mean_hands_to_positive:.1f} hands)"
            if rec.on_mean_rots_to_positive is not None
            else "n/a"
        )
        off_r = (
            f"{rec.off_mean_rots_to_positive:.2f} rots ({rec.off_mean_hands_to_positive:.1f} hands)"
            if rec.off_mean_rots_to_positive is not None
            else "n/a"
        )
        print(f"  Recovery to >0 cum bb: OM=True {rec.on_recovered}/{rec.events_total} in {on_r} | "
              f"OM=False {rec.off_recovered}/{rec.events_total} in {off_r}")
        d = rec.delta_post_switch_total_bb
        ci = _fmt_ci(d.ci_lo, d.ci_hi, signed=True)
        print(
            f"  Post-switch cum bb/seed: OM=True {rec.on_post_switch_total_bb.mean:+.2f} bb  "
            f"OM=False {rec.off_post_switch_total_bb.mean:+.2f} bb  "
            f"delta={d.mean:+.2f} bb  CI {ci}  p1={d.p_one_sided:.3g}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=8, help="number of base seeds (default: 8)")
    parser.add_argument("--rotations", type=int, default=20, help="rotations per game for Exp 1 & 3 (default: 20)")
    parser.add_argument("--switcher-rotations", type=int, default=150, help="rotations for Exp 2 Switcher (default: 150)")
    parser.add_argument("--switcher-period", type=int, default=50, help="SwitcherBot period (default: 50)")
    parser.add_argument("--first-seed", type=int, default=700_000, help="starting base seed (default: 700000)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="worker processes")
    parser.add_argument("--skip-tournament", action="store_true", help="skip Exp 1 chip tournament")
    parser.add_argument("--skip-switcher", action="store_true", help="skip Exp 2 Switcher adaptation")
    parser.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = AblationConfig(
        seeds=args.seeds,
        rotations=args.rotations,
        switcher_rotations=args.switcher_rotations,
        switcher_period=args.switcher_period,
        first_seed=args.first_seed,
        workers=args.workers,
        skip_tournament=args.skip_tournament,
        skip_switcher=args.skip_switcher,
    )
    report = run_ablation(cfg)
    if report.tournament is not None:
        _print_tournament(report.tournament)
    if report.om_ablation is not None:
        _print_om_ablation(report.om_ablation)
    if report.switcher is not None:
        _print_switcher(report.switcher)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.out}")


if __name__ == "__main__":
    main()
