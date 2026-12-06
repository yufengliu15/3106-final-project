"""Bot B ablation and adaptation benchmark suite (Proposal Experiments 1-3)."""

from __future__ import annotations

from pokerbots.analysis.fuzzy_ablation.runner import (
    AblationConfig,
    AblationReport,
    OmAblationReport,
    RecoveryMetrics,
    SwitcherReport,
    SwitcherWindowRow,
    TournamentBotRow,
    TournamentReport,
    run_ablation,
    run_chip_tournament,
    run_om_ablation,
    run_switcher_adaptation,
)
from pokerbots.analysis.fuzzy_ablation.stats import MeanSummary, PairedSummary, bootstrap_ci

__all__ = [
    "AblationConfig",
    "AblationReport",
    "MeanSummary",
    "OmAblationReport",
    "PairedSummary",
    "RecoveryMetrics",
    "SwitcherReport",
    "SwitcherWindowRow",
    "TournamentBotRow",
    "TournamentReport",
    "bootstrap_ci",
    "run_ablation",
    "run_chip_tournament",
    "run_om_ablation",
    "run_switcher_adaptation",
]
