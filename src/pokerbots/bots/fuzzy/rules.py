"""Fuzzy rule base for Bot B.

Each rule is data: IF antecedent THEN consequent. Firing strength is ``min``
over antecedent degrees. Five mutually exclusive rule groups govern all
decision contexts: ``OPENING_RULES``, ``RERAISE_RULES``,
``POSTFLOP_INITIATIVE_RULES``, ``POSTFLOP_DEFENSE_RULES``, and
``STACK_CALL_RULES``. General baseline rules cover the full decision grid;
targeted opponent, position, draw, and commitment rules smoothly shift the
Mamdani centroid as their conditions turn on.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """One Mamdani rule. ``antecedent`` maps variable -> term name."""

    name: str
    antecedent: dict[str, str]
    consequent: str


OPENING_RULES: tuple[Rule, ...] = (
    Rule("premium-opening-hand", {"opening": "premium"}, "aggressive"),
    Rule("position-appropriate-open", {"opening": "raise"}, "aggressive"),
    Rule("marginal-defend-at-good-price", {"opening": "defend", "edge": "sound"}, "passive"),
    Rule("marginal-defend-at-bad-price", {"opening": "defend", "edge": "poor"}, "very-passive"),
    Rule("widen-open-vs-loose-table",
         {"opening": "defend", "looseness": "loose", "aggression": "passive", "sample": "large"}, "moderate"),
    Rule("outside-opening-range", {"opening": "outside"}, "very-passive"),
)

RERAISE_RULES: tuple[Rule, ...] = (
    Rule("fold-weak-facing-raise", {"preflop_equity": "weak"}, "very-passive"),
    Rule("fold-marginal-at-bad-price", {"preflop_equity": "call", "edge": "poor"}, "very-passive"),
    Rule("call-marginal-at-sound-price",
         {"preflop_equity": "call", "edge": "sound", "commitment": "low"}, "passive"),
    Rule("fold-marginal-high-commit",
         {"preflop_equity": "call", "edge": "sound", "commitment": "high"}, "very-passive"),
    Rule("value-reraise-loose-passive",
         {"preflop_equity": "call", "edge": "sound", "looseness": "loose", "aggression": "passive",
          "sample": "large", "commitment": "low"}, "aggressive"),
    Rule("fold-reraise-bad-price",
         {"preflop_equity": "reraise", "edge": "poor"}, "very-passive"),
    Rule("reraise-strong-low-commit",
         {"preflop_equity": "reraise", "edge": "sound", "commitment": "low"}, "aggressive"),
    Rule("cautious-reraise-tight-passive",
         {"preflop_equity": "reraise", "edge": "sound", "looseness": "tight", "aggression": "passive",
          "sample": "large", "commitment": "low"}, "passive"),
    Rule("reraise-strong-short-stack",
         {"preflop_equity": "reraise", "edge": "sound", "commitment": "high", "spr": "short"}, "aggressive"),
    Rule("call-strong-deep-high-commit",
         {"preflop_equity": "reraise", "edge": "sound", "commitment": "high", "spr": "deep"}, "passive"),
)

POSTFLOP_INITIATIVE_RULES: tuple[Rule, ...] = (
    Rule("dominant-hand-at-deep-stack", {"equity": "dominant", "spr": "deep"}, "aggressive"),
    Rule("dominant-hand-at-short-stack", {"equity": "dominant", "spr": "short"}, "very-aggressive"),
    Rule("large-value-bet", {"equity": "ordinary", "hand": "premium", "commitment": "low"}, "aggressive"),
    Rule("short-stack-premium-shove",
         {"equity": "ordinary", "hand": "premium", "commitment": "high", "spr": "short"}, "very-aggressive"),
    Rule("pot-control-premium-deep",
         {"equity": "ordinary", "hand": "premium", "commitment": "high", "spr": "deep"}, "moderate"),
    Rule("modest-value-bet", {"equity": "ordinary", "hand": "value", "commitment": "low"}, "moderate"),
    Rule("value-bet-vs-loose-passive",
         {"equity": "ordinary", "hand": "value", "looseness": "loose", "aggression": "passive",
          "sample": "large", "commitment": "low"}, "very-aggressive"),
    Rule("short-stack-value-bet",
         {"equity": "ordinary", "hand": "value", "commitment": "high", "spr": "short"}, "aggressive"),
    Rule("pot-control-value-deep-oop",
         {"equity": "ordinary", "hand": "value", "commitment": "high", "spr": "deep", "position": "oop"}, "passive"),
    Rule("bet-value-deep-ip",
         {"equity": "ordinary", "hand": "value", "commitment": "high", "spr": "deep", "position": "ip"}, "moderate"),
    Rule("check-thin-baseline", {"equity": "ordinary", "hand": "thin"}, "passive"),
    Rule("semibluff-strong-draw-high-fe",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "fold_equity": "high", "commitment": "low"},
         "aggressive"),
    Rule("semibluff-medium-draw-ip-high-fe",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "fold_equity": "high",
          "position": "ip", "commitment": "low"}, "aggressive"),
    Rule("bet-thin-sound-ip-high-fe",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound",
          "fold_equity": "high", "position": "ip", "commitment": "low"}, "aggressive"),
    Rule("bet-strong-combo-ip",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "edge": "sound",
          "position": "ip", "fold_equity": "low", "commitment": "low"}, "aggressive"),
    Rule("thin-value-against-loose-passive",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "looseness": "loose", "aggression": "passive",
          "sample": "large", "fold_equity": "low", "commitment": "low"}, "aggressive"),
    Rule("cbet-thin-ip-vs-regular",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "position": "ip",
          "looseness": "neutral", "aggression": "neutral", "sample": "large",
          "fold_equity": "low", "commitment": "low"}, "aggressive"),
)

POSTFLOP_DEFENSE_RULES: tuple[Rule, ...] = (
    Rule("defend-dominant-deep-stack", {"equity": "dominant", "spr": "deep"}, "aggressive"),
    Rule("defend-dominant-short-stack", {"equity": "dominant", "spr": "short"}, "very-aggressive"),
    Rule("raise-premium-facing-bet",
         {"equity": "ordinary", "hand": "premium", "edge": "sound", "commitment": "low"}, "aggressive"),
    Rule("raise-premium-short-stack",
         {"equity": "ordinary", "hand": "premium", "edge": "sound", "commitment": "high", "spr": "short"},
         "very-aggressive"),
    Rule("call-premium-deep-high-commit",
         {"equity": "ordinary", "hand": "premium", "edge": "sound", "commitment": "high", "spr": "deep"}, "passive"),
    Rule("fold-premium-bad-odds", {"equity": "ordinary", "hand": "premium", "edge": "poor"}, "very-passive"),
    Rule("call-value-facing-bet", {"equity": "ordinary", "hand": "value", "edge": "sound"}, "passive"),
    Rule("raise-value-cheap-bet",
         {"equity": "ordinary", "hand": "value", "edge": "sound", "pot_odds": "cheap", "commitment": "low"},
         "aggressive"),
    Rule("fold-value-bad-odds", {"equity": "ordinary", "hand": "value", "edge": "poor"}, "very-passive"),
    Rule("bluff-catch-value-vs-aggressive",
         {"equity": "ordinary", "hand": "value", "edge": "poor", "pot_odds": "cheap",
          "aggression": "aggressive", "sample": "large"}, "moderate"),
    Rule("call-thin-cheap-bet",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "pot_odds": "cheap"}, "passive"),
    Rule("call-thin-moderate-bet",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "pot_odds": "moderate"}, "passive"),
    Rule("fold-thin-high-commit-expensive",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "pot_odds": "expensive", "commitment": "high"},
         "very-passive"),
    Rule("fold-thin-tight-expensive",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "pot_odds": "expensive", "looseness": "tight"},
         "very-passive"),
    Rule("call-thin-expensive-neutral",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "pot_odds": "expensive",
          "looseness": "neutral", "commitment": "low"}, "passive"),
    Rule("call-thin-expensive-loose",
         {"equity": "ordinary", "hand": "thin", "edge": "sound", "pot_odds": "expensive",
          "looseness": "loose", "commitment": "low"}, "passive"),
    Rule("fold-thin-poor-edge", {"equity": "ordinary", "hand": "thin", "edge": "poor"}, "very-passive"),
    Rule("call-strong-draw-cheap",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "strong", "pot_odds": "cheap"}, "moderate"),
    Rule("call-strong-draw-moderate",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "strong", "pot_odds": "moderate"},
         "moderate"),
    Rule("call-medium-draw-cheap-loose",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "medium", "pot_odds": "cheap",
          "looseness": "loose", "sample": "large"}, "moderate"),
)

STACK_CALL_RULES: tuple[Rule, ...] = (
    Rule("fold-to-unprofitable-stack-call", {"edge": "poor"}, "very-passive"),
    Rule("take-profitable-stack-call", {"edge": "sound"}, "passive"),
)

RULES = POSTFLOP_INITIATIVE_RULES + POSTFLOP_DEFENSE_RULES

ALL_RULES = (
    OPENING_RULES
    + RERAISE_RULES
    + POSTFLOP_INITIATIVE_RULES
    + POSTFLOP_DEFENSE_RULES
    + STACK_CALL_RULES
)
