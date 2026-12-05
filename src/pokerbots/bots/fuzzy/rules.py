"""Fuzzy rule base for Bot B.

Each rule is data: IF antecedent THEN consequent. Firing strength is ``min``
over antecedent degrees. Five mutually exclusive rule groups govern all
decision contexts: ``OPENING_RULES``, ``RERAISE_RULES``,
``POSTFLOP_INITIATIVE_RULES``, ``POSTFLOP_DEFENSE_RULES``, and
``STACK_CALL_RULES``. Opponent rules smoothly transition from ``sample=small``
(prior) to ``sample=large`` (empirical).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """One Mamdani rule. ``antecedent`` maps variable -> term name."""

    name: str
    antecedent: dict[str, str]
    consequent: str


def _expand(prefix: str, base: dict[str, str], axis: str, terms: tuple[str, ...], consequent: str) -> tuple[Rule, ...]:
    """Expand a rule template over multiple terms of one axis."""
    return tuple(Rule(f"{prefix}-{t}", {**base, axis: t}, consequent) for t in terms)


OPENING_RULES: tuple[Rule, ...] = (
    Rule("premium-opening-hand", {"opening": "premium"}, "aggressive"),
    Rule("position-appropriate-open", {"opening": "raise"}, "moderate"),
    Rule("marginal-defend-prior-good", {"opening": "defend", "edge": "sound", "sample": "small"}, "passive"),
    Rule("marginal-defend-prior-poor", {"opening": "defend", "edge": "poor", "sample": "small"}, "very-passive"),
    Rule("widen-open-vs-loose-table", {"opening": "defend", "looseness": "loose", "sample": "large"}, "moderate"),
    *_expand("defend-good-price", {"opening": "defend", "edge": "sound", "sample": "large"},
             "looseness", ("tight", "neutral"), "passive"),
    *_expand("defend-bad-price", {"opening": "defend", "edge": "poor", "sample": "large"},
             "looseness", ("tight", "neutral"), "very-passive"),
    Rule("outside-opening-range", {"opening": "outside"}, "very-passive"),
)

RERAISE_RULES: tuple[Rule, ...] = (
    # Weak preflop equity facing a raise
    Rule("fold-weak-facing-raise", {"preflop_equity": "weak", "edge": "poor"}, "very-passive"),
    Rule("call-weak-cheap-speculative", {"preflop_equity": "weak", "edge": "sound", "commitment": "low"}, "passive"),
    Rule("fold-weak-high-commit", {"preflop_equity": "weak", "edge": "sound", "commitment": "high"}, "very-passive"),
    # Calling-tier preflop equity
    Rule("fold-marginal-at-bad-price", {"preflop_equity": "call", "edge": "poor"}, "very-passive"),
    Rule("call-raise-prior", {"preflop_equity": "call", "edge": "sound", "sample": "small"}, "passive"),
    *_expand("flat-call-tight-or-neutral", {"preflop_equity": "call", "edge": "sound", "sample": "large"},
             "looseness", ("tight", "neutral"), "passive"),
    Rule("value-reraise-loose-passive",
         {"preflop_equity": "call", "edge": "sound", "looseness": "loose", "aggression": "passive",
          "sample": "large", "commitment": "low"}, "moderate"),
    Rule("flat-call-loose-aggressive",
         {"preflop_equity": "call", "edge": "sound", "looseness": "loose", "aggression": "aggressive",
          "sample": "large", "commitment": "low"}, "passive"),
    Rule("flat-call-loose-neutral",
         {"preflop_equity": "call", "edge": "sound", "looseness": "loose", "aggression": "neutral",
          "sample": "large"}, "passive"),
    *_expand("call-loose-high-commit",
             {"preflop_equity": "call", "edge": "sound", "looseness": "loose", "sample": "large", "commitment": "high"},
             "aggression", ("passive", "aggressive"), "passive"),
    # Reraise-tier preflop equity
    Rule("fold-reraise-bad-price-high-commit",
         {"preflop_equity": "reraise", "edge": "poor", "commitment": "high"}, "very-passive"),
    Rule("call-reraise-marginal-price",
         {"preflop_equity": "reraise", "edge": "poor", "commitment": "low"}, "passive"),
    Rule("reraise-strong-prior-low",
         {"preflop_equity": "reraise", "edge": "sound", "sample": "small", "commitment": "low"}, "aggressive"),
    Rule("reraise-strong-prior-short",
         {"preflop_equity": "reraise", "edge": "sound", "sample": "small", "commitment": "high", "spr": "short"},
         "aggressive"),
    Rule("call-strong-prior-deep-high",
         {"preflop_equity": "reraise", "edge": "sound", "sample": "small", "commitment": "high", "spr": "deep"},
         "passive"),
    Rule("cautious-reraise-tight-passive",
         {"preflop_equity": "reraise", "edge": "sound", "looseness": "tight", "aggression": "passive",
          "sample": "large", "commitment": "low"}, "moderate"),
    Rule("call-tight-passive-high-commit",
         {"preflop_equity": "reraise", "edge": "sound", "looseness": "tight", "aggression": "passive",
          "sample": "large", "commitment": "high"}, "passive"),
    *_expand("reraise-tight-opener-low",
             {"preflop_equity": "reraise", "edge": "sound", "looseness": "tight", "sample": "large",
              "commitment": "low"},
             "aggression", ("neutral", "aggressive"), "aggressive"),
    *_expand("reraise-tight-opener-short",
             {"preflop_equity": "reraise", "edge": "sound", "looseness": "tight", "sample": "large",
              "commitment": "high", "spr": "short"},
             "aggression", ("neutral", "aggressive"), "aggressive"),
    *_expand("call-tight-opener-deep-high",
             {"preflop_equity": "reraise", "edge": "sound", "looseness": "tight", "sample": "large",
              "commitment": "high", "spr": "deep"},
             "aggression", ("neutral", "aggressive"), "passive"),
    Rule("cautious-reraise-neutral-passive",
         {"preflop_equity": "reraise", "edge": "sound", "looseness": "neutral", "aggression": "passive",
          "sample": "large", "commitment": "low"}, "moderate"),
    Rule("call-neutral-passive-high-commit",
         {"preflop_equity": "reraise", "edge": "sound", "looseness": "neutral", "aggression": "passive",
          "sample": "large", "commitment": "high"}, "passive"),
    *_expand("reraise-neutral-low",
             {"preflop_equity": "reraise", "edge": "sound", "looseness": "neutral", "sample": "large",
              "commitment": "low"},
             "aggression", ("neutral", "aggressive"), "aggressive"),
    *_expand("reraise-neutral-short",
             {"preflop_equity": "reraise", "edge": "sound", "looseness": "neutral", "sample": "large",
              "commitment": "high", "spr": "short"},
             "aggression", ("neutral", "aggressive"), "aggressive"),
    *_expand("call-neutral-deep-high",
             {"preflop_equity": "reraise", "edge": "sound", "looseness": "neutral", "sample": "large",
              "commitment": "high", "spr": "deep"},
             "aggression", ("neutral", "aggressive"), "passive"),
    Rule("reraise-loose-opener",
         {"preflop_equity": "reraise", "edge": "sound", "looseness": "loose", "sample": "large"}, "aggressive"),
)

POSTFLOP_INITIATIVE_RULES: tuple[Rule, ...] = (
    # Dominant hands
    Rule("dominant-hand-at-deep-stack", {"equity": "dominant", "spr": "deep"}, "aggressive"),
    Rule("dominant-hand-at-short-stack", {"equity": "dominant", "spr": "short"}, "very-aggressive"),
    # Premium ordinary hands
    Rule("large-value-bet", {"equity": "ordinary", "hand": "premium", "commitment": "low"}, "aggressive"),
    Rule("short-stack-premium-bet",
         {"equity": "ordinary", "hand": "premium", "commitment": "high", "spr": "short"}, "aggressive"),
    Rule("pot-control-premium-high-commit",
         {"equity": "ordinary", "hand": "premium", "commitment": "high", "spr": "deep"}, "moderate"),
    # Value hands
    Rule("modest-value-bet",
         {"equity": "ordinary", "hand": "value", "sample": "small", "commitment": "low"}, "moderate"),
    Rule("value-bet-vs-loose-passive",
         {"equity": "ordinary", "hand": "value", "looseness": "loose", "aggression": "passive",
          "sample": "large", "commitment": "low"}, "aggressive"),
    *_expand("value-bet-vs-field",
             {"equity": "ordinary", "hand": "value", "sample": "large", "commitment": "low"},
             "looseness", ("tight", "neutral"), "moderate"),
    *_expand("value-bet-vs-loose-active",
             {"equity": "ordinary", "hand": "value", "looseness": "loose", "sample": "large", "commitment": "low"},
             "aggression", ("neutral", "aggressive"), "moderate"),
    Rule("short-stack-value-bet",
         {"equity": "ordinary", "hand": "value", "commitment": "high", "spr": "short"}, "moderate"),
    Rule("check-value-deep-high-commit",
         {"equity": "ordinary", "hand": "value", "commitment": "high", "spr": "deep"}, "passive"),
    # Thin hands + strong draws (semi-bluff vs check)
    Rule("semibluff-strong-draw",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "fold_equity": "high", "commitment": "low"},
         "moderate"),
    Rule("check-strong-draw-high-commit",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "fold_equity": "high", "commitment": "high"},
         "passive"),
    Rule("check-strong-draw-low-fe",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "fold_equity": "low", "edge": "poor"}, "passive"),
    Rule("bet-strong-combo-ip",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "fold_equity": "low", "edge": "sound",
          "position": "ip", "commitment": "low"}, "moderate"),
    Rule("check-strong-combo-ip-high-commit",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "fold_equity": "low", "edge": "sound",
          "position": "ip", "commitment": "high"}, "passive"),
    Rule("check-strong-combo-oop",
         {"equity": "ordinary", "hand": "thin", "draw": "strong", "fold_equity": "low", "edge": "sound",
          "position": "oop"}, "passive"),
    # Thin hands + medium draws
    Rule("semibluff-medium-draw-ip",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "high",
          "commitment": "low"}, "moderate"),
    Rule("check-medium-draw-ip-high-commit",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "high",
          "commitment": "high"}, "passive"),
    Rule("check-medium-draw-oop",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "oop"}, "passive"),
    Rule("check-medium-draw-low-fe-poor",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "low",
          "edge": "poor"}, "passive"),
    Rule("check-medium-draw-low-fe-sound-prior",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "low",
          "edge": "sound", "sample": "small"}, "passive"),
    Rule("thin-value-medium-draw-vs-calling-station",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "low",
          "edge": "sound", "looseness": "loose", "aggression": "passive", "sample": "large", "commitment": "low"},
         "moderate"),
    Rule("check-medium-draw-loose-passive-high-commit",
         {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "low",
          "edge": "sound", "looseness": "loose", "aggression": "passive", "sample": "large", "commitment": "high"},
         "passive"),
    *_expand("check-medium-draw-sound-tight-neutral",
             {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "low",
              "edge": "sound", "sample": "large"},
             "looseness", ("tight", "neutral"), "passive"),
    *_expand("check-medium-draw-sound-loose-active",
             {"equity": "ordinary", "hand": "thin", "draw": "medium", "position": "ip", "fold_equity": "low",
              "edge": "sound", "looseness": "loose", "sample": "large"},
             "aggression", ("neutral", "aggressive"), "passive"),
    # Thin hands + weak draws (air OOP checks vs IP bluffs vs thin value vs calling stations)
    Rule("check-air-oop",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "position": "oop", "edge": "poor"}, "passive"),
    Rule("bluff-air-ip",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "position": "ip", "fold_equity": "high",
          "commitment": "low"}, "moderate"),
    Rule("check-air-ip-high-commit",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "position": "ip", "fold_equity": "high",
          "commitment": "high"}, "passive"),
    Rule("check-air-ip-low-fe",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "position": "ip", "fold_equity": "low",
          "edge": "poor"}, "passive"),
    Rule("thin-value-against-loose-passive",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "looseness": "loose",
          "aggression": "passive", "sample": "large", "commitment": "low"}, "moderate"),
    Rule("check-thin-value-loose-passive-high-commit",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "looseness": "loose",
          "aggression": "passive", "sample": "large", "commitment": "high"}, "passive"),
    Rule("check-thin-sound-prior-oop",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "position": "oop",
          "sample": "small"}, "passive"),
    Rule("check-thin-sound-prior-low-fe",
         {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "position": "ip",
          "fold_equity": "low", "sample": "small"}, "passive"),
    *_expand("check-thin-sound-oop",
             {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "position": "oop",
              "sample": "large"},
             "looseness", ("tight", "neutral"), "passive"),
    *_expand("check-thin-sound-ip-low-fe",
             {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "position": "ip",
              "fold_equity": "low", "sample": "large"},
             "looseness", ("tight", "neutral"), "passive"),
    *_expand("check-thin-sound-loose-active-oop",
             {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "position": "oop",
              "looseness": "loose", "sample": "large"},
             "aggression", ("neutral", "aggressive"), "passive"),
    *_expand("check-thin-sound-loose-active-ip-low-fe",
             {"equity": "ordinary", "hand": "thin", "draw": "weak", "edge": "sound", "position": "ip",
              "fold_equity": "low", "looseness": "loose", "sample": "large"},
             "aggression", ("neutral", "aggressive"), "passive"),
)

POSTFLOP_DEFENSE_RULES: tuple[Rule, ...] = (
    # Dominant hands facing a bet
    Rule("defend-dominant-deep-stack", {"equity": "dominant", "spr": "deep"}, "aggressive"),
    Rule("defend-dominant-short-stack", {"equity": "dominant", "spr": "short"}, "very-aggressive"),
    # Premium ordinary hands facing a bet
    Rule("raise-premium-facing-bet",
         {"equity": "ordinary", "hand": "premium", "edge": "sound", "commitment": "low"}, "aggressive"),
    Rule("raise-premium-short-stack",
         {"equity": "ordinary", "hand": "premium", "edge": "sound", "commitment": "high", "spr": "short"},
         "aggressive"),
    Rule("call-premium-deep-high-commit",
         {"equity": "ordinary", "hand": "premium", "edge": "sound", "commitment": "high", "spr": "deep"}, "passive"),
    Rule("call-premium-cheap-marginal",
         {"equity": "ordinary", "hand": "premium", "edge": "poor", "pot_odds": "cheap"}, "passive"),
    *_expand("fold-premium-bad-odds", {"equity": "ordinary", "hand": "premium", "edge": "poor"},
             "pot_odds", ("moderate", "expensive"), "very-passive"),
    # Value hands facing a bet
    *_expand("raise-value-affordable",
             {"equity": "ordinary", "hand": "value", "edge": "sound", "commitment": "low"},
             "pot_odds", ("cheap", "moderate"), "moderate"),
    *_expand("call-value-high-commit",
             {"equity": "ordinary", "hand": "value", "edge": "sound", "commitment": "high"},
             "pot_odds", ("cheap", "moderate"), "passive"),
    Rule("call-value-expensive-bet",
         {"equity": "ordinary", "hand": "value", "edge": "sound", "pot_odds": "expensive"}, "passive"),
    Rule("bluff-catch-value-vs-loose-aggressive",
         {"equity": "ordinary", "hand": "value", "edge": "poor", "pot_odds": "cheap",
          "looseness": "loose", "aggression": "aggressive", "sample": "large"}, "passive"),
    Rule("fold-value-poor-edge-prior",
         {"equity": "ordinary", "hand": "value", "edge": "poor", "pot_odds": "cheap", "sample": "small"},
         "very-passive"),
    *_expand("fold-value-poor-edge-tight-neutral",
             {"equity": "ordinary", "hand": "value", "edge": "poor", "pot_odds": "cheap", "sample": "large"},
             "looseness", ("tight", "neutral"), "very-passive"),
    *_expand("fold-value-poor-edge-non-aggr-loose",
             {"equity": "ordinary", "hand": "value", "edge": "poor", "pot_odds": "cheap",
              "looseness": "loose", "sample": "large"},
             "aggression", ("passive", "neutral"), "very-passive"),
    *_expand("fold-value-bad-odds", {"equity": "ordinary", "hand": "value", "edge": "poor"},
             "pot_odds", ("moderate", "expensive"), "very-passive"),
    # Thin hands facing a bet with sound edge
    Rule("call-thin-sound-edge", {"equity": "ordinary", "hand": "thin", "edge": "sound"}, "passive"),
    # Thin hands with poor edge + strong draw
    *_expand("call-strong-draw-affordable",
             {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "strong"},
             "pot_odds", ("cheap", "moderate"), "passive"),
    Rule("fold-strong-draw-expensive",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "strong", "pot_odds": "expensive"},
         "very-passive"),
    # Thin hands with poor edge + medium draw
    Rule("call-medium-draw-cheap-prior",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "medium", "pot_odds": "cheap",
          "sample": "small"}, "passive"),
    *_expand("call-medium-draw-cheap-loose-neutral",
             {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "medium", "pot_odds": "cheap",
              "sample": "large"},
             "looseness", ("neutral", "loose"), "passive"),
    Rule("fold-medium-draw-cheap-vs-tight",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "medium", "pot_odds": "cheap",
          "looseness": "tight", "sample": "large"}, "very-passive"),
    *_expand("fold-medium-draw-bad-odds",
             {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "medium"},
             "pot_odds", ("moderate", "expensive"), "very-passive"),
    # Thin hands with poor edge + weak draw (MDF bluff-catching vs loose-aggressive at cheap odds)
    Rule("bluff-catch-weak-cheap-vs-loose-aggressive",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "weak", "pot_odds": "cheap",
          "looseness": "loose", "aggression": "aggressive", "sample": "large"}, "passive"),
    Rule("fold-weak-cheap-prior",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "weak", "pot_odds": "cheap",
          "sample": "small"}, "very-passive"),
    Rule("fold-weak-cheap-vs-tight",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "weak", "pot_odds": "cheap",
          "looseness": "tight", "sample": "large"}, "very-passive"),
    *_expand("fold-weak-cheap-non-aggr-loose",
             {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "weak", "pot_odds": "cheap",
              "looseness": "loose", "sample": "large"},
             "aggression", ("passive", "neutral"), "very-passive"),
    Rule("fold-weak-cheap-vs-neutral",
         {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "weak", "pot_odds": "cheap",
          "looseness": "neutral", "sample": "large"}, "very-passive"),
    *_expand("fold-weak-bad-odds",
             {"equity": "ordinary", "hand": "thin", "edge": "poor", "draw": "weak"},
             "pot_odds", ("moderate", "expensive"), "very-passive"),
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
