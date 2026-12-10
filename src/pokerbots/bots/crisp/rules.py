"""Layer 2 of Bot A: an ordered list of IF-THEN rules.

Each rule maps the discrete facts to an intent (fold, check/call, bluff,
value or shove). The rules are checked in order and the first one whose
condition is true is used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pokerbots.bots.crisp.facts import FE_HIGH, TIER_RANK, Facts

FOLD = "fold"
CHECK_CALL = "check_call"
BLUFF = "bluff"
VALUE = "value"
SHOVE = "shove"


@dataclass(frozen=True)
class Rule:
    name: str
    condition: str                   # the IF part, shown by explain()
    when: Callable[[Facts], bool]    # True when the rule applies
    then: Callable[[Facts], str]     # the intent; only R1 depends on the facts


def facing_all_in(f: Facts) -> bool:
    return f.facing == "all-in"


def call_all_in_if_priced(f: Facts) -> str:
    if f.n.equity > f.n.pot_odds:
        return CHECK_CALL
    return FOLD


def short_with_playable_hand(f: Facts) -> bool:
    if f.depth != "short" or f.hand_tier is None:
        return False
    return TIER_RANK[f.hand_tier] <= TIER_RANK["playable"]


def big_edge_vs_station(f: Facts) -> bool:
    return f.edge == "big" and f.villain_type == "station"


def big_edge(f: Facts) -> bool:
    return f.edge == "big"


def thin_edge_with_fold_equity(f: Facts) -> bool:
    return f.edge == "thin" and f.fold_equity == "high" and f.facing in ("nothing", "bet")


def thin_edge(f: Facts) -> bool:
    return f.edge == "thin"


def heads_up_bluff_spot(f: Facts) -> bool:
    return (f.edge == "negative"
            and f.fold_equity == "high"
            and f.pot_type == "heads-up"
            and f.villain_type != "unknown"
            and f.facing in ("nothing", "bet"))


def always(_f: Facts) -> bool:
    return True


def intent_shove(_f: Facts) -> str:
    return SHOVE


def intent_value(_f: Facts) -> str:
    return VALUE


def intent_bluff(_f: Facts) -> str:
    return BLUFF


def intent_check_call(_f: Facts) -> str:
    return CHECK_CALL


def intent_fold(_f: Facts) -> str:
    return FOLD


RULES: tuple[Rule, ...] = (
    Rule("R1", "facing=all-in", facing_all_in, call_all_in_if_priced),
    Rule("R2", "depth=short AND hand_tier>=playable", short_with_playable_hand, intent_shove),
    Rule("R3", "edge=big AND villain_type=station", big_edge_vs_station, intent_value),
    Rule("R4", "edge=big", big_edge, intent_value),
    Rule("R5", f"edge=thin AND fold_equity>={FE_HIGH} AND facing<=bet", thin_edge_with_fold_equity, intent_bluff),
    Rule("R6", "edge=thin", thin_edge, intent_check_call),
    Rule("R7", f"edge=negative AND fold_equity>={FE_HIGH} AND heads-up AND villain known AND facing<=bet",
         heads_up_bluff_spot, intent_bluff),
    Rule("R8", "default", always, intent_fold),
)


def fire(facts: Facts) -> tuple[Rule, str]:
    """Return the first rule whose condition holds, and the intent it gives."""
    for rule in RULES:
        if rule.when(facts):
            return rule, rule.then(facts)
    # R8 always matches, so the loop above always returns.
    raise RuntimeError("no crisp rule matched")
