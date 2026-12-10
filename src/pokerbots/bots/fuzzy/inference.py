from __future__ import annotations

from pokerbots.bots.fuzzy.membership import OUTPUT_SETS, fuzzify
from pokerbots.bots.fuzzy.rules import RULES, Rule

# Output universe sampled at 0.00, 0.01, ..., 1.00.
GRID: tuple[float, ...] = tuple(i / 100 for i in range(101))


def _output_shapes() -> dict[str, tuple[float, ...]]:
    """Membership of every output term at each GRID point."""
    shapes = {}
    for term, mf in OUTPUT_SETS.items():
        values = []
        for x in GRID:
            values.append(mf.degree(x))
        shapes[term] = tuple(values)
    return shapes


# The output shapes never change, so compute them once at import.
_SHAPES = _output_shapes()


def _rule_strength(rule: Rule, degrees: dict[str, dict[str, float]]) -> float:
    """Firing strength of a rule: the min over its antecedent terms (fuzzy AND)."""
    strength = None
    for var, term in rule.antecedent.items():
        degree = degrees[var][term]
        if strength is None or degree < strength:
            strength = degree
    return strength


def infer(crisp: dict[str, float], rules: tuple[Rule, ...] = RULES) -> tuple[float, dict[str, float]]:
    """Mamdani inference: fuzzify, fire rules, aggregate with max, centroid defuzzify.

    Returns the crisp score in [0, 1] and each rule's firing strength.
    """
    degrees = {}
    for var, x in crisp.items():
        degrees[var] = fuzzify(var, x)
    strengths = {}
    for rule in rules:
        strengths[rule.name] = _rule_strength(rule, degrees)

    aggregate = [0.0] * len(GRID)
    for rule in rules:
        level = strengths[rule.name]
        if level <= 0.0:
            continue
        for i, m in enumerate(_SHAPES[rule.consequent]):
            aggregate[i] = max(aggregate[i], min(level, m))

    total = sum(aggregate)
    weighted = []
    for i, m in enumerate(aggregate):
        weighted.append(GRID[i] * m)
    if total <= 0.0:
        raise ValueError(f"No fuzzy rule fired for inputs: {crisp!r}")
    score = sum(weighted) / total
    # Keep floating-point noise from changing the action at a band boundary.
    return round(score, 12), strengths
