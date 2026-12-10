from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Triangular:
    a: float
    c: float
    b: float

    def degree(self, x: float) -> float:
        if x <= self.a or x >= self.b:
            return 0.0
        if x < self.c:
            return (x - self.a) / (self.c - self.a)
        return (self.b - x) / (self.b - self.c)


@dataclass(frozen=True)
class Trapezoidal:
    a: float
    b: float
    c: float
    d: float

    def degree(self, x: float) -> float:
        if x <= self.a:
            return 1.0 if self.a == self.b else 0.0
        if x >= self.d:
            return 1.0 if self.c == self.d else 0.0
        if x <= self.b:
            return (x - self.a) / (self.b - self.a)
        if x <= self.c:
            return 1.0
        return (self.d - x) / (self.d - self.c)


Membership = Triangular | Trapezoidal

# Input universes: variable -> term -> fuzzy set.
INPUT_SETS: dict[str, dict[str, Membership]] = {
    "hand": {
        "thin": Trapezoidal(0.0, 0.0, 0.58, 0.68),
        "value": Trapezoidal(0.58, 0.68, 0.80, 0.88),
        "premium": Trapezoidal(0.80, 0.88, 1.0, 1.0),
    },
    "equity": {
        "ordinary": Trapezoidal(0.0, 0.0, 0.95, 0.99),
        "dominant": Trapezoidal(0.95, 0.99, 1.0, 1.0),
    },
    "preflop_equity": {
        "weak": Trapezoidal(0.0, 0.0, 0.44, 0.56),
        "call": Triangular(0.44, 0.56, 0.70),
        "reraise": Trapezoidal(0.56, 0.70, 1.0, 1.0),
    },
    "pot_odds": {
        "cheap": Trapezoidal(0.0, 0.0, 0.12, 0.22),
        "moderate": Triangular(0.12, 0.22, 0.34),
        "expensive": Trapezoidal(0.26, 0.36, 1.0, 1.0),
    },
    "looseness": {
        "tight": Trapezoidal(0.0, 0.0, 0.20, 0.35),
        "neutral": Triangular(0.20, 0.35, 0.50),
        "loose": Trapezoidal(0.35, 0.50, 1.0, 1.0),
    },
    "aggression": {
        "passive": Trapezoidal(0.0, 0.0, 0.80, 1.50),
        "neutral": Triangular(0.80, 1.50, 2.50),
        "aggressive": Trapezoidal(1.50, 2.50, 10.0, 10.0),
    },
    "sample": {
        "large": Trapezoidal(5.0, 15.0, 50.0, 50.0),
    },
    "opening": {
        "premium": Trapezoidal(0.0, 0.0, 0.64, 0.77),
        "raise": Trapezoidal(0.64, 0.77, 0.92, 1.04),
        "defend": Trapezoidal(0.92, 1.04, 1.12, 1.24),
        "outside": Trapezoidal(1.12, 1.24, 10.0, 10.0),
    },
    "edge": {
        "poor": Trapezoidal(-1.0, -1.0, -0.025, 0.025),
        "sound": Trapezoidal(-0.025, 0.025, 1.0, 1.0),
    },
    "spr": {
        "short": Trapezoidal(0.0, 0.0, 1.15, 1.85),
        "deep": Trapezoidal(1.15, 1.85, 100.0, 100.0),
    },
    "fold_equity": {
        "low": Trapezoidal(0.0, 0.0, 0.48, 0.64),
        "high": Trapezoidal(0.48, 0.64, 1.0, 1.0),
    },
    "position": {
        "oop": Trapezoidal(0.0, 0.0, 0.25, 0.75),
        "ip": Trapezoidal(0.25, 0.75, 1.0, 1.0),
    },
    "draw": {
        "weak": Trapezoidal(0.0, 0.0, 0.20, 0.45),
        "medium": Triangular(0.20, 0.45, 0.70),
        "strong": Trapezoidal(0.45, 0.70, 1.0, 1.0),
    },
    "commitment": {
        "low": Trapezoidal(0.0, 0.0, 0.25, 0.50),
        "high": Trapezoidal(0.25, 0.50, 1.0, 1.0),
    },
}

UNIVERSE_BOUNDS: dict[str, tuple[float, float]] = {
    "hand": (0.0, 1.0),
    "equity": (0.0, 1.0),
    "preflop_equity": (0.0, 1.0),
    "pot_odds": (0.0, 1.0),
    "looseness": (0.0, 1.0),
    "aggression": (0.0, 10.0),
    "sample": (0.0, 50.0),
    "opening": (0.0, 10.0),
    "edge": (-1.0, 1.0),
    "spr": (0.0, 100.0),
    "fold_equity": (0.0, 1.0),
    "position": (0.0, 1.0),
    "draw": (0.0, 1.0),
    "commitment": (0.0, 1.0),
}

# Each triangle is symmetric around a score inside its action band. Its
# centroid stays in that band when the term fires alone, even after clipping.
OUTPUT_SETS: dict[str, Triangular] = {
    "very-passive": Triangular(0.00, 0.10, 0.20),
    "passive": Triangular(0.18, 0.34, 0.50),
    "moderate": Triangular(0.46, 0.62, 0.78),
    "aggressive": Triangular(0.72, 0.82, 0.92),
    "very-aggressive": Triangular(0.90, 0.95, 1.00),
}


def fuzzify(variable: str, x: float) -> dict[str, float]:
    """Degree of membership of x in every term of the given input variable."""
    degrees = {}
    for term, mf in INPUT_SETS[variable].items():
        degrees[term] = mf.degree(x)
    return degrees
