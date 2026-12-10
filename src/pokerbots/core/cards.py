from __future__ import annotations

from functools import lru_cache

from treys import Card

RANKS = "23456789TJQKA"
SUITS = "SHDC"


def _full_deck() -> tuple[str, ...]:
    deck = []
    for suit in SUITS:
        for rank in RANKS:
            deck.append(suit + rank)
    return tuple(deck)


FULL_DECK = _full_deck()


def rank_of(card: str) -> int:
    return RANKS.index(card[1])


def suit_of(card: str) -> str:
    return card[0]


@lru_cache(maxsize=None)
def to_treys(card: str) -> int:
    return Card.new(card[1] + card[0].lower())


def hand_class(hole: tuple[str, str]) -> str:
    a, b = sorted(hole, key=rank_of, reverse=True)
    ra, rb = a[1], b[1]
    if ra == rb:
        return ra + rb
    return ra + rb + ("s" if a[0] == b[0] else "o")


def all_hand_classes() -> list[str]:
    out = []
    for i in range(12, -1, -1):
        for j in range(i, -1, -1):
            if i == j:
                out.append(RANKS[i] * 2)
            else:
                out.append(RANKS[i] + RANKS[j] + "s")
                out.append(RANKS[i] + RANKS[j] + "o")
    return out


def class_combos(cls: str) -> int:
    if len(cls) == 2:
        return 6
    return 4 if cls[2] == "s" else 12
