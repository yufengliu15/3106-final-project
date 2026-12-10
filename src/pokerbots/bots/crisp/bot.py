"""Bot A (CrispBot): a crisp rule-based poker bot.

Layer 0/1 (facts.py) turns the observation into numbers and discrete facts,
layer 2 (rules.py) picks an intent with an ordered rule list, and layer 3
(this file) chooses the legal action with the best expected value that the
intent allows.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

from phevaluator import evaluate_cards

from pokerbots.bots.crisp.facts import Facts, build_facts, cap_for
from pokerbots.bots.crisp.rules import CHECK_CALL, VALUE, Rule, fire
from pokerbots.core import ACTIONS, ALL_IN, CALL, CHECK, FOLD, RAISE_POT, Bot, Observation, RoundLog
from pokerbots.core.situation import analyse
from pokerbots.opponents import PRIOR, OpponentTracker

DELTA = 0.5  # bb: actions this close to the best EV count as a tie
TWO_PAIR_OR_BETTER = 3325  # phevaluator rank: lower is better, 3325 = worst two pair
SHOWN_WINDOW = 50          # shown shoves kept per player, like the tracker's round window


@dataclass(frozen=True)
class Decision:
    """Everything about the last decision, kept so explain() can print it."""

    action: str
    facts: Facts
    rule: Rule
    intent: str
    cap: float
    candidates: tuple[str, ...]
    survivors: tuple[str, ...]


def pick(candidates: dict[str, float], roll: float) -> tuple[str, tuple[str, ...]]:
    """Pick an action among the ones within DELTA of the best EV, using `roll` in [0, 1)."""
    best = max(candidates.values())
    survivors = []
    for action in ACTIONS:
        if action not in candidates:
            continue
        if candidates[action] < best - DELTA:
            continue
        # Fold is exactly 0 EV, so rolling it against a +EV action only gives chips away.
        if action == FOLD and best > 0:
            continue
        survivors.append(action)
    index = min(int(roll * len(survivors)), len(survivors) - 1)
    return survivors[index], tuple(survivors)


def to_phevaluator(card: str) -> str:
    """Convert our card format ("SA") to phevaluator's format ("As")."""
    return card[1] + card[0].lower()


def new_shown_history() -> deque[bool]:
    return deque(maxlen=SHOWN_WINDOW)


class CrispBot(Bot):
    name = "CrispBot"

    def __init__(self, use_opponent_model: bool = True) -> None:
        self.use_opponent_model = use_opponent_model
        self.tracker = OpponentTracker()
        # per player: was each turn/river shove they showed down two pair or better?
        self.shown: defaultdict[int, deque[bool]] = defaultdict(new_shown_history)
        self._last: Decision | None = None

    def new_game(self, game_id: int, player_id: int) -> None:
        self.tracker.reset()
        self.shown.clear()
        self._last = None

    def observe_result(self, log: RoundLog) -> None:
        self.tracker.update(log)
        if len(log.community_cards) < 5:
            return
        board = []
        for card in log.community_cards:
            board.append(to_phevaluator(card))

        shovers = set()
        for player, street, action, _amount in log.actions:
            if action == ALL_IN and street in ("turn", "river"):
                shovers.add(player)

        for player in shovers:
            if player not in log.showdown_cards:
                continue
            hole = []
            for card in log.showdown_cards[player]:
                hole.append(to_phevaluator(card))
            strong = evaluate_cards(*hole, *board) <= TWO_PAIR_OR_BETTER
            self.shown[player].append(strong)

    def _opponent_info(self, opponents) -> tuple[dict, dict]:
        """Tracker stats and shown-shove counts for each opponent still in the hand."""
        stats = {}
        shown = {}
        for player in opponents:
            if self.use_opponent_model:
                stats[player] = self.tracker.stats(player)
            else:
                stats[player] = PRIOR
            if self.use_opponent_model and player in self.shown:
                history = self.shown[player]
                shown[player] = (sum(history), len(history))
        return stats, shown

    def act(self, obs: Observation) -> str:
        sit = analyse(obs)
        legal = dict(obs.legal_actions)
        stats, shown = self._opponent_info(sit.opponents_in_hand)
        facts = build_facts(obs, sit, stats, shown)
        rule, intent = fire(facts)
        cap = cap_for(intent, sit, legal)

        excluded: set[str] = set()
        if facts.street == "preflop" and sit.raises_preflop == 0 and intent in (CHECK_CALL, VALUE):
            # Open-raise or fold, never limp: a hand worth playing is worth a raise, and limping
            # lets the field in cheaply. Thin hands may still fold or take the big blind's free
            # check and open at most pot-sized; value hands always raise (the multiway EV
            # estimate undervalues the open) at whatever size the EV layer prefers.
            if intent == CHECK_CALL:
                cap = legal.get(RAISE_POT, cap)
                excluded = {CALL}
            else:
                excluded = {CALL, CHECK, FOLD}

        allowed = {}
        for action, cost in legal.items():
            if action in excluded:
                continue
            if cost <= cap + 1e-9 or action == CHECK:
                allowed[action] = facts.n.ev[action]

        if not allowed:
            # e.g. a 0-chip player offered only fold / all-in for 0
            cheapest = None
            for action, cost in legal.items():
                if cheapest is None or cost < legal[cheapest]:
                    cheapest = action
            allowed = {cheapest: facts.n.ev[cheapest]}

        action, survivors = pick(allowed, facts.n.roll)
        self._last = Decision(action, facts, rule, intent, cap, tuple(allowed), survivors)
        return action

    def explain(self) -> str:
        if self._last is None:
            return "no decision yet"
        d = self._last
        f = d.facts
        n = f.n

        tier = f.hand_tier or "-"
        villain = f"#{f.villain}" if f.villain is not None else "-"
        initiative = "yes" if f.initiative else "no"

        facts = (f"facts: street={f.street} position={f.position} facing={f.facing} pot={f.pot_type} "
                 f"depth={f.depth} initiative={initiative} hand_tier={tier} "
                 f"villain={villain} {f.villain_type} range={f.villain_range:.0%} ")
        if f.villain_strength is not None:
            facts += f"strength=top {f.villain_strength:.0%} "
        facts += f"fold_equity={f.fold_equity} ({n.fold_all:.2f}) om={int(self.use_opponent_model)}"

        if f.street == "preflop" and f.facing in ("nothing", "bet"):
            edge = (f"edge={f.edge} (open range {n.open_range:.0%} - hand {n.percentile:.0%} "
                    f"= {f.edge_value:+.2f}, big > {f.edge_cut:.2f})")
        else:
            edge = (f"edge={f.edge} (eta {n.realization:.2f} x equity {n.equity:.2f} - price {n.price:.2f} "
                    f"= {f.edge_value:+.2f}, big > {f.edge_cut:.2f})")

        cap = "stack" if d.cap == float("inf") else f"{d.cap:.1f}bb"
        rule = f"{d.rule.name} {d.rule.condition} -> {d.intent}, cap {cap}"

        # Highest EV first; ties keep their original order.
        ordered = sorted(d.candidates, key=n.ev.get, reverse=True)
        ev_parts = []
        for action in ordered:
            ev_parts.append(f"{action} {n.ev[action]:+.2f}")
        evs = " | ".join(ev_parts)

        if len(d.survivors) > 1:
            choice = f"within delta {', '.join(d.survivors)} -> roll {n.roll:.2f} -> {d.action}"
        else:
            choice = f"best EV -> {d.action}"
        return f"{d.action}; {facts}; {edge}; {rule}; EV: {evs}; {choice}"
