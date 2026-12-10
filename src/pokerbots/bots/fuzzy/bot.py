from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from pokerbots.bots.fuzzy.features import (
    draw_potential,
    estimated_equity,
    fold_equity,
    is_stack_call,
    opening_ratio,
    postflop_position,
    raise_commitment,
    stack_call_price,
)
from pokerbots.bots.fuzzy.inference import infer
from pokerbots.bots.fuzzy.membership import OUTPUT_SETS, UNIVERSE_BOUNDS
from pokerbots.bots.fuzzy.rules import (
    ALL_RULES,
    OPENING_RULES,
    POSTFLOP_DEFENSE_RULES,
    POSTFLOP_INITIATIVE_RULES,
    RERAISE_RULES,
    STACK_CALL_RULES,
    Rule,
)
from pokerbots.core import (
    ACTIONS,
    ALL_IN,
    CALL,
    CHECK,
    FOLD,
    RAISE_HALF_POT,
    RAISE_POT,
    Bot,
    Observation,
    RoundLog,
)
from pokerbots.core.situation import Situation, analyse
from pokerbots.opponents import PRIOR, OpponentStats, OpponentTracker

# Score thresholds that map the fuzzy output to an action.
FOLD_BELOW = 0.2
PASSIVE_BELOW = 0.5
HALF_POT_BELOW = 0.75
POT_BELOW = 0.9

RULE_CONSEQUENT = {}
for _rule in ALL_RULES:
    RULE_CONSEQUENT[_rule.name] = _rule.consequent
del _rule
_ACTION_BANDS = {FOLD: 0, CHECK: 1, CALL: 1, RAISE_HALF_POT: 2, RAISE_POT: 3, ALL_IN: 4}


def score_to_action(score: float, to_call: float) -> str:
    """Map a fuzzy score in [0, 1] to the action for its band."""
    if score < FOLD_BELOW:
        return FOLD
    if score < PASSIVE_BELOW:
        return CHECK if to_call <= 0 else CALL
    if score < HALF_POT_BELOW:
        return RAISE_HALF_POT
    if score < POT_BELOW:
        return RAISE_POT
    return ALL_IN


def nearest_legal_action(action: str, legal: dict[str, float]) -> str:
    """Return action if legal, otherwise the legal action in the closest band."""
    if action in legal:
        return action
    bands = dict(_ACTION_BANDS)
    if is_stack_call(legal):
        # The simulator labels a stack-capped call ALL_IN.
        bands[ALL_IN] = bands[CALL]
    best = None
    best_gap = None
    for a in ACTIONS:
        if a not in legal:
            continue
        gap = abs(bands[a] - bands[action])
        if best_gap is None or gap < best_gap:
            best, best_gap = a, gap
    if best is None:
        raise ValueError("no legal actions")
    return best


def _strength(item: tuple[str, float]) -> float:
    return item[1]


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(max(x, lo), hi)


def _opponent_profile(sit: Situation, opponents: dict[int, OpponentStats]) -> tuple[float, float, float]:
    if sit.to_call > 0 and sit.last_aggressor in opponents:
        bettor = opponents[sit.last_aggressor]
        return bettor.vpip, bettor.aggression, float(bettor.rounds)
    field = tuple(opponents.values()) or (PRIOR,)
    vpips = []
    aggressions = []
    fewest_rounds = field[0].rounds
    for stats in field:
        vpips.append(stats.vpip)
        aggressions.append(stats.aggression)
        fewest_rounds = min(fewest_rounds, stats.rounds)
    return sum(vpips) / len(field), sum(aggressions) / len(field), float(fewest_rounds)


def _select_rules(sit: Situation, stack_call: bool) -> tuple[str, tuple[Rule, ...]]:
    if stack_call:
        return "stack_call", STACK_CALL_RULES
    if sit.street > 0:
        if sit.to_call > 0:
            return "postflop_defense", POSTFLOP_DEFENSE_RULES
        return "postflop_initiative", POSTFLOP_INITIATIVE_RULES
    if sit.raises_preflop > 0:
        return "reraise", RERAISE_RULES
    return "opening", OPENING_RULES


@dataclass(frozen=True)
class Decision:
    action: str
    desired: str
    rule_group: str
    score: float
    equity: float
    to_call: float
    crisp: dict[str, float]
    strengths: dict[str, float]


class FuzzyBot(Bot):
    """Bot B: Mamdani fuzzy controller over equity, pot odds and opponent stats."""

    name = "FuzzyBot"

    def __init__(self, use_opponent_model: bool = True) -> None:
        self.use_opponent_model = use_opponent_model
        self.tracker = OpponentTracker()
        self._last: Decision | None = None

    def new_game(self, game_id: int, player_id: int) -> None:
        _ = (game_id, player_id)
        self.tracker.reset()
        self._last = None

    def observe_result(self, log: RoundLog) -> None:
        self.tracker.update(log)

    def _inputs(self, obs: Observation, sit: Situation, opponents: dict[int, OpponentStats],
                stack_call: bool) -> tuple[dict[str, float], float]:
        legal = dict(obs.legal_actions)
        raw, estimate, n_active = estimated_equity(obs, sit, opponents, stack_call)
        weighted = estimate.share if estimate else raw
        adjusted = weighted * sqrt(max(n_active, 1))
        hand_val = adjusted / (adjusted + (1.0 - weighted))
        looseness, aggression, sample = _opponent_profile(sit, opponents)

        # Larger calls expose more of the stack to further pressure; multiway/OOP
        # calls on early streets also realize less than raw showdown equity.
        pos = postflop_position(sit)
        risk_fraction = sit.to_call / max(sit.my_stack, 0.01)
        if stack_call and estimate:
            price = stack_call_price(obs, sit, estimate.loss_probability)
            margin = 0.04 * estimate.loss_probability
        elif sit.to_call > 0:
            price = sit.pot_odds
            oop_tax = 0.03 * (1.0 - pos) if sit.street in (1, 2) else 0.0
            margin = 0.025 + 0.13 * min(1.0, 2 * risk_fraction) + oop_tax
        else:
            price = 1.0 / (len(opponents) + 1)
            margin = 0.025

        raw_crisp = {
            "hand": hand_val,
            "equity": weighted,
            "preflop_equity": hand_val,
            "pot_odds": sit.pot_odds,
            "looseness": looseness,
            "aggression": aggression,
            "sample": sample,
            "opening": opening_ratio(obs, sit) if sit.street == 0 else 0.0,
            "edge": weighted - price - margin,
            "spr": sit.spr,
            "fold_equity": fold_equity(sit, opponents) if not sit.to_call else 0.0,
            "position": pos,
            "draw": draw_potential(obs.hole_cards, obs.community_cards),
            "commitment": raise_commitment(legal, sit),
        }
        crisp = {}
        for var, val in raw_crisp.items():
            lo, hi = UNIVERSE_BOUNDS[var]
            crisp[var] = _clamp(val, lo, hi)
        return crisp, raw

    def act(self, obs: Observation) -> str:
        sit = analyse(obs)
        legal = dict(obs.legal_actions)
        stack_call = is_stack_call(legal)
        opponents = {}
        for pid in sit.opponents_in_hand:
            opponents[pid] = self.tracker.stats(pid) if self.use_opponent_model else PRIOR
        crisp, raw = self._inputs(obs, sit, opponents, stack_call)
        rule_group, rules = _select_rules(sit, stack_call)
        score, strengths = infer(crisp, rules)
        desired = score_to_action(score, sit.to_call)
        action = nearest_legal_action(desired, legal)
        self._last = Decision(action, desired, rule_group, score, raw, sit.to_call, crisp, strengths)
        return action

    def term_support(self) -> dict[str, float]:
        if self._last is None:
            return {}
        support: dict[str, float] = {}
        for name, level in self._last.strengths.items():
            term = RULE_CONSEQUENT[name]
            support[term] = max(support.get(term, 0.0), level)
        return support

    def action_support(self) -> dict[str, float]:
        if self._last is None:
            return {}
        support = dict.fromkeys(ACTIONS, 0.0)
        for term, level in self.term_support().items():
            action = score_to_action(OUTPUT_SETS[term].c, self._last.to_call)
            support[action] = max(support[action], level)
        return support

    def explain(self) -> str:
        if self._last is None:
            return "no decision yet"
        d = self._last
        fired = []
        for name, strength in d.strengths.items():
            if strength > 0:
                fired.append((name, strength))
        fired.sort(key=_strength, reverse=True)
        top_parts = []
        for name, strength in fired[:3]:
            top_parts.append(f"{name}={strength:.2f}")
        top = ", ".join(top_parts)
        support_parts = []
        for action, level in self.action_support().items():
            support_parts.append(f"{action}={level:.2f}")
        support = ", ".join(support_parts)
        fallback = "" if d.action == d.desired else f", nearest legal fallback from {d.desired}"
        crisp = (f"equity={d.equity:.3f} range_equity={d.crisp['equity']:.3f} hand={d.crisp['hand']:.3f} "
                 f"pot_odds={d.crisp['pot_odds']:.3f} call_edge={d.crisp['edge']:+.3f} "
                 f"position={d.crisp['position']:.2f} draw={d.crisp['draw']:.2f} "
                 f"commitment={d.crisp['commitment']:.2f} loose={d.crisp['looseness']:.2f} "
                 f"aggr={d.crisp['aggression']:.2f} sample={d.crisp['sample']:.0f} "
                 f"om={int(self.use_opponent_model)}")
        return (f"{d.action} (score={d.score:.3f}, rule_group={d.rule_group}{fallback}); {crisp}; "
                f"top rules: {top or 'none'}; action support: {support}")
