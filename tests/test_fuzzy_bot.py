from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from itertools import product

import pytest

from pokerbots.bots.fuzzy.bot import FuzzyBot, nearest_legal_action, score_to_action
from pokerbots.bots.fuzzy.features import draw_potential, postflop_position, raise_commitment, stack_call_price
from pokerbots.bots.fuzzy.inference import infer
from pokerbots.bots.fuzzy.membership import INPUT_SETS, UNIVERSE_BOUNDS, Triangular, fuzzify
from pokerbots.bots.fuzzy.rules import (
    ALL_RULES,
    OPENING_RULES,
    POSTFLOP_DEFENSE_RULES,
    POSTFLOP_INITIATIVE_RULES,
    RERAISE_RULES,
    STACK_CALL_RULES,
    Rule,
)
from pokerbots.bots.fuzzy.showdown import selective_showdown
from pokerbots.core import ACTIONS, ALL_IN, CALL, CHECK, FOLD, RAISE_HALF_POT, RAISE_POT, Observation, RoundLog
from pokerbots.core.situation import analyse


QUADS_BOARD = ("CA", "DA", "H2", "S5", "CK")


def _obs(hole, board=(), pot=1.5, legal=((CHECK, 0.0), (RAISE_HALF_POT, 0.75))):
    return Observation(hole, board, pot, 1, (1, 2), (99.5, 99.0), (), legal, 0, 0, 0)


def test_fuzzification_known_points():
    assert fuzzify("hand", 0.10)["thin"] == 1.0
    assert fuzzify("hand", 0.80)["value"] == 1.0
    assert fuzzify("hand", 0.92)["premium"] == 1.0
    assert fuzzify("equity", 1.0)["dominant"] == 1.0
    assert fuzzify("pot_odds", 0.0)["cheap"] == 1.0
    assert fuzzify("pot_odds", 0.80)["expensive"] == 1.0
    assert fuzzify("looseness", 0.35)["neutral"] == 1.0
    assert fuzzify("aggression", 1.5)["neutral"] == 1.0
    assert fuzzify("sample", 0.0)["large"] == 0.0
    assert fuzzify("sample", 10.0)["large"] == 0.5
    assert fuzzify("sample", 50.0)["large"] == 1.0


def test_mamdani_pipeline_uses_min_max_centroid():
    score, strengths = infer({"edge": -0.1}, STACK_CALL_RULES)
    assert score == pytest.approx(0.10)
    assert strengths["fold-to-unprofitable-stack-call"] == 1.0
    assert set(strengths) == {rule.name for rule in STACK_CALL_RULES}
    clipped = Rule("partly-fired", {"equity": "dominant", "sample": "large"}, "very-aggressive")
    fold = Rule("fold", {"edge": "poor"}, "very-passive")
    inputs = {"equity": 0.98, "sample": 10.0, "edge": -0.1}
    score, strengths = infer(inputs, (clipped,))
    assert score == pytest.approx(0.95)
    assert strengths["partly-fired"] == pytest.approx(0.5)
    assert infer(inputs, (clipped, fold))[0] == infer(inputs, (clipped, fold, replace(fold, name="duplicate")))[0]


def test_score_to_action_bands():
    assert score_to_action(0.10, 1.0) == FOLD
    assert score_to_action(0.30, 0.0) == CHECK
    assert score_to_action(0.30, 1.0) == CALL
    assert score_to_action(0.60, 0.0) == RAISE_HALF_POT
    assert score_to_action(0.80, 0.0) == RAISE_POT
    assert score_to_action(0.95, 0.0) == ALL_IN
    assert score_to_action(0.20, 0.0) == CHECK
    assert score_to_action(0.50, 0.0) == RAISE_HALF_POT
    assert score_to_action(0.75, 0.0) == RAISE_POT
    assert score_to_action(0.90, 0.0) == ALL_IN


def test_act_selects_all_in_and_explains_every_action():
    bot = FuzzyBot()
    bot.new_game(0, 1)
    legal = ((CHECK, 0.0), (RAISE_HALF_POT, 1.0), (ALL_IN, 1.5))
    obs = replace(_obs(("SA", "HA"), QUADS_BOARD, pot=2.0, legal=legal), stacks=(1.5, 2.0))
    assert bot.act(obs) == ALL_IN
    text = bot.explain()
    assert "score=0.950" in text
    assert "top rules: dominant-hand-at-short-stack=1.00" in text
    assert "action support:" in text
    assert bot.action_support() == {action: float(action == ALL_IN) for action in ACTIONS}
    assert all(f"{action}=" in text for action in ACTIONS)


def test_fallback_uses_nearest_legal_band_and_explains_change():
    assert nearest_legal_action(RAISE_HALF_POT, {FOLD: 0.0, CALL: 2.0, ALL_IN: 7.0}) == CALL
    assert nearest_legal_action(CALL, {FOLD: 0.0, ALL_IN: 2.0}) == ALL_IN
    assert nearest_legal_action(RAISE_POT, {CHECK: 0.0, RAISE_HALF_POT: 1.0, ALL_IN: 7.0}) == RAISE_HALF_POT

    bot = FuzzyBot()
    assert bot.act(_obs(("SA", "HA"), QUADS_BOARD)) == RAISE_HALF_POT
    assert "nearest legal fallback from raise_pot" in bot.explain()
    assert bot.action_support()[RAISE_POT] == 1.0


def test_preflop_equity_includes_the_limped_field():
    players = tuple(range(1, 11))
    history = tuple((pid, CALL, 1.0) for pid in players[2:]) + ((1, CALL, 0.5),)
    obs = Observation(("SA", "HA"), (), 10.0, 2, players, (99.0,) * 10, history,
                      ((CHECK, 0.0), (RAISE_HALF_POT, 5.0), (RAISE_POT, 10.0), (ALL_IN, 99.0)), 1, 0, 0)
    bot = FuzzyBot()
    bot.act(obs)
    assert "equity=0.313" in bot.explain()


def test_act_folds_weak_facing_bet():
    bot = FuzzyBot()
    bot.new_game(0, 1)
    legal = ((FOLD, 0.0), (CALL, 2.0), (RAISE_HALF_POT, 2.0), (ALL_IN, 99.0))
    obs = Observation(("S2", "H7"), ("C3", "D8", "HK"), 2.0, 1, (1, 2),
                      (99.5, 99.0), ((2, CALL, 1.0),), legal, 0, 0, 0)
    assert bot.act(obs) == FOLD


def test_stack_call_uses_contestable_pot_and_bust_cost():
    legal = ((FOLD, 0.0), (ALL_IN, 39.5))
    obs = Observation(("SK", "HQ"), (), 100.5, 1, (1, 2), (39.5, 0.0),
                      ((2, ALL_IN, 99.0),), legal, 0, 0, 0)
    # Opponent bet 100, but the caller can win only 40 of it. A loss also
    # incurs the tournament's 40 bb bust penalty.
    assert stack_call_price(obs, analyse(obs), loss_probability=0.25) == pytest.approx(49.5 / 80.0)
    bot = FuzzyBot()
    assert bot.act(obs) == FOLD
    assert bot.act(replace(obs, hole_cards=("SA", "HA"))) == ALL_IN
    assert "take-profitable-stack-call" in bot.explain()


def test_guaranteed_chop_does_not_incur_bust_cost():
    board = ("ST", "SJ", "SQ", "SK", "SA")
    legal = ((FOLD, 0.0), (ALL_IN, 39.5))
    obs = Observation(("H4", "D5"), board, 100.5, 1, (1, 2), (39.5, 0.0),
                      ((2, ALL_IN, 99.0),), legal, 0, 0, 0)
    result = selective_showdown(obs.hole_cards, board, (0.18,))
    assert result.share == pytest.approx(0.5)
    assert result.loss_probability == 0.0
    assert FuzzyBot().act(obs) == ALL_IN


def test_selective_equity_conditions_on_bets_without_changing_public_cards():
    hole = ("S9", "H9")
    board = ("C2", "D7", "D8", "CK", "SJ")
    wide = selective_showdown(hole, board, (1.0, 1.0), sims=1500)
    narrow = selective_showdown(hole, board, (0.19, 1.0), sims=1500)
    assert narrow.share < wide.share - 0.15
    assert narrow == selective_showdown(hole[::-1], board, (1.0, 0.19), sims=1500)


def test_opponent_model_flag_and_sample_default():
    on, off = FuzzyBot(use_opponent_model=True), FuzzyBot(use_opponent_model=False)
    on.new_game(0, 1)
    off.new_game(0, 1)
    legal = ((FOLD, 0.0), (CALL, 3.5), (RAISE_POT, 5.5), (ALL_IN, 99.0))
    obs = replace(_obs(("SQ", "HJ"), pot=5.5, legal=legal),
                  action_history=((1, CALL, 0.5), (2, RAISE_POT, 3.5)))
    assert on.act(obs) == off.act(obs)
    for i in range(20):
        log = RoundLog(0, i, 0, i, (1, 2), (100.0, 100.0), ((2, "preflop", RAISE_POT, 2.0),), (), {}, {})
        on.observe_result(log)
        off.observe_result(log)
    on.act(obs)
    off.act(obs)
    assert "om=0" in off.explain() and "sample=0" in off.explain()
    assert "om=1" in on.explain() and "sample=20" in on.explain()
    assert on._last.crisp["equity"] > off._last.crisp["equity"]
    on.new_game(1, 1)
    assert on.explain() == "no decision yet"
    assert on.act(obs) == off.act(obs)


def test_act_fast_and_always_legal():
    bot = FuzzyBot()
    bot.new_game(0, 1)
    cases = [
        _obs(("SA", "HA")),
        _obs(("S2", "H7"), legal=((FOLD, 0.0), (CALL, 1.0), (ALL_IN, 99.0))),
        _obs(("SK", "HQ"), ("C3", "D8", "HK"), pot=4.0,
             legal=((FOLD, 0.0), (CALL, 2.0), (RAISE_POT, 4.0), (ALL_IN, 99.0))),
    ]
    for obs in cases:
        start = time.perf_counter()
        action = bot.act(obs)
        assert time.perf_counter() - start < 0.2
        assert action in {a for a, _ in obs.legal_actions}


RULE_GROUPS: tuple[tuple[str, tuple[Rule, ...], bool], ...] = (
    ("stack_call", STACK_CALL_RULES, True),
    ("opening", OPENING_RULES, True),
    ("reraise", RERAISE_RULES, True),
    ("postflop_initiative", POSTFLOP_INITIATIVE_RULES, False),
    ("postflop_defense", POSTFLOP_DEFENSE_RULES, False),
)


def _dense_1d_points(var: str) -> list[float]:
    lo, hi = UNIVERSE_BOUNDS[var]
    knots = {lo, hi}
    for mf in INPUT_SETS[var].values():
        knots.update((mf.a, mf.c, mf.b) if isinstance(mf, Triangular) else (mf.a, mf.b, mf.c, mf.d))
    ordered = sorted(knots)
    mids = [(a + b) / 2 for a, b in zip(ordered[:-1], ordered[1:], strict=True)]
    return sorted(set(ordered) | set(mids))


def _region_reps(var: str) -> list[float]:
    seen: dict[frozenset[str], float] = {}
    for x in _dense_1d_points(var):
        active = set()
        for term, deg in fuzzify(var, x).items():
            if deg > 0.0:
                active.add(term)
        seen.setdefault(frozenset(active), x)
    return list(seen.values())


def _peak(mf) -> float:
    """Middle of a membership function's top."""
    if isinstance(mf, Triangular):
        return mf.c
    return (mf.b + mf.c) / 2


def _no_term_covers(var: str, x: float) -> bool:
    return max(fuzzify(var, x).values()) == 0.0


def _term_reps(var: str) -> list[float]:
    reps = [_peak(mf) for mf in INPUT_SETS[var].values()]
    low, high = UNIVERSE_BOUNDS[var]
    if _no_term_covers(var, low) or _no_term_covers(var, high):
        reps.append(low)
    return reps


def _vars_used(rules: tuple[Rule, ...]) -> list[str]:
    names = set()
    for rule in rules:
        names.update(rule.antecedent)
    return sorted(names)


def _assert_infer_covers(point: dict[str, float], rules: tuple[Rule, ...]) -> dict[str, float]:
    score, strengths = infer(point, rules)
    assert 0.0 <= score <= 1.0
    assert max(strengths.values()) > 0.0
    return strengths


def _feed_rounds(
    bot: FuzzyBot,
    rounds: int,
    make_round: Callable[[int], tuple[tuple[int, ...], tuple[tuple[int, str, str, float], ...]]],
) -> None:
    for i in range(rounds):
        positions, actions = make_round(i)
        bot.observe_result(RoundLog(0, i, 0, i, positions, (100.0,) * len(positions), actions, (), {}, {}))


def test_all_rule_bases_have_complete_grid_coverage():
    total_rules = 0
    for _name, rules, _use_regions in RULE_GROUPS:
        total_rules += len(rules)
    assert total_rules == len(ALL_RULES)
    for var in INPUT_SETS:
        for x in _dense_1d_points(var):
            degs = fuzzify(var, x)
            if var != "sample":
                assert max(degs.values()) > 0.0

    for _name, rules, use_regions in RULE_GROUPS:
        vars_used = _vars_used(rules)
        rep_fn = _region_reps if use_regions else _term_reps
        axes = [rep_fn(var) for var in vars_used]
        for combo in product(*axes):
            _assert_infer_covers(dict(zip(vars_used, combo, strict=True)), rules)
        if not use_regions:
            base = {var: _term_reps(var)[0] for var in vars_used}
            for var in vars_used:
                for x in _dense_1d_points(var):
                    for s_val in (0.0, 50.0):
                        _assert_infer_covers({**base, "sample": s_val, var: x}, rules)


def test_no_unused_membership_terms_or_dead_rules():
    all_terms = set()
    term_peak: dict[str, dict[str, float]] = {}
    for var, terms in INPUT_SETS.items():
        term_peak[var] = {}
        for term, mf in terms.items():
            all_terms.add((var, term))
            term_peak[var][term] = _peak(mf)
    used_terms = set()
    for rule in ALL_RULES:
        for var, term in rule.antecedent.items():
            used_terms.add((var, term))
    assert used_terms == all_terms
    assert len(ALL_RULES) == len({rule.name for rule in ALL_RULES})

    axis_reps = {var: _term_reps(var) for var in INPUT_SETS}

    for _name, rules, _ in RULE_GROUPS:
        vars_used = _vars_used(rules)
        for rule in rules:
            point = {}
            for var in vars_used:
                if var in rule.antecedent:
                    point[var] = term_peak[var][rule.antecedent[var]]
                else:
                    point[var] = axis_reps[var][0]
            for var, val in point.items():
                assert val in axis_reps[var]
            strengths = _assert_infer_covers(point, rules)
            assert strengths[rule.name] > 0.0


def test_infer_raises_when_no_rule_fires():
    with pytest.raises(ValueError, match="No fuzzy rule fired"):
        infer({}, ())
    with pytest.raises(ValueError, match="No fuzzy rule fired"):
        infer({"sample": 0.0}, (Rule("needs-large-sample", {"sample": "large"}, "aggressive"),))
    with pytest.raises(ValueError, match="No fuzzy rule fired"):
        infer({"edge": -0.5}, (Rule("only-sound", {"edge": "sound"}, "passive"),))
    with pytest.raises(ValueError, match="No fuzzy rule fired"):
        infer({"opening": 1.05}, (OPENING_RULES[0],))


def test_draw_potential_and_postflop_position_and_commitment():
    assert draw_potential(("SA", "SK"), ()) == 0.0
    assert draw_potential(("SA", "S9"), ("S2", "S5", "DK", "H8", "CT")) == 0.0
    assert draw_potential(("H2", "D7"), ("S9", "SK", "S4", "SJ")) == 0.0
    assert draw_potential(("S7", "S2"), ("S9", "SK", "D4")) == pytest.approx(9 / 12)
    assert draw_potential(("S8", "H9"), ("C6", "D7", "DK")) == pytest.approx(8 / 12)
    assert draw_potential(("S8", "H9"), ("C5", "D7", "DK")) == pytest.approx(4 / 12)
    assert draw_potential(("SA", "HK"), ("C2", "D7", "H9")) == pytest.approx(3 / 12)
    assert draw_potential(("SA", "HK"), ("C2", "D7", "H9", "CT")) == 0.0
    assert draw_potential(("S8", "S9"), ("S6", "S7", "DK")) == 1.0
    assert draw_potential(("S6", "H7"), ("C5", "D8", "H9")) == 0.0
    assert draw_potential(("S8", "H9"), ("C5", "D6", "H7", "C2")) == 0.0
    assert draw_potential(("SA", "H2"), ("C3", "D4", "H5")) == 0.0

    flop_ip = Observation(("SA", "HK"), ("C2", "D7", "H9"), 2.0, 2, (1, 2), (99.0, 99.0),
                          ((1, CALL, 0.5), (2, CHECK, 0.0), (1, CHECK, 0.0)),
                          ((CHECK, 0.0), (RAISE_HALF_POT, 1.0)), 0, 0, 0)
    flop_oop = Observation(("SA", "HK"), ("C2", "D7", "H9"), 2.0, 1, (1, 2), (99.0, 99.0),
                           ((1, CALL, 0.5), (2, CHECK, 0.0)),
                           ((CHECK, 0.0), (RAISE_HALF_POT, 1.0)), 0, 0, 0)
    flop_mid = Observation(("SA", "HK"), ("C2", "D7", "H9"), 3.0, 2, (1, 2, 3), (99.0, 99.0, 99.0),
                           ((3, CALL, 1.0), (1, CALL, 0.5), (2, CHECK, 0.0), (1, CHECK, 0.0)),
                           ((CHECK, 0.0), (RAISE_HALF_POT, 1.5)), 0, 0, 0)
    assert postflop_position(analyse(flop_ip)) == 1.0
    assert postflop_position(analyse(flop_oop)) < 1.0
    assert postflop_position(analyse(flop_mid)) == pytest.approx(0.5)

    deep_sit = analyse(Observation(("SA", "HK"), ("C2", "D7", "H9"), 4.0, 2, (1, 2), (100.0, 100.0),
                                   ((1, CALL, 0.5), (2, CHECK, 0.0), (1, CHECK, 0.0)),
                                   ((CHECK, 0.0), (RAISE_HALF_POT, 2.0), (ALL_IN, 100.0)), 0, 0, 0))
    assert raise_commitment({CHECK: 0.0, RAISE_HALF_POT: 2.0, ALL_IN: 100.0}, deep_sit) == pytest.approx(0.02)
    short_opp_sit = analyse(Observation(("SA", "HK"), ("C2", "D7", "H9"), 4.0, 2, (1, 2), (40.0, 200.0),
                                        ((1, CALL, 0.5), (2, CHECK, 0.0), (1, CHECK, 0.0)),
                                        ((CHECK, 0.0), (RAISE_HALF_POT, 10.0), (ALL_IN, 200.0)), 0, 0, 0))
    assert raise_commitment({CHECK: 0.0, RAISE_HALF_POT: 10.0, ALL_IN: 200.0}, short_opp_sit) == pytest.approx(0.25)
    high_commit_sit = analyse(Observation(("SA", "HK"), ("C2", "D7", "H9"), 20.0, 2, (1, 2), (35.0, 45.0),
                                          ((1, RAISE_HALF_POT, 4.5), (2, CALL, 4.0), (1, RAISE_POT, 10.0)),
                                          ((FOLD, 0.0), (CALL, 10.0), (RAISE_HALF_POT, 25.0), (ALL_IN, 45.0)), 0, 0, 0))
    assert raise_commitment({FOLD: 0.0, CALL: 10.0, RAISE_HALF_POT: 25.0, ALL_IN: 45.0}, high_commit_sit) == pytest.approx(25.0 / 45.0)
    assert raise_commitment({FOLD: 0.0, ALL_IN: 10.0}, high_commit_sit) == 1.0


def test_tight_bettor_folds_marginal_thin_expensive_while_loose_calls():
    legal = ((FOLD, 0.0), (CALL, 3.0), (RAISE_HALF_POT, 7.0), (RAISE_POT, 11.0), (ALL_IN, 199.0))
    obs = Observation(("S6", "H7"), ("C2", "D7", "HK"), 5.0, 1, (2, 1), (196.0, 199.0),
                      ((2, CALL, 0.5), (1, CHECK, 0.0), (2, RAISE_POT, 3.0)), legal, 0, 0, 0)

    tight = FuzzyBot()
    loose = FuzzyBot()
    neutral = FuzzyBot(use_opponent_model=False)
    for bot in (tight, loose, neutral):
        bot.new_game(0, 1)

    def tight_round(i):
        # raises one round in seven, otherwise folds
        if i % 7 == 0:
            return (2, 1), ((2, "preflop", RAISE_HALF_POT, 2.0), (1, "preflop", FOLD, 0.0))
        return (2, 1), ((2, "preflop", FOLD, 0.0),)

    def loose_round(_i):
        return (2, 1), ((2, "preflop", CALL, 0.5), (1, "preflop", CHECK, 0.0),
                        (2, "flop", CHECK, 0.0), (1, "flop", CHECK, 0.0))

    _feed_rounds(tight, 25, tight_round)
    _feed_rounds(loose, 25, loose_round)

    assert tight.act(obs) == FOLD
    assert tight._last.strengths["fold-thin-tight-expensive"] > 0.8
    assert tight._last.crisp["edge"] > 0.025
    assert loose.act(obs) == CALL
    assert loose._last.strengths["fold-thin-tight-expensive"] == 0.0
    assert neutral.act(obs) == CALL


def test_aggressive_bettor_triggers_value_bluff_catch():
    players = tuple(range(1, 11))
    bettor, hero = players[0], players[1]
    pre = tuple((pid, CALL, 1.0) for pid in players[2:]) + ((bettor, CALL, 0.5), (hero, CHECK, 0.0))
    bet = 3.2
    my_stack = bet * 1.8
    stacks = tuple(my_stack if pid == hero else 100.0 for pid in players)
    legal = ((FOLD, 0.0), (CALL, bet), (ALL_IN, my_stack))
    obs = Observation(("SA", "HK"), ("C2", "D7", "HA"), 10.0 + bet, hero, players, stacks,
                      pre + ((bettor, RAISE_HALF_POT, bet),), legal, 0, 0, 0)

    aggr = FuzzyBot()
    passive = FuzzyBot()
    default = FuzzyBot(use_opponent_model=False)
    for bot in (aggr, passive, default):
        bot.new_game(0, hero)

    def aggressive_round(i):
        if i < 9:
            return players, ((bettor, "preflop", RAISE_HALF_POT, 2.0), (hero, "preflop", CALL, 1.5),
                             (bettor, "flop", RAISE_POT, 4.0), (hero, "flop", FOLD, 0.0))
        return players, ((bettor, "preflop", FOLD, 0.0),)

    def passive_round(i):
        if i < 9:
            return players, ((bettor, "preflop", CALL, 0.5), (hero, "preflop", CHECK, 0.0),
                             (bettor, "flop", CALL, 0.0), (hero, "flop", CHECK, 0.0))
        return players, ((bettor, "preflop", FOLD, 0.0),)

    _feed_rounds(aggr, 25, aggressive_round)
    _feed_rounds(passive, 25, passive_round)

    assert aggr.act(obs) == CALL
    assert aggr._last.crisp["sample"] >= 20
    assert aggr._last.crisp["aggression"] > 2.5
    assert aggr._last.crisp["edge"] < 0.0
    assert aggr._last.strengths["bluff-catch-value-vs-aggressive"] > 0.0
    assert passive.act(obs) == FOLD
    assert passive._last.strengths["bluff-catch-value-vs-aggressive"] == 0.0
    assert default.act(obs) == FOLD


def test_loose_passive_table_widens_preflop_defend_open():
    players = (1, 2, 3, 4, 5, 6)
    hero = 6
    legal = ((FOLD, 0.0), (CALL, 1.0), (RAISE_HALF_POT, 2.25), (RAISE_POT, 3.5), (ALL_IN, 100.0))
    history = ((3, FOLD, 0.0), (4, FOLD, 0.0), (5, FOLD, 0.0))
    obs_borderline = Observation(("SJ", "S8"), (), 1.5, hero, players, (99.5, 99.0, 100.0, 100.0, 100.0, 100.0),
                                 history, legal, 0, 0, 0)
    obs_defend = replace(obs_borderline, hole_cards=("SQ", "H9"))

    loose = FuzzyBot()
    tight = FuzzyBot()
    default = FuzzyBot(use_opponent_model=False)
    for bot in (loose, tight, default):
        bot.new_game(0, hero)

    def loose_round(i: int) -> tuple[tuple[int, ...], tuple[tuple[int, str, str, float], ...]]:
        rot = players[i % 6:] + players[:i % 6]
        return rot, tuple((pid, "preflop", CALL, 1.0) for pid in rot)

    def tight_round(i: int) -> tuple[tuple[int, ...], tuple[tuple[int, str, str, float], ...]]:
        rot = players[i % 6:] + players[:i % 6]
        return rot, tuple((pid, "preflop", FOLD, 0.0) for pid in rot if pid != rot[1])

    _feed_rounds(loose, 25, loose_round)
    _feed_rounds(tight, 25, tight_round)

    assert loose.act(obs_borderline) in (RAISE_HALF_POT, RAISE_POT)
    assert loose._last.strengths["widen-open-vs-loose-table"] > 0.5
    assert default.act(obs_borderline) == CALL
    assert tight.act(obs_borderline) == CALL

    assert loose.act(obs_defend) == CALL
    assert loose._last.strengths["widen-open-vs-loose-table"] == 1.0
    assert default.act(obs_defend) == FOLD
    assert tight.act(obs_defend) == FOLD


def test_semibluff_and_position_drive_postflop_initiative():
    legal = ((CHECK, 0.0), (RAISE_HALF_POT, 1.0), (RAISE_POT, 2.0), (ALL_IN, 99.0))
    bot_oop = FuzzyBot()
    bot_oop.new_game(0, 1)
    def seat_one_bets_flop(_i):
        return (1, 2), ((1, "preflop", CALL, 0.5), (2, "preflop", CHECK, 0.0),
                        (1, "flop", RAISE_HALF_POT, 1.0), (2, "flop", FOLD, 0.0))

    _feed_rounds(bot_oop, 25, seat_one_bets_flop)

    obs_strong_draw = Observation(("S7", "S6"), ("SK", "SQ", "D2"), 2.0, 1, (1, 2), (99.0, 99.0),
                                  ((1, CALL, 0.5), (2, CHECK, 0.0)), legal, 0, 0, 0)
    obs_air_oop = Observation(("C7", "D6"), ("SK", "SQ", "H2"), 2.0, 1, (1, 2), (99.0, 99.0),
                              ((1, CALL, 0.5), (2, CHECK, 0.0)), legal, 0, 0, 0)
    assert bot_oop.act(obs_strong_draw) in (RAISE_HALF_POT, RAISE_POT)
    assert bot_oop._last.crisp["draw"] >= 0.5
    assert bot_oop._last.crisp["fold_equity"] > 0.64
    assert bot_oop.act(obs_air_oop) == CHECK
    assert bot_oop._last.crisp["position"] == 0.0

    bot_ip = FuzzyBot()
    bot_ip.new_game(0, 2)
    def seat_two_bets_flop(_i):
        return (1, 2), ((1, "preflop", CALL, 0.5), (2, "preflop", CHECK, 0.0),
                        (2, "flop", RAISE_HALF_POT, 1.0), (1, "flop", FOLD, 0.0))

    _feed_rounds(bot_ip, 25, seat_two_bets_flop)
    obs_thin_ip = Observation(("SA", "H2"), ("C2", "D7", "HK"), 2.0, 2, (1, 2), (99.0, 99.0),
                              ((1, CALL, 0.5), (2, CHECK, 0.0), (1, CHECK, 0.0)), legal, 0, 0, 0)
    obs_thin_oop = Observation(("SA", "H2"), ("C2", "D7", "HK"), 2.0, 1, (1, 2), (99.0, 99.0),
                               ((1, CALL, 0.5), (2, CHECK, 0.0)), legal, 0, 0, 0)
    assert bot_ip.act(obs_thin_ip) in (RAISE_HALF_POT, RAISE_POT)
    assert bot_ip._last.crisp["position"] == 1.0
    assert bot_oop.act(obs_thin_oop) == CHECK
    assert bot_oop._last.crisp["position"] == 0.0


def test_commitment_moderation_prevents_deep_overshove_pure_mamdani():
    assert not hasattr(FuzzyBot, "_apply_limits")
    bot = FuzzyBot()
    bot.new_game(0, 2)
    history = ((1, RAISE_HALF_POT, 4.5), (2, CALL, 4.0), (1, RAISE_POT, 10.0))

    obs_deep_high_commit = Observation(("SA", "HA"), ("C2", "D7", "HK"), 20.0, 2, (1, 2), (35.0, 45.0), history,
                                       ((FOLD, 0.0), (CALL, 10.0), (RAISE_HALF_POT, 25.0), (RAISE_POT, 40.0), (ALL_IN, 45.0)),
                                       0, 0, 0)
    obs_deep_low_commit = Observation(("SA", "HA"), ("C2", "D7", "HK"), 20.0, 2, (1, 2), (190.0, 200.0), history,
                                      ((FOLD, 0.0), (CALL, 10.0), (RAISE_HALF_POT, 25.0), (RAISE_POT, 40.0), (ALL_IN, 200.0)),
                                      0, 0, 0)
    obs_value_high_commit = replace(obs_deep_high_commit, hole_cards=("SK", "HQ"))
    obs_short_init = Observation(("SA", "HA"), ("C2", "D7", "HK"), 10.0, 2, (1, 2), (10.0, 10.0),
                                 ((1, RAISE_HALF_POT, 4.5), (2, CALL, 4.5), (1, CHECK, 0.0)),
                                 ((CHECK, 0.0), (ALL_IN, 10.0)), 0, 0, 0)

    assert bot.act(obs_deep_high_commit) == CALL
    assert bot._last.crisp["spr"] >= 1.85
    assert bot._last.crisp["commitment"] >= 0.5
    assert bot._last.strengths["call-premium-deep-high-commit"] > 0.5
    assert bot.act(obs_value_high_commit) == CALL
    assert bot.act(obs_deep_low_commit) == RAISE_HALF_POT
    assert bot.act(obs_short_init) == ALL_IN


def test_explain_includes_enriched_rule_group_and_feature_tokens():
    bot = FuzzyBot()
    bot.new_game(0, 2)
    cases = [
        ("opening", _obs(("SA", "HA"))),
        ("reraise", Observation(("SA", "HK"), (), 5.0, 2, (1, 2), (99.5, 96.5),
                                ((1, RAISE_POT, 3.0),),
                                ((FOLD, 0.0), (CALL, 2.5), (RAISE_POT, 10.0), (ALL_IN, 96.5)), 0, 0, 0)),
        ("postflop_initiative", Observation(("S7", "S6"), ("SK", "SQ", "D2"), 2.0, 2, (1, 2), (99.0, 99.0),
                                            ((1, CALL, 0.5), (2, CHECK, 0.0), (1, CHECK, 0.0)),
                                            ((CHECK, 0.0), (RAISE_HALF_POT, 1.0), (ALL_IN, 99.0)), 0, 0, 0)),
        ("postflop_defense", Observation(("SA", "HA"), ("C2", "D7", "HK"), 20.0, 2, (1, 2), (35.0, 45.0),
                                         ((1, RAISE_HALF_POT, 4.5), (2, CALL, 4.0), (1, RAISE_POT, 10.0)),
                                         ((FOLD, 0.0), (CALL, 10.0), (RAISE_HALF_POT, 25.0), (ALL_IN, 45.0)), 0, 0, 0)),
        ("stack_call", Observation(("SA", "HA"), (), 100.5, 1, (1, 2), (39.5, 0.0),
                                   ((2, ALL_IN, 99.0),), ((FOLD, 0.0), (ALL_IN, 39.5)), 0, 0, 0)),
    ]
    for group_name, obs in cases:
        bot.act(obs)
        text = bot.explain()
        for token in (f"rule_group={group_name}", "position=", "draw=", "commitment=", "score=", "top rules:", "action support:"):
            assert token in text
