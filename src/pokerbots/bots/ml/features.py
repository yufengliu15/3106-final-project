from __future__ import annotations

from collections import Counter

from treys import Evaluator

from pokerbots.core import ACTIONS, Observation
from pokerbots.core.cards import hand_class, rank_of, suit_of, to_treys
from pokerbots.core.equity import equity, hand_percentile
from pokerbots.core.situation import analyse
from pokerbots.opponents import PRIOR, OpponentStats, OpponentTracker

_EVAL = Evaluator()

STAT_FIELDS = ("vpip", "pfr", "aggression", "fold_to_raise", "allin_rate", "showdown_rate")


def _stat_vec(s: OpponentStats) -> list[float]:
    return [s.vpip, s.pfr, min(s.aggression, 10.0), s.fold_to_raise, s.allin_rate, s.showdown_rate]


def _most_in_window(ranks, lowest_starts: range) -> int:
    """Largest number of the given ranks that fit in one 5-rank window."""
    best = 0
    for lo in lowest_starts:
        count = 0
        for r in ranks:
            if lo <= r < lo + 5:
                count += 1
        best = max(best, count)
    return best


def _suit_counts(cards) -> Counter:
    counts = Counter()
    for card in cards:
        counts[suit_of(card)] += 1
    return counts


def _board_texture(board: tuple[str, ...]) -> dict[str, float]:
    if not board:
        return dict(board_paired=0, board_flush=0, board_conn=0, board_high=0)
    rank_set = set()
    for card in board:
        rank_set.add(rank_of(card))
    ranks = sorted(rank_set)
    suits = _suit_counts(board)
    conn = _most_in_window(ranks, range(-1, 10))
    return dict(
        board_paired=float(len(ranks) < len(board)),
        board_flush=float(max(suits.values())),         # cards of the most common suit
        board_conn=float(conn),                          # most board ranks in a 5-rank window
        board_high=float(max(ranks)) / 12,
    )


def _hand_features(hole, board) -> dict[str, float]:
    r1, r2 = sorted([rank_of(hole[0]), rank_of(hole[1])], reverse=True)
    out = dict(pair=float(r1 == r2), suited=float(hole[0][0] == hole[1][0]),
               high=r1 / 12, low=r2 / 12, gap=float(r1 - r2),
               pct=hand_percentile(hand_class(hole)))
    if board:
        hole_treys = [to_treys(c) for c in hole]
        board_treys = [to_treys(c) for c in board]
        cls = _EVAL.get_rank_class(_EVAL.evaluate(hole_treys, board_treys))
        out["made_class"] = float(cls)          # 1 straight flush .. 9 high card
        cards = hole + board
        suits = _suit_counts(cards)
        out["flush_draw"] = float(max(suits.values()) == 4 and len(board) < 5)
        ranks = set()
        for card in cards:
            ranks.add(rank_of(card))
        if 12 in ranks:
            ranks.add(-1)  # the ace also plays low
        out["straight_draw"] = float(len(board) < 5 and _most_in_window(ranks, range(-1, 9)) == 4)
        top_board = max(ranks_of(board))
        pairs_top = max(rank_of(hole[0]), rank_of(hole[1])) >= top_board
        out["top_pair_plus"] = float(cls <= 8 and (cls < 8 or pairs_top))
    else:
        out.update(made_class=10.0, flush_draw=0.0, straight_draw=0.0, top_pair_plus=0.0)
    return out


def ranks_of(cards) -> list[int]:
    ranks = []
    for card in cards:
        ranks.append(rank_of(card))
    return ranks


def _mix(value: float, prior: float, w: float) -> float:
    return w * value + (1 - w) * prior


def _shrunk(s: OpponentStats, k: float) -> OpponentStats:
    """Pull an opponent's stats toward PRIOR; k is how many rounds the prior is worth."""
    if k <= 0 or s.rounds == 0:
        return s
    w = s.rounds / (s.rounds + k)
    return OpponentStats(_mix(s.vpip, PRIOR.vpip, w), _mix(s.pfr, PRIOR.pfr, w),
                         _mix(min(s.aggression, 10.0), PRIOR.aggression, w),
                         _mix(s.fold_to_raise, PRIOR.fold_to_raise, w),
                         _mix(s.allin_rate, PRIOR.allin_rate, w),
                         _mix(s.showdown_rate, PRIOR.showdown_rate, w), s.rounds)


# Columns that change when the opponent model is switched off (stored twice by the
# labeller so training can apply opponent-model dropout).
def opponent_columns(cols) -> list[str]:
    result = []
    for c in cols:
        if c.startswith(("agg_", "field_")) or c in ("assumed_range", "eq_range", "edge", "om"):
            result.append(c)
    return result


def features(obs: Observation, tracker: OpponentTracker, use_opponent_model: bool = True,
             shrink: float = 0.0) -> dict[str, float]:
    """Feature vector (as a dict of named columns) for the MLBot model."""
    sit = analyse(obs)
    me = obs.player_id

    def stats(pid) -> OpponentStats:
        return _shrunk(tracker.stats(pid), shrink) if use_opponent_model else PRIOR

    n_in = max(len(sit.opponents_in_hand), 1)
    n_eq = n_in if sit.street > 0 else max(1, min(n_in, sit.raises_preflop + 1))
    agg = sit.last_aggressor if sit.last_aggressor not in (None, me) else None
    agg_stats = stats(agg) if agg is not None else PRIOR
    field = [stats(p) for p in sit.opponents_in_hand] or [PRIOR]
    # assumed opponent range: the bettor's raising range, else the field's VPIP
    loosest_vpip = field[0].vpip
    for s in field:
        loosest_vpip = max(loosest_vpip, s.vpip)
    rng = max(agg_stats.pfr, 0.05) if agg is not None else max(loosest_vpip, 0.05)
    eq_rand = equity(obs.hole_cards, obs.community_cards, n_eq)
    eq_range = equity(obs.hole_cards, obs.community_cards, n_eq, range_pct=rng if rng < 0.99 else None)

    legal = dict(obs.legal_actions)
    pot = max(obs.pot, 1e-9)
    f: dict[str, float] = dict(
        street=float(sit.street),
        eq_rand=eq_rand,
        eq_range=eq_range,
        assumed_range=rng,
        pot=obs.pot,
        to_call=sit.to_call,
        pot_odds=sit.pot_odds,
        edge=eq_range - sit.pot_odds,
        my_stack=sit.my_stack,
        eff_stack=sit.effective_stack,
        spr=min(sit.spr, 50.0),
        invested_frac=sit.invested / pot,
        n_players=float(sit.n_players),
        opp_in_hand=float(len(sit.opponents_in_hand)),
        allin_opp=float(sit.allin_opponents),
        left_to_act=float(sit.left_to_act),
        seats_to_button=float(sit.seats_to_button),
        rel_position=1.0 - sit.seats_to_button / max(sit.n_players - 1, 1),
        raises_street=float(sit.raises_this_street),
        raises_preflop=float(sit.raises_preflop),
        was_aggressor=float(sit.i_was_aggressor),
        facing_allin=float(sit.facing_allin),
        stack_rank=float(sorted(obs.stacks, reverse=True).index(sit.my_stack)) / max(len(obs.stacks) - 1, 1),
        has_agg=float(agg is not None),
    )
    for a in ACTIONS:
        f[f"legal_{a}"] = float(a in legal)
        f[f"cost_{a}"] = legal.get(a, 0.0) / pot
    f.update(_hand_features(obs.hole_cards, obs.community_cards))
    f.update(_board_texture(obs.community_cards))
    for name, v in zip(STAT_FIELDS, _stat_vec(agg_stats)):
        f[f"agg_{name}"] = v
    f["agg_rounds"] = float(min(agg_stats.rounds, 50))
    for name, i in zip(STAT_FIELDS, range(6)):
        vals = [_stat_vec(s)[i] for s in field]
        f[f"field_mean_{name}"] = sum(vals) / len(vals)
        f[f"field_max_{name}"] = max(vals)
    fewest_rounds = field[0].rounds
    for s in field:
        fewest_rounds = min(fewest_rounds, s.rounds)
    f["field_min_rounds"] = float(min(fewest_rounds, 50))
    if shrink > 0:
        f["om"] = float(use_opponent_model)
    return f


def feature_names(shrink: float = 0.0) -> list[str]:
    from pokerbots.core import CALL, FOLD
    obs = Observation(("SA", "HK"), (), 1.5, 1, (1, 2), (99.5, 99.0), (),
                      ((FOLD, 0.0), (CALL, 0.5)), 0, 0, 0)
    return list(features(obs, OpponentTracker(), shrink=shrink).keys())
