"""Experiment 2 (proposal): how fast each main bot adapts to the Switcher.

Heads-up, one main bot against one SwitcherBot. A rotation is two rounds on the
same seed with the seats swapped, and both players start every round at 100 bb,
so nobody busts and only the strategies matter. The Switcher changes style
every `period` rotations. Each run is done with the opponent model on and off.

    python -m pokerbots.analysis.adaptation --seeds 8 --rotations 300 --workers 8 --out adaptation.json
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pokerbots.bots.crisp import CrispBot
from pokerbots.bots.fuzzy import FuzzyBot
from pokerbots.bots.ml.bot_c import MLBot
from pokerbots.bots.simple.scripted import SwitcherBot
from pokerbots.sim import Simulator

MAIN = {"CrispBot": CrispBot, "FuzzyBot": FuzzyBot, "MLBot": MLBot}
ME, SW = 1111, 2222
STACK = 100.0


def run(bot_name: str, om: bool, seed: int, rotations: int, period: int) -> dict:
    """Play one run; return the main bot's chip change per rotation and the switch points."""
    me = MAIN[bot_name](use_opponent_model=om)
    sw = SwitcherBot(period=period)
    bots = {ME: me, SW: sw}
    game_id = seed + 1
    me.new_game(game_id, ME)
    sw.new_game(game_id, SW)
    rng = random.Random(seed)
    deltas = []
    for rot in range(rotations):
        card_seed = rng.randrange(2**31)
        total = 0.0
        for round_id, positions in enumerate(([ME, SW], [SW, ME])):
            log = Simulator(bots, positions, [STACK, STACK], card_seed, game_id, rot, round_id).play()
            for bot in bots.values():
                bot.observe_result(log)
            total += log.chip_deltas[ME]
        deltas.append(total)
    return {"bot": bot_name, "om": om, "seed": seed, "deltas": deltas, "switches": sw.switches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--rotations", type=int, default=300)
    parser.add_argument("--period", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    jobs = [(b, om, s, args.rotations, args.period) for b in MAIN for om in (True, False) for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, *zip(*jobs)))
    args.out.write_text(json.dumps(results))
    print(f"{len(results)} runs written to {args.out}")


if __name__ == "__main__":
    main()
