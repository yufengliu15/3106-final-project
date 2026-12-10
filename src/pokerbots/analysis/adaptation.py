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
    parser = argparse.ArgumentParser(description="Run opponent adaptation experiment against SwitcherBot.")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--rotations", type=int, default=300)
    parser.add_argument("--period", type=int, default=50)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bots, oms, seeds = [], [], []
    for b in MAIN:
        for om in (True, False):
            for s in range(args.seeds):
                bots.append(b)
                oms.append(om)
                seeds.append(s)
    rotations = [args.rotations] * len(bots)
    periods = [args.period] * len(bots)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, bots, oms, seeds, rotations, periods))
    args.out.write_text(json.dumps(results))
    print(f"{len(results)} runs written to {args.out}")


if __name__ == "__main__":
    main()
