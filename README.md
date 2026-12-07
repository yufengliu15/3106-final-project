# Evaluation of 3 Poker Bot Strategies

## COMP3106 Final Project
Yufeng Liu 101258905, Thomas Nolasque 101266644, Teja Chilukuri 101261938

A comparison of three adaptive No-Limit Hold'em poker bots (crisp rules, fuzzy logic, and machine learning), evaluated at a 10-seat table.

## Setup

```bash
uv venv
uv pip install -r requirements.txt
```

Run the commands below from the project root. They use the Python executable inside `.venv`, so activating the environment is optional on macOS and Linux.

## Running the Project

### Tests

```sh
.venv/bin/python -m pytest
```

`pyproject.toml` adds `src/` to pytest's import path, so tests can `import pokerbots` without installing the package.

### Terminal Demo

```bash
PYTHONPATH=src .venv/bin/python -m pokerbots.sim.demo --vs-bots --seed 0
```

Play one seat against Bot B, Bot C, and Calling Machine, picking actions by number. After each hand, the demo prints the bots' last decisions. Omit `--vs-bots` to control all four seats.

### Tournament

```bash
PYTHONPATH=src .venv/bin/python -m pokerbots.tournament --games 1 --rotations 20 --no-logs
```

The default tournament seats Bot A, Bot B, and Bot C alongside seven scripted opponents, reporting final stacks in big blinds. Running without flags plays five full games and writes JSONL round logs to `roundlogs/`. Every finished run (via the tournament CLI or the live viewer) prepends its overall standings to [`LEADERBOARD.md`](LEADERBOARD.md).

### Live Viewer

1. Start the viewer server from the project root:
   ```bash
   PYTHONPATH=src .venv/bin/python -m pokerbots.web --games 1 --rotations 20
   ```
   This prints `Live viewer: http://localhost:8765/`.
2. Open `http://localhost:8765/` in a browser and choose a mode:
   - **Watch the simulation:** runs the bot tournament with match logs and a `LEADERBOARD.md` entry.
   - **Join as a player:** play against the bots in a sandbox (fresh cards each hand, no rotations, nothing logged). Any number of human players can join.
3. Press `Space` to play or pause, and `Ctrl+C` in the terminal to stop the server.
4. To report a bug at a specific step, click **Copy location** in the "You are here" panel to copy the game, rotation, round, and action IDs from `roundlogs/`.

Open the page through the server URL rather than opening `src/pokerbots/web/live.html` directly, since the page fetches its data from the server.

### Head-to-Head Comparison (Bot B vs Bot C)

```bash
OMP_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python -m pokerbots.bots.ml.eval2 \
  --models models/bot_c --vs pokerbots.bots.fuzzy:FuzzyBot \
  --om both --seeds 12 --rotations 50 --workers 4
```

Positive results indicate Bot C's average final-stack lead; negative results indicate Bot B's lead. The `--om` flag applies the opponent-model setting to both bots.

## The Three Bots

- **Bot A (Crisp Rules):** A four-layer forward-chaining expert system. Layer 0 computes equity against each opponent's range, response probabilities, and EV per action. Layer 1 converts those into crisp facts (position, edge, villain type, fold equity). Layer 2 fires the first matching rule (`R1`-`R8`) to set an intent and investment cap. Layer 3 picks the highest-EV legal action under the cap, breaking near-ties within `0.5` bb with a seeded roll. Calling `explain()` prints the facts, fired rule, EVs, and roll.
- **Bot B (Fuzzy Logic):** A Mamdani fuzzy rule-based system with five mutually exclusive rule groups (preflop opening, preflop reraise, postflop initiative, postflop defense, and stack-capped all-in calls) where centroid defuzzification selects both the action and bet size. Inputs include field- and range-conditioned equity, pot odds, stack commitment, postflop position, draw potential, and live opponent statistics (`vpip`, `aggression`, `fold_to_raise`, `sample`) used to condition the bettor's range (with a 25% off-range tail) and adapt smoothly across opponent styles. Stack-call rules price only contestable chips and apply the tournament's bust penalty in proportion to the chance of losing outright.
- **Bot C (Machine Learning):** A supervised LightGBM ensemble trained on rollout EV labels. It scores each legal action from the shared feature vector and live opponent tracker, then plays the highest-scoring legal action. Calling `explain()` returns TreeSHAP feature attributions for the chosen action.

### References

- [Mamdani and Assilian, 1975](https://www.sciencedirect.com/science/article/pii/S0020737375800022)
- [Billings et al., 1999](https://cdn.aaai.org/Symposia/Spring/1999/SS-99-07/SS99-07-003.pdf)
- [Korb, Nicholson, and Jitnah, 1999 (Bayesian Poker)](https://arxiv.org/pdf/1301.6711v1)
- [Teófilo and Reis, 2011 (NLHE State Features & Opponent Modeling)](https://arxiv.org/pdf/1301.5943v1)
- [Alzubi and Kovács, 2019 (Sparse Fuzzy Rule-Base Coverage)](https://arxiv.org/pdf/1911.05041v1)
- [Ganzfried and Chiswick, 2020 (Range Advantage & Minimum Defense Frequency)](https://arxiv.org/pdf/1906.09895v3)

## Project Layout

```
src/pokerbots/
  core/          # Observation, Bot interface, RoundLog, card helpers, equity calculator
  sim/           # RLCard wrapper: plays one hand, translates RLCard state into an Observation
  tournament/    # seeding, seat rotation, seat filling, chip totals, logging, leaderboard
  opponents/     # shared opponent model / stats tracker (updated via observe_result())
  bots/
    crisp/       # Bot A: crisp rule-based expert system
    fuzzy/       # Bot B: fuzzy rule-based system
    ml/          # Bot C: machine-learning agent
    simple/      # simple opponents (TAG, TP, LAG, ...)
  analysis/      # experiment scripts (adaptation, fuzzy ablation)
  web/           # demo server + HTML view of a table
tests/
```

Bots should import from `core/` and `opponents/` only, never from `rlcard` or `sim/` directly.
